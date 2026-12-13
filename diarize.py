#!/usr/bin/env python3
"""Optional speaker diarization for SRTMaker (off by default).

Pure cue/turn assignment (`assign_speakers`) plus an optional, lazily
imported sherpa-onnx wrapper (`diarize_audio` / `diarize_file`) and a
small explicit model-pack downloader (`download_pack`).

Design constraints (see docs/DIARIZATION.md):
  * Importing this module must be cheap and safe when sherpa-onnx (or
    numpy / PyAV / cues) is not installed: only the standard library is
    imported at module level.  `from cues import Cue` is attempted lazily
    and guarded; cues are duck-typed everywhere, so
    `types.SimpleNamespace` fakes work in tests.
  * No gated Hugging Face models and no token flows: the pack is two
    plain public ONNX files fetched with urllib over HTTPS.
  * Diarization is optional: nothing in the normal transcription path
    needs this module.  When it is enabled and sherpa-onnx or the pack
    is missing, `DiarizationUnavailable` is raised so the caller can
    log a clear message and continue without speaker labels.

Turn speaker ids follow sherpa-onnx: 0-based ints.  Cue speaker labels
produced by `assign_speakers` are 1-based strings ("Speaker 1", ...).
"""
from __future__ import annotations

import copy
import hashlib
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "Turn",
    "DiarizationUnavailable",
    "assign_speakers",
    "diarize_audio",
    "diarize_file",
    "download_pack",
    "pack_ready",
    "pack_paths",
    "missing_pack_files",
    "default_pack_dir",
    "PACK_MODELS",
    "SEGMENTATION_FILENAME",
    "EMBEDDING_FILENAME",
    "DEFAULT_PACK_DIR_NAME",
]

_EPS = 1e-9
_CHUNK = 1024 * 1024  # 1 MiB streaming chunks


class DiarizationUnavailable(RuntimeError):
    """Diarization cannot run (sherpa-onnx missing, pack missing, ...).

    The caller (CLI/GUI) should surface the message in its log and
    continue the transcription without speaker labels.
    """


@dataclass
class Turn:
    """One diarization segment: the speaker (0-based int) speaks start..end."""

    start: float
    end: float
    speaker: int


# ---------------------------------------------------------------------------
# Model pack
#
# Both files were verified against the Hugging Face API (public, ungated)
# on 2026-12-13; sizes below are the API-reported blob sizes and sha256
# values are the HF LFS oids.  See docs/DIARIZATION.md for the full
# license evidence and the (tested) GitHub-release mirrors, whose bytes
# are identical (same sha256).
#
#   segmentation : ONNX export of pyannote/segmentation-3.0 (MIT upstream;
#                  the export repo carries the MIT LICENSE file, CNRS 2022)
#   embedding    : sherpa-onnx WeSpeaker CAM++ export (upstream WeSpeaker
#                  CAM++ is Apache-2.0; the identical file is also hosted
#                  in the Apache-2.0 k2-fsa/sherpa-onnx GitHub releases)
# ---------------------------------------------------------------------------

SEGMENTATION_FILENAME = "pyannote_segmentation_3_0.onnx"
EMBEDDING_FILENAME = "wespeaker_en_voxceleb_campplus.onnx"
DEFAULT_PACK_DIR_NAME = "diarization_models"

PACK_MODELS: list[dict] = [
    {
        "role": "segmentation",
        "filename": SEGMENTATION_FILENAME,
        "url": (
            "https://huggingface.co/csukuangfj/"
            "sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.onnx"
        ),
        "size_bytes": 5992913,
        "sha256": "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
        "license": "MIT",
        "source": "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0",
    },
    {
        "role": "embedding",
        "filename": EMBEDDING_FILENAME,
        # The remote file name contains '+' characters; keep them
        # percent-encoded so URL parsers/proxies cannot turn them into
        # spaces (plus means space in query strings, not in paths, but
        # encoding is unambiguous everywhere).
        "url": (
            "https://huggingface.co/csukuangfj/speaker-embedding-models/"
            "resolve/main/wespeaker_en_voxceleb_CAM%2B%2B.onnx"
        ),
        "size_bytes": 29281675,
        "sha256": "00eddc01af58afef93d870df1138e41711619b4b7c1c505b48106ee003daa833",
        "license": "Apache-2.0",
        "source": "https://huggingface.co/csukuangfj/speaker-embedding-models",
    },
]


def default_pack_dir() -> Path:
    """Where the pack lives when the caller does not pass a directory.

    `$SRTMAKER_DIARIZE_PACK_DIR` wins; otherwise `<this file's dir>/
    diarization_models`.  Frozen/GUI builds should pass an explicit,
    writable directory (see docs/DIARIZATION.md).
    """
    env = os.environ.get("SRTMAKER_DIARIZE_PACK_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent / DEFAULT_PACK_DIR_NAME


def pack_paths(dest_dir) -> dict[str, Path]:
    """Map pack role ("segmentation"/"embedding") to its local Path."""
    base = Path(dest_dir)
    return {m["role"]: base / m["filename"] for m in PACK_MODELS}


def _expected_size(spec: dict):
    size = spec.get("size_bytes")
    return int(size) if size else None


def missing_pack_files(dest_dir) -> list[str]:
    """Local file names that are absent or the wrong size in dest_dir."""
    paths = pack_paths(dest_dir)
    missing = []
    for spec in PACK_MODELS:
        p = paths[spec["role"]]
        try:
            size = p.stat().st_size
        except OSError:
            missing.append(spec["filename"])
            continue
        expected = _expected_size(spec)
        if size <= 0 or (expected is not None and size != expected):
            missing.append(spec["filename"])
    return missing


def pack_ready(dest_dir) -> bool:
    """True iff both pack files exist in dest_dir with the expected sizes."""
    return not missing_pack_files(dest_dir)


def _report(progress_cb, *args) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(*args)
    except Exception:
        pass  # a broken progress callback must not abort a download


def download_pack(dest_dir, progress_cb=None) -> dict:
    """Download both pack files into dest_dir (created if needed).

    Each file is streamed to ``<filename>.part`` and atomically renamed
    (``os.replace``) only after its size matches the verified API size,
    so a crash/interruption never leaves a truncated file under the
    final name.  Files already present with the correct size are skipped.

    `progress_cb`, if given, is called as
    ``progress_cb(filename, downloaded_bytes, total_bytes)`` at least
    once per file (also for skipped files, with downloaded == total).
    Exceptions inside the callback are ignored.

    Returns ``{"dest_dir": str, "files": [{"filename", "path",
    "size_bytes"}], "total_bytes": int}``.

    Raises `DiarizationUnavailable` on any network/HTTP/size failure.
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    files = []
    total_bytes = 0
    for spec in PACK_MODELS:
        filename = spec["filename"]
        final = dest / filename
        expected = _expected_size(spec)
        if final.is_file():
            try:
                if expected is None or final.stat().st_size == expected:
                    size = final.stat().st_size
                    total_bytes += size
                    _report(progress_cb, filename, size, size)
                    files.append({"filename": filename, "path": str(final),
                                  "size_bytes": size})
                    continue
            except OSError:
                pass  # fall through and re-download
        part = dest / (filename + ".part")
        downloaded = 0
        try:
            req = urllib.request.Request(
                spec["url"], headers={"User-Agent": "SRTMaker-diarize/1.6"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                header_total = None
                try:
                    cl = resp.headers.get("Content-Length") if resp.headers else None
                    header_total = int(cl) if cl else None
                except (TypeError, ValueError):
                    header_total = None
                total = header_total or expected or 0
                _report(progress_cb, filename, 0, total)
                digest = hashlib.sha256()
                with part.open("wb") as out:
                    while True:
                        chunk = resp.read(_CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
                        digest.update(chunk)
                        downloaded += len(chunk)
                        _report(progress_cb, filename, downloaded, total)
        except Exception as e:
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass
            raise DiarizationUnavailable(
                f"Failed to download diarization model {filename!r} "
                f"from {spec['url']}: {e}. "
                "Check the network connection and try again.") from e
        if expected is not None and downloaded != expected:
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass
            raise DiarizationUnavailable(
                f"Downloaded diarization model {filename!r} has size "
                f"{downloaded} bytes, expected {expected}; "
                "the download may be corrupted, please retry.")
        expected_sha = spec.get("sha256")
        if expected_sha and digest.hexdigest() != expected_sha:
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass
            raise DiarizationUnavailable(
                f"Downloaded diarization model {filename!r} failed its "
                "SHA-256 integrity check; the download may be corrupted, "
                "please retry.")
        os.replace(part, final)  # atomic on the same filesystem
        total_bytes += downloaded
        files.append({"filename": filename, "path": str(final),
                      "size_bytes": downloaded})
    return {"dest_dir": str(dest), "files": files, "total_bytes": total_bytes}


# ---------------------------------------------------------------------------
# Cue assignment (pure function)
# ---------------------------------------------------------------------------

_Cue = None
_Cue_tried = False


def _cue_class():
    """Lazily (and guardedly) fetch cues.Cue; None when unavailable."""
    global _Cue, _Cue_tried
    if not _Cue_tried:
        _Cue_tried = True
        try:
            from cues import Cue as _C
            _Cue = _C
        except Exception:
            _Cue = None
    return _Cue


def _speaker_label(speaker):
    """0-based sherpa speaker int -> "Speaker {n}" (1-based); None stays None."""
    if speaker is None:
        return None
    if isinstance(speaker, str):
        return speaker.strip() or None
    try:
        return f"Speaker {int(speaker) + 1}"
    except (TypeError, ValueError):
        return str(speaker)


def _turn_parts(t):
    """(start, end, speaker) from a Turn / tuple / dict / duck-typed object."""
    if isinstance(t, dict):
        return float(t["start"]), float(t["end"]), t.get("speaker", 0)
    if isinstance(t, (tuple, list)) and len(t) >= 3:
        return float(t[0]), float(t[1]), t[2]
    return float(t.start), float(t.end), getattr(t, "speaker", 0)


def _word_parts(w):
    """(start, end, text) from a word tuple/dict/object, or None if unusable."""
    try:
        if isinstance(w, dict):
            start, end = w.get("start"), w.get("end")
            text = w.get("word") or w.get("text") or ""
        elif isinstance(w, (tuple, list)):
            if len(w) < 3:
                return None
            start, end, text = w[0], w[1], w[2]
        else:
            start, end = getattr(w, "start", None), getattr(w, "end", None)
            text = getattr(w, "word", None)
            if text is None:
                text = getattr(w, "text", "") or ""
    except Exception:
        return None
    if start is None or end is None:
        return None
    try:
        start, end = float(start), float(end)
    except (TypeError, ValueError):
        return None
    text = str(text).strip()
    if not text or end < start:
        return None
    return start, end, text


def _fragment_word(raw, frag_start, frag_end, frag_text):
    """A word object like `raw` but carrying only one fragment of its text."""
    if isinstance(raw, (tuple, list)):
        return (frag_start, frag_end, frag_text)
    if isinstance(raw, dict):
        out = dict(raw)
        out["start"], out["end"] = frag_start, frag_end
        key = "word" if ("word" in out or "text" not in out) else "text"
        out[key] = frag_text
        return out
    try:
        out = copy.copy(raw)
        out.start, out.end = frag_start, frag_end
        if hasattr(raw, "word"):
            out.word = frag_text
        elif hasattr(raw, "text"):
            out.text = frag_text
        else:
            out.word = frag_text
        return out
    except Exception:
        return {"start": frag_start, "end": frag_end, "word": frag_text}


def _best_turn(turns, seg_start, seg_end, cue_start, cue_end):
    """Turn with max overlap with [seg_start, seg_end], or None.

    Tie-breaks (deterministic): larger overlap with the whole cue, then
    later turn start (the more specific of two nested turns), then the
    smaller speaker id, then input order.
    """
    best = None
    best_key = None
    for idx, t in enumerate(turns):
        ts, te, spk = t
        overlap = min(seg_end, te) - max(seg_start, ts)
        if overlap <= _EPS:
            continue
        cue_overlap = min(cue_end, te) - max(cue_start, ts)
        try:
            spk_key = int(spk)
        except (TypeError, ValueError):
            spk_key = 0
        key = (overlap, cue_overlap, ts, -spk_key, -idx)
        if best_key is None or key > best_key:
            best_key, best = key, t
    return best


def _make_cue(template, start, end, text, speaker, words):
    """Copy of `template` (Cue / SimpleNamespace / ...) with new fields."""
    new_fields = {"start": start, "end": end, "text": text,
                  "speaker": speaker, "words": words}
    # Dataclasses (incl. frozen ones): dataclasses.replace builds a new
    # instance without setattr, preserving every other field (lang, ...).
    try:
        import dataclasses
        if dataclasses.is_dataclass(template) and not isinstance(template, type):
            init_fields = {f.name for f in dataclasses.fields(template) if f.init}
            changes = {k: v for k, v in new_fields.items() if k in init_fields}
            return dataclasses.replace(template, **changes)
    except Exception:
        pass
    cue = None
    try:
        cue = copy.copy(template)
    except Exception:
        cue = None
    if cue is not None:
        for name, value in new_fields.items():
            try:
                setattr(cue, name, value)
            except Exception:
                pass
        # Verify setattr took effect (it silently may not on exotic
        # objects); if the copy still carries the old text, fall through
        # to explicit construction below.
        if getattr(cue, "text", None) == text and getattr(cue, "start", None) == start:
            return cue
    cls = _cue_class()
    fields = {"start": start, "end": end, "text": text,
              "speaker": speaker, "words": words,
              "lang": getattr(template, "lang", None),
              "id": getattr(template, "id", 0)}
    if cls is not None:
        try:
            return cls(**fields)
        except Exception:
            try:
                return cls(start=start, end=end, text=text, speaker=speaker)
            except Exception:
                pass
    from types import SimpleNamespace
    return SimpleNamespace(**fields)


def _split_text_by_words(cue_text, norm_words, raw_words, pieces):
    """Fill piece texts/words from word timings.  Returns True when usable.

    `pieces` is a list of dicts with start/end; on success each piece gains
    "text" and "words".  Words are located inside cue_text in order so the
    exact original spacing/punctuation survives; a word straddling a piece
    boundary is split by character fraction proportional to its time span.
    When the words cannot be located in cue_text, fragments are joined
    with a space if the cue text contains spaces, else without one.
    """
    # Locate every word in the cue text, in order.
    spans = []
    pos = 0
    located = True
    for _ws, _we, wt in norm_words:
        idx = cue_text.find(wt, pos)
        if idx < 0:
            located = False
            break
        spans.append((idx, idx + len(wt)))
        pos = idx + len(wt)

    # Per piece: list of (char_start, char_end, fragment_text, frag_word).
    frag_lists = [[] for _ in pieces]
    for wi, ((ws, we), raw, (_s, _e, wt)) in enumerate(zip(
            [(w[0], w[1]) for w in norm_words], raw_words, norm_words)):
        span = spans[wi] if located else None
        # Sub-intervals of this word, cut at piece boundaries inside it.
        cuts = [ws]
        for p in pieces:
            for b in (p["start"], p["end"]):
                if ws + _EPS < b < we - _EPS:
                    cuts.append(b)
        cuts.append(we)
        cuts = sorted(set(cuts))
        for a, b in zip(cuts[:-1], cuts[1:]):
            # Which piece contains [a, b)?  (first piece whose end > a)
            pi = next((i for i, p in enumerate(pieces) if b <= p["end"] + _EPS
                       and a >= p["start"] - _EPS), None)
            if pi is None:
                continue  # fragment lies outside every piece (word padding)
            if we > ws:
                fa, fb = (a - ws) / (we - ws), (b - ws) / (we - ws)
            else:
                fa, fb = 0.0, 1.0
            if span is not None:
                ca = span[0] + int(round(fa * (span[1] - span[0])))
                cb = span[0] + int(round(fb * (span[1] - span[0])))
                ca, cb = max(span[0], min(ca, span[1])), max(span[0], min(cb, span[1]))
                frag_text = cue_text[ca:cb]
                char_span = (ca, cb)
            else:
                n = len(wt)
                ca, cb = int(round(fa * n)), int(round(fb * n))
                frag_text = wt[ca:cb]
                char_span = None
            if not frag_text.strip():
                continue
            whole = (abs(fa) < _EPS and abs(fb - 1.0) < _EPS)
            frag_word = raw if whole else _fragment_word(
                raw, a, b, frag_text.strip())
            frag_lists[pi].append((char_span, frag_text, frag_word))

    sep = " " if " " in cue_text else ""
    any_text = False
    for piece, frags in zip(pieces, frag_lists):
        if not frags:
            piece["text"], piece["words"] = "", []
            continue
        if located and all(f[0] is not None for f in frags):
            text = cue_text[frags[0][0][0]:frags[-1][0][1]].strip()
        else:
            text = sep.join(f[1] for f in frags).strip()
            # A mid-word fragment join must not gain a separator inside
            # the piece when the original sub-text has none; the located
            # path above handles the common case exactly.
        piece["text"] = text
        piece["words"] = [f[2] for f in frags]
        if text:
            any_text = True
    return any_text


def _split_text_by_chars(cue_text, pieces):
    """Fill piece texts by character fraction at each piece boundary."""
    total = len(cue_text)
    if not pieces:
        return
    t0, t1 = pieces[0]["start"], pieces[-1]["end"]
    span = t1 - t0

    def char_at(t):
        if span <= _EPS:
            return 0
        return max(0, min(total, int(round((t - t0) / span * total))))

    for piece in pieces:
        a, b = char_at(piece["start"]), char_at(piece["end"])
        if b < a:
            a, b = b, a
        piece["text"] = cue_text[a:b].strip()
        piece["words"] = None


def assign_speakers(cues, turns) -> list:
    """Assign "Speaker {n}" labels to cues from diarization turns.

    Pure function: inputs are not mutated.  For each cue, the overlapping
    turns partition the cue at turn boundaries; every resulting piece
    keeps the largest-overlapping turn's speaker (1-based label), pieces
    with no overlapping turn keep `speaker=None`, and adjacent pieces
    with the same speaker are merged.  Text is split at piece boundaries
    using word timings when `cue.words` is usable (a word straddling a
    boundary is split proportionally), otherwise by character fraction.
    Cues are never merged across inputs; output ids are renumbered
    sequentially from 1 (serializers may renumber again).

    `turns` items may be `Turn`, (start, end, speaker) tuples/lists,
    dicts, or duck-typed objects; speaker ids are 0-based (sherpa-onnx).
    Word items may be (start, end, text) tuples, dicts with
    start/end/word-or-text, or objects with those attributes.
    """
    cue_list = list(cues) if cues else []
    if not cue_list:
        return []
    turn_list = []
    for t in turns or []:
        try:
            ts, te, spk = _turn_parts(t)
        except Exception:
            continue
        if te > ts:
            turn_list.append((ts, te, spk))
    turn_list.sort(key=lambda t: (t[0], t[1], str(t[2])))

    out = []
    for cue in cue_list:
        c_start = float(getattr(cue, "start", 0.0) or 0.0)
        c_end = float(getattr(cue, "end", c_start) or c_start)
        if c_end < c_start:
            c_start, c_end = c_end, c_start
        text = str(getattr(cue, "text", "") or "")
        orig_speaker = getattr(cue, "speaker", None)

        overlapping = [t for t in turn_list
                       if min(c_end, t[1]) - max(c_start, t[0]) > _EPS]
        if not overlapping or c_end - c_start <= _EPS or not text.strip():
            # No split: keep the cue whole (speaker from the single best
            # turn for a zero-length/empty cue inside a turn, else as-is).
            speaker = orig_speaker
            if text.strip() or overlapping:
                if c_end - c_start <= _EPS:
                    inside = [t for t in turn_list
                              if t[0] - _EPS <= c_start <= t[1] + _EPS]
                    if inside:
                        speaker = _speaker_label(inside[0][2])
                elif overlapping:
                    speaker = _speaker_label(
                        _best_turn(overlapping, c_start, c_end,
                                   c_start, c_end)[2])
            out.append(_make_cue(cue, c_start, c_end, text, speaker,
                                 getattr(cue, "words", None)))
            continue

        bounds = sorted({c_start, c_end}
                        | {b for t in overlapping for b in (t[0], t[1])
                           if c_start + _EPS < b < c_end - _EPS})
        pieces = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a <= _EPS:
                continue
            best = _best_turn(overlapping, a, b, c_start, c_end)
            label = _speaker_label(best[2]) if best else None
            if pieces and pieces[-1]["speaker"] == label:
                pieces[-1]["end"] = b
            else:
                pieces.append({"start": a, "end": b, "speaker": label})

        # Split the text.
        raw_words = getattr(cue, "words", None)
        norm_words = None
        raw_list = []
        if raw_words:
            raw_list = list(raw_words)
            parsed = [_word_parts(w) for w in raw_list]
            if parsed and all(p is not None for p in parsed):
                norm_words = parsed
        used_words = False
        if norm_words and text.strip():
            used_words = _split_text_by_words(text, norm_words, raw_list, pieces)
        if not used_words:
            # Words unusable (or absent): character-fraction split, and
            # the pieces carry no word list rather than a misleading one.
            _split_text_by_chars(text, pieces)

        kept = [p for p in pieces if p.get("text", "").strip()]
        if not kept:  # pathological: fall back to one unsplit cue
            kept = [{"start": c_start, "end": c_end,
                     "speaker": pieces[0]["speaker"] if pieces else orig_speaker,
                     "text": text, "words": getattr(cue, "words", None)}]
        for p in kept:
            words = p.get("words") or None
            out.append(_make_cue(cue, p["start"], p["end"], p["text"].strip()
                                 if isinstance(p.get("text"), str) else p["text"],
                                 p["speaker"], words))

    for i, cue in enumerate(out, 1):
        try:
            cue.id = i
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# sherpa-onnx wrapper (lazy imports only)
# ---------------------------------------------------------------------------

def _import_sherpa_onnx():
    try:
        import sherpa_onnx
        return sherpa_onnx
    except Exception as e:
        raise DiarizationUnavailable(
            "sherpa-onnx is not installed, so speaker diarization is "
            "unavailable (the transcription itself is unaffected). "
            f"Install it with: pip install sherpa-onnx  [{e}]") from e


def diarize_audio(audio, sr: int = 16000, segmentation_model=None,
                  embedding_model=None, num_speakers: int = -1,
                  cluster_threshold: float = 0.5, num_threads: int = 1,
                  progress_cb=None, min_duration_on: float = 0.3,
                  min_duration_off: float = 0.5) -> list[Turn]:
    """Diarize a 16 kHz mono float32 array with sherpa-onnx.

    `segmentation_model` / `embedding_model` are ONNX file paths; when
    omitted they default to the pack files under `default_pack_dir()`.
    `num_speakers=-1` lets FastClustering choose the speaker count
    (threshold = `cluster_threshold`).

    Returns `Turn` objects sorted by start time.  Raises
    `DiarizationUnavailable` when sherpa-onnx is not installed or a
    model file is missing; `ValueError` for a wrong sample rate.
    """
    if int(sr) != 16000:
        raise ValueError(f"diarize_audio expects 16 kHz audio, got sr={sr!r}")

    paths = pack_paths(default_pack_dir())
    seg_path = Path(segmentation_model) if segmentation_model else paths["segmentation"]
    emb_path = Path(embedding_model) if embedding_model else paths["embedding"]
    missing = [str(p) for p in (seg_path, emb_path) if not p.is_file()]
    if missing:
        raise DiarizationUnavailable(
            "Diarization model file(s) missing: " + ", ".join(missing)
            + ". Download the optional diarization pack first "
            "(diarize.download_pack(...)) or pass explicit model paths.")

    sherpa_onnx = _import_sherpa_onnx()

    try:
        import numpy as np
        samples = np.asarray(audio, dtype=np.float32).ravel()
    except Exception as e:
        raise DiarizationUnavailable(
            f"numpy is required for diarization: {e}") from e
    if samples.size == 0:
        return []

    def _cfg(cls, **attrs):
        try:
            obj = cls()
        except TypeError:
            obj = cls(**attrs)
            return obj
        for k, v in attrs.items():
            try:
                setattr(obj, k, v)
            except Exception:
                pass
        return obj

    try:
        pyannote = _cfg(
            sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig,
            model=str(seg_path))
        segmentation = _cfg(
            sherpa_onnx.OfflineSpeakerSegmentationModelConfig,
            pyannote=pyannote, num_threads=int(num_threads), provider="cpu")
        embedding = _cfg(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig,
            model=str(emb_path), num_threads=int(num_threads), provider="cpu")
        clustering = _cfg(
            sherpa_onnx.FastClusteringConfig,
            num_clusters=int(num_speakers), threshold=float(cluster_threshold))
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=segmentation, embedding=embedding,
            clustering=clustering,
            min_duration_on=float(min_duration_on),
            min_duration_off=float(min_duration_off))
        diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)

        kwargs = {}
        if progress_cb is not None:
            def _done(done, total):
                try:
                    progress_cb(int(done), int(total))
                except Exception:
                    pass
                return 0
            kwargs["callback"] = _done
        result = diarizer.process(samples, **kwargs)

        # sherpa-onnx 2.x: OfflineSpeakerDiarizationResult is neither
        # iterable nor subscriptable; sort_by_start_time() RETURNS the
        # segment list.  Older/other shapes are handled defensively.
        segments = None
        if hasattr(result, "sort_by_start_time"):
            try:
                sorted_result = result.sort_by_start_time()
            except Exception:
                sorted_result = None
            if isinstance(sorted_result, (list, tuple)):
                segments = list(sorted_result)
        if segments is None and hasattr(result, "segments"):
            segments = list(result.segments)
        if segments is None:
            try:
                segments = list(result)
            except TypeError:
                n = int(getattr(result, "num_segments", 0) or 0)
                segments = [result[i] for i in range(n)]
    except DiarizationUnavailable:
        raise
    except Exception as e:
        raise DiarizationUnavailable(
            f"sherpa-onnx diarization failed: {e}") from e

    turns = []
    for seg in segments or []:
        try:
            start = float(seg.start)
            end = float(seg.end)
            speaker = int(seg.speaker)
        except Exception:
            continue
        if end > start:
            turns.append(Turn(start=start, end=end, speaker=speaker))
    turns.sort(key=lambda t: (t.start, t.end, t.speaker))
    return turns


def _decode_audio_16k_fallback(media_path):
    """Local PyAV decode (same approach as audio_to_srt.decode_audio_16k)."""
    import av
    import numpy as np

    resampler = av.audio.resampler.AudioResampler(
        format="fltp", layout="mono", rate=16000)
    chunks = []
    with av.open(str(media_path), mode="r") as container:
        for frame in container.decode(audio=0):
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray().ravel())
        for f in resampler.resample(None):  # flush
            chunks.append(f.to_ndarray().ravel())
    if not chunks:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32, copy=False)


def diarize_file(media_path, dest_dir, num_speakers: int = -1,
                 cluster_threshold: float = 0.5, progress_cb=None,
                 num_threads: int = 1) -> list[Turn]:
    """Diarize a media file: decode to 16 kHz mono, then `diarize_audio`.

    Decoding reuses `audio_to_srt.decode_audio_16k` when importable
    (read-only import, done lazily here) and falls back to a local PyAV
    implementation otherwise.  `dest_dir` is the pack directory holding
    the two model files (see `download_pack` / `pack_ready`).
    """
    try:
        from audio_to_srt import decode_audio_16k
    except Exception:
        decode_audio_16k = _decode_audio_16k_fallback
    audio = decode_audio_16k(Path(media_path))
    paths = pack_paths(Path(dest_dir))
    return diarize_audio(
        audio, sr=16000,
        segmentation_model=paths["segmentation"],
        embedding_model=paths["embedding"],
        num_speakers=num_speakers, cluster_threshold=cluster_threshold,
        num_threads=num_threads, progress_cb=progress_cb)
