#!/usr/bin/env python3
"""
Audio -> SRT, fully offline after the first model download.
Engine: faster-whisper (OpenAI Whisper converted to CTranslate2).
Default language: German (de) -- override with --language.

Usage:
  python audio_to_srt.py audio.m4a
  python audio_to_srt.py audio.m4a folder/other.mp3 --model medium
  python audio_to_srt.py .                      # every supported file in folder
  python audio_to_srt.py audio.m4a --model large-v3-turbo --offline

Models (downloaded once to the HuggingFace cache, then used offline):
  tiny      ~75 MB   fastest, poor German
  base      ~140 MB  fast, weak German
  small     ~460 MB  decent German
  medium    ~1.5 GB  good German, reasonable speed on CPU
  large-v3-turbo ~1.6 GB  best speed/quality                (default)
  large-v3  ~3 GB    best German, slowest on CPU
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from cues import Cue, to_ass, to_json, to_srt, to_txt, to_vtt
from language_profiles import (count_weighted, ends_with_terminator,
                               get_profile, join_fragments, known_codes,
                               normalize_code)

# Keep everything offline if requested (set before importing huggingface_hub users)
if "--offline" in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Xet-protocol downloads can stall indefinitely on some networks (established
# connections, 0 bytes transferred) while plain HTTP range downloads from the
# same CDN succeed immediately. Default to HTTP; set HF_HUB_DISABLE_XET=0 in
# the environment to re-enable Xet.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

SUPPORTED = {".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".opus", ".mp4", ".mkv"}


def _add_cuda_dll_dirs() -> None:
    """Let Windows find pip-installed CUDA DLLs (cublas, cudart, ...).

    CTranslate2's CUDA backend needs cublas64_12.dll etc. On Windows those
    are not on PATH by default; the nvidia-*-cu12 wheels put them under
    site-packages/nvidia/<pkg>/bin. Register them before loading a model.
    """
    if sys.platform != "win32":
        return
    import site

    bin_dirs: list[str] = []
    roots = list(site.getsitepackages())
    meipass = getattr(sys, "_MEIPASS", None)  # frozen (PyInstaller) layout
    if meipass:
        roots += [meipass, str(Path(meipass) / "_internal")]
    if getattr(sys, "frozen", False):
        exe_dir = str(Path(sys.executable).resolve().parent)
        roots += [exe_dir, str(Path(exe_dir) / "_internal")]
    for base in roots:
        nvidia_dir = Path(base) / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in nvidia_dir.glob("*/bin"):
            bin_dirs.append(str(bin_dir))
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass
    # CTranslate2's CUDA loader searches PATH (add_dll_directory alone is not
    # enough for its dependent DLLs), so prepend the bin dirs there too.
    if bin_dirs:
        parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        for d in reversed(bin_dirs):
            if d not in parts:
                parts.insert(0, d)
        os.environ["PATH"] = os.pathsep.join(parts)


_add_cuda_dll_dirs()


def fmt_ts(seconds: float, millis_sep: str = ",") -> str:
    if seconds < 0:
        seconds = 0
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{millis_sep}{ms:03d}"


def cues_from_segments(segments):
    """Yield (start, end, text) cues from raw Whisper segments."""
    for seg in segments:
        text = seg.text.strip()
        if text:
            yield (seg.start, seg.end, text)


_WRITE_FORMATS = ("srt", "vtt", "txt", "ass", "json")


def _write_cue_objects(f, cue_objs, fmt: str = "srt", verbose: bool = True) -> int:
    """Serialize Cue objects via cues.py; print legacy progress lines.

    Byte-identical to the pre-refactor writer for srt/vtt/txt: VTT/TXT
    cue text is whitespace-collapsed here (the legacy single-line rule)
    before the serializer sees it, and the on_cue callback reproduces
    the '[HH:MM:SS,mmm --> HH:MM:SS,mmm] text' stdout lines verbatim.
    """
    if fmt not in _WRITE_FORMATS:
        fmt = "srt"
    if fmt == "vtt":
        cue_objs = [
            Cue(c.id, c.start, c.end, " ".join(str(c.text).split()),
                speaker=c.speaker, lang=c.lang,
                words=list(c.words) if c.words is not None else None)
            for c in cue_objs
        ]
    count = 0

    def _on_cue(start, end, text):
        nonlocal count
        count += 1
        if verbose:
            print(f"[{fmt_ts(start)} --> {fmt_ts(end)}] {text}")

    serializer = {"srt": to_srt, "vtt": to_vtt, "txt": to_txt,
                  "ass": to_ass, "json": to_json}[fmt]
    f.write(serializer(cue_objs, on_cue=_on_cue))
    f.flush()
    return count


def write_cues(f, cues, fmt: str = "srt", verbose: bool = True) -> int:
    """Write (start, end, text) tuples (or Cue objects) to an open file.

    srt: numbered cues, comma milliseconds.
    vtt: WEBVTT header, unnumbered cues, dot milliseconds.
    txt: plain transcript text, one cue per line (no timestamps/numbers).
    ass/json: new Phase-2 formats (see cues.py).
    Every cue is also printed as '[start --> end] text' so the GUI
    progress bar works in all formats and timing modes. Unknown formats
    fall back to srt (legacy behaviour). Returns the written-cue count.
    """
    cue_objs: list[Cue] = []
    for item in cues:
        if isinstance(item, Cue):
            cue_objs.append(item)
        else:
            start, end, text = item
            cue_objs.append(Cue(0, float(start), float(end), str(text)))
    return _write_cue_objects(f, cue_objs, fmt=fmt, verbose=verbose)


def _segments_to_cues(segments) -> list[Cue]:
    return [Cue(0, float(s), float(e), t) for s, e, t in cues_from_segments(segments)]


def _write_segments(segments, out, fmt: str, verbose: bool = True) -> int:
    """Write segment cues to a path (new file) or an already-open file."""
    if hasattr(out, "write"):
        return _write_cue_objects(out, _segments_to_cues(segments),
                                  fmt=fmt, verbose=verbose)
    with Path(out).open("w", encoding="utf-8", newline="\n") as f:
        return _write_cue_objects(f, _segments_to_cues(segments),
                                  fmt=fmt, verbose=verbose)


def write_srt(segments, out_path, fmt: str = "srt", verbose: bool = True) -> int:
    return _write_segments(segments, out_path, fmt, verbose=verbose)


def write_vtt(segments, out_path, verbose: bool = True) -> int:
    return _write_segments(segments, out_path, "vtt", verbose=verbose)


def write_txt(segments, out_path, verbose: bool = True) -> int:
    return _write_segments(segments, out_path, "txt", verbose=verbose)


def write_ass(segments, out_path, verbose: bool = True) -> int:
    return _write_segments(segments, out_path, "ass", verbose=verbose)


def write_json(segments, out_path, verbose: bool = True) -> int:
    return _write_segments(segments, out_path, "json", verbose=verbose)


def collect_inputs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            files += sorted(x for x in path.iterdir() if x.is_file() and x.suffix.lower() in SUPPORTED)
        elif path.is_file():
            files.append(path)
        else:
            print(f"WARNING: not found, skipped: {p}", file=sys.stderr)
    return files


def _normalize_level(audio):
    """Boost a quiet recording toward a typical speech level.

    Gain is derived from the 99th-percentile frame RMS (loud-speech estimate,
    robust to clicks/spikes; the high percentile keeps the estimate tied to
    speech even when speech is only a small fraction of the frames),
    clamped, then hard-limited to [-0.98, 0.98]. Gain alone does not change
    SNR; it lifts quiet speech back into the range the VAD and the acoustic
    model were trained on.
    """
    import numpy as np

    if len(audio) == 0:
        return audio
    frame = 400  # 25 ms at 16 kHz
    if len(audio) < frame:
        ref = float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2)))
    else:
        n_frames = len(audio) // frame
        rms = np.sqrt(np.mean(audio[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
        ref = float(np.percentile(rms, 99)) if len(rms) else 0.0
    if ref <= 1e-9:
        return audio
    gain = float(np.clip(0.20 / ref, 0.25, 100.0))  # at most +40 dB, at least -12 dB
    return np.clip(audio * gain, -0.98, 0.98).astype(np.float32, copy=False)


def _compress_dynamics(audio, sr: int = 16000):
    """Tame loud transients (explosions, gunfire) relative to dialogue.

    A slow frame-level compressor: gain reduction above the 80th-percentile
    frame level (4:1), fast attack / slow release smoothing, interpolated
    per-sample. Dialogue below the threshold is untouched here; the makeup
    gain comes from the level normalization that follows in enhance_audio,
    so dialogue ends up louder relative to the peaks that masked it.
    """
    import numpy as np

    if len(audio) < 2048:
        return audio
    hop = 256  # 16 ms gain frames
    n = len(audio) // hop
    rms = np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1))
    db = 20.0 * np.log10(rms + 1e-9)
    thr = float(np.percentile(db, 80))
    gr = np.where(db > thr, -(db - thr) * 0.75, 0.0)  # 4:1 above threshold
    smoothed = np.empty_like(gr)
    cur = 0.0
    for i, g in enumerate(gr):
        alpha = 0.5 if g < cur else 0.02  # fast attack, slow release
        cur = alpha * g + (1.0 - alpha) * cur
        smoothed[i] = cur
    gain_frames = 10.0 ** (smoothed / 20.0)
    centers = (np.arange(n) + 0.5) * hop
    gains = np.interp(np.arange(len(audio)), centers, gain_frames)
    return (audio * gains).astype(np.float32, copy=False)


def _spectral_denoise_block(audio, sr: int = 16000, highpass: bool = False, gain_floor: float = 0.12):
    """Denoise one bounded-length segment (see _spectral_denoise)."""
    import numpy as np

    if len(audio) < 2048:
        return audio
    frame_len, hop = 1024, 256
    window = np.hanning(frame_len).astype(np.float32)
    padded = np.pad(audio, (frame_len // 2, frame_len // 2), mode="reflect")
    n_frames = 1 + (len(padded) - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = padded[idx] * window
    spec = np.fft.rfft(frames, axis=1)
    del frames, idx
    if highpass:
        # Attenuate rumble/bass (explosion fundamentals) that muddies dialogue:
        # ~0.08 below 40 Hz rising smoothly to 1.0 at 160 Hz.
        freqs = np.fft.rfftfreq(frame_len, 1.0 / sr)
        hp = np.clip((freqs - 40.0) / 120.0, 0.08, 1.0).astype(np.float32)
        spec = spec * hp[None, :]
    mag = np.abs(spec)
    noise = np.percentile(mag, 20, axis=0)
    gain = np.maximum(1.0 - noise[None, :] / (mag + 1e-9), gain_floor)
    del mag, noise
    gp = np.pad(gain, ((1, 1), (0, 0)), mode="edge")  # 3-frame time smoothing
    gain = (gp[:-2] + gp[1:-1] + gp[2:]) / 3.0
    del gp
    enhanced = np.fft.irfft(spec * gain, n=frame_len, axis=1) * window
    del spec, gain
    out = np.zeros(len(padded), dtype=np.float64)
    env = np.zeros(len(padded), dtype=np.float64)
    for i in range(n_frames):
        s = i * hop
        out[s:s + frame_len] += enhanced[i]
        env[s:s + frame_len] += window ** 2
    out = out / np.maximum(env, 1e-9)
    out = out[frame_len // 2: frame_len // 2 + len(audio)]
    return out.astype(np.float32, copy=False)


def _spectral_denoise(audio, sr: int = 16000, highpass: bool = False, gain_floor: float = 0.12):
    """Light spectral-subtraction denoise (numpy STFT, no extra deps).

    The noise spectrum is estimated per frequency bin from the quietest
    20% of frames; gains are floored at 0.12 and smoothed over time so
    speech is suppressed as little as possible. This cannot separate
    overlapping competing speech — it mainly removes stationary noise
    (fans, traffic hum, room tone) that masks a single target speaker.

    Processing is done in 30 s blocks (with 0.5 s of context on each side,
    discarded afterwards) so peak memory stays bounded no matter how long
    the recording is; the noise estimate is per block, which also adapts
    to noise that changes over time.
    """
    import numpy as np

    block = 30 * sr
    margin = sr // 2
    if len(audio) <= block + 2 * margin:
        return _spectral_denoise_block(audio, sr, highpass=highpass, gain_floor=gain_floor)
    out = np.empty_like(audio)
    for start in range(0, len(audio), block):
        seg_start = max(0, start - margin)
        seg_end = min(len(audio), start + block + margin)
        denoised = _spectral_denoise_block(audio[seg_start:seg_end], sr,
                                           highpass=highpass, gain_floor=gain_floor)
        left = start - seg_start
        take = min(block, len(audio) - start)
        out[start:start + take] = denoised[left:left + take]
    return out


def enhance_audio(audio, mode: str = "none"):
    """Prepare decoded 16 kHz audio for quiet/noisy/movie recordings.

    none:  untouched (default, previous behavior).
    quiet: level normalization only.
    noisy: level normalization + light spectral denoise + renormalization.
    movie: dynamics compression (tame explosions/gunfire) + normalization
           + gentle denoise with high-pass (rumble removal) + renormalization.
           Dialogue sits far below the peaks in a movie mix; compression is
           what lifts it relative to the effects, normalization alone would
           key off the explosions and turn dialogue down.
    """
    if mode not in ("quiet", "noisy", "movie") or len(audio) == 0:
        return audio
    if mode == "movie":
        out = _compress_dynamics(audio)
        out = _normalize_level(out)
        out = _spectral_denoise(out, highpass=True, gain_floor=0.25)
        return _normalize_level(out)
    out = _normalize_level(audio)
    if mode == "noisy":
        out = _normalize_level(_spectral_denoise(out))
    return out


def decoding_options(audio_mode: str) -> dict:
    """VAD / threshold tuning per audio mode for model.transcribe().

    "extra" holds additional transcribe() kwargs (empty = library defaults).
    Movie mode sets temperature=0.0, which disables faster-whisper's
    temperature-fallback sampling — that sampling kicks in exactly when a
    segment's confidence is low (loud scenes), and sampled decoding is a
    hallucination source there — and condition_on_previous_text=False so
    one wrong noisy segment cannot poison the following dialogue.
    """
    if audio_mode == "quiet":
        return {"vad_parameters": {"min_silence_duration_ms": 500, "threshold": 0.35,
                                   "min_speech_duration_ms": 100},
                "no_speech_threshold": 0.8, "log_prob_threshold": -1.5, "extra": {}}
    if audio_mode == "noisy":
        return {"vad_parameters": {"min_silence_duration_ms": 500, "threshold": 0.45,
                                   "min_speech_duration_ms": 100},
                "no_speech_threshold": 0.75, "log_prob_threshold": -1.0, "extra": {}}
    if audio_mode == "movie":
        return {"vad_parameters": {"min_silence_duration_ms": 500, "threshold": 0.35,
                                   "min_speech_duration_ms": 100},
                "no_speech_threshold": 0.9, "log_prob_threshold": -1.8,
                "extra": {"temperature": 0.0, "condition_on_previous_text": False}}
    return {"vad_parameters": {"min_silence_duration_ms": 500},
            "no_speech_threshold": 0.6, "log_prob_threshold": -1.0, "extra": {}}


def decode_audio_16k(path: Path):
    """Decode to a mono 16 kHz float32 array for faster-whisper.

    We decode here instead of letting faster-whisper do it: its bundled
    decoder passes metadata_errors="ignore" to av.open(), which PyAV >= 19
    removed (TypeError: open() got an unexpected keyword argument).
    """
    import av
    import numpy as np

    resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=16000)
    chunks = []
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(audio=0):
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray().ravel())
        for f in resampler.resample(None):  # flush
            chunks.append(f.to_ndarray().ravel())
    return np.concatenate(chunks).astype(np.float32, copy=False) if chunks else np.empty(0, dtype=np.float32)


_TERMINAL = (".", "!", "?", "…", "؟")  # legacy Latin default profile terminators


def _profile_for_segment(seg, profile_resolver=None) -> dict:
    if profile_resolver is not None:
        profile = profile_resolver(seg)
        if profile:
            return profile
    # Backend default language is German (compat); mixed segments carry
    # their own detected language.
    return get_profile(getattr(seg, "language", None) or "de")


def _rich_word_cues(segments, profile_resolver=None, lang_resolver=None):
    """Yield (start, end, text, profile, weighted_chars, lang, words).

    ``lang`` is the per-cue language code (from ``lang_resolver(seg)`` when
    given, else the segment's own language, else None); ``words`` is a
    tuple of (start, end, word) fragments. Cue-building logic is exactly
    the legacy one; see _cues_from_words_rich.
    """
    buf: list[tuple[float, float, str]] = []
    buf_profile = get_profile("de")
    buf_lang = None
    buf_cue_lang = None
    buf_weight = 0.0

    def take():
        nonlocal buf_weight, buf_cue_lang
        if not buf:
            return None
        text = join_fragments([w for _, _, w in buf], buf_profile).strip()
        cue = ((buf[0][0], buf[-1][1], text, buf_profile, buf_weight,
                buf_cue_lang, tuple(buf)) if text else None)
        buf.clear()
        buf_weight = 0.0
        buf_cue_lang = None
        return cue

    for seg in segments:
        seg_lang = getattr(seg, "language", None)
        profile = _profile_for_segment(seg, profile_resolver)
        if lang_resolver is not None:
            seg_cue_lang = lang_resolver(seg)
        elif seg_lang:
            seg_cue_lang = normalize_code(seg_lang)
        else:
            seg_cue_lang = None
        for w in (seg.words or []):
            text = w.word.strip()
            if not text:
                continue
            if buf and seg_lang and buf_lang and seg_lang != buf_lang:
                cue = take()
                if cue:
                    yield cue
            if buf and w.start - buf[-1][1] >= buf_profile.get("pause_flush_s", 0.5):
                cue = take()  # pause -> new cue
                if cue:
                    yield cue
            if not buf:
                buf_profile = profile
                buf_lang = seg_lang
                buf_cue_lang = seg_cue_lang
                buf_weight = 0.0
            buf.append((w.start, w.end, text))
            buf_weight += count_weighted(text, buf_profile)
            dur = buf[-1][1] - buf[0][0]
            if ends_with_terminator(text, buf_profile) and dur >= 0.5:
                cue = take()
                if cue:
                    yield cue
            elif (buf_weight >= 2 * buf_profile.get("max_chars_per_line", 42)
                  or dur >= buf_profile.get("max_duration_s", 6.0)):
                cue = take()
                if cue:
                    yield cue
    cue = take()
    if cue:
        yield cue


def _cues_from_words_rich(segments, profile_resolver=None):
    """Yield (start, end, text, profile, weighted_chars) cues from words.

    Profile-aware (see language_profiles.py): no-space scripts (zh/ja/th)
    are joined without spaces, terminators/limits come from the segment's
    language profile, and a language switch flushes the cue. Whisper's
    segment timestamps often stretch a cue until the next segment starts
    (back-to-back, sometimes minutes long); word timestamps do not.
    """
    for start, end, text, profile, weight, _lang, _words in _rich_word_cues(segments, profile_resolver):
        yield (start, end, text, profile, weight)


def cues_from_words(segments, profile_resolver=None):
    """Yield (start, end, text) cues built from word-level timestamps."""
    for start, end, text, _profile, _weight in _cues_from_words_rich(segments, profile_resolver):
        yield (start, end, text)


def adjusted_end(start: float, end: float, next_start, profile=None,
                 weighted_chars=None) -> float:
    """Pad cue end a little and guarantee a readable minimum display time
    (profile min duration / chars-per-second), leaving an 80ms gap before
    the next cue so subtitles never butt against each other."""
    if profile is None:
        min_dur = 0.9
    else:
        min_dur = float(profile.get("min_duration_s", 1.0))
        if weighted_chars:
            min_dur = max(min_dur, weighted_chars / float(profile.get("max_cps", 17)))
    desired = max(end + 0.12, start + min_dur)
    if next_start is not None:
        limit = next_start - 0.08
        if desired > limit:
            desired = limit
    if desired <= start:
        desired = end if end > start else start + 0.05
    return desired


def adjusted_word_cues(segments, profile_resolver=None):
    """Word cues with padded, non-overlapping ends (needs 1-cue lookahead)."""
    pending = None
    for cue in _cues_from_words_rich(segments, profile_resolver):
        if pending is not None:
            yield (pending[0],
                   adjusted_end(pending[0], pending[1], cue[0], pending[3], pending[4]),
                   pending[2])
        pending = cue
    if pending is not None:
        yield (pending[0],
               adjusted_end(pending[0], pending[1], None, pending[3], pending[4]),
               pending[2])


def adjusted_word_cue_objects(segments, profile_resolver=None, lang_resolver=None):
    """Word cues as Cue objects with padded, non-overlapping ends.

    Same ends/texts as adjusted_word_cues, plus per-cue ``words`` and
    ``lang`` preserved (speaker is None — diarization fills that later).
    """
    pending = None

    def to_cue(item, next_start):
        start, end, text, profile, weight, lang, words = item
        return Cue(0, float(start),
                   float(adjusted_end(start, end, next_start, profile, weight)),
                   text, speaker=None, lang=lang,
                   words=[(float(s), float(e), str(w)) for s, e, w in words] or None)

    for cue in _rich_word_cues(segments, profile_resolver, lang_resolver):
        if pending is not None:
            yield to_cue(pending, cue[0])
        pending = cue
    if pending is not None:
        yield to_cue(pending, None)


def write_word_cues(f, segments, fmt: str = "srt", verbose: bool = True,
                    profile_resolver=None, lang_resolver=None) -> int:
    cue_objs = list(adjusted_word_cue_objects(segments, profile_resolver,
                                              lang_resolver))
    return _write_cue_objects(f, cue_objs, fmt=fmt, verbose=verbose)


def chunk_ranges(intervals, total_samples, max_span_s=27.0, max_gap_s=4.0, sr=16000):
    """Group speech intervals into <=max_span_s chunks for per-chunk language
    detection. Breaks at pauses >= max_gap_s; long continuous speech is cut
    into max_span_s pieces. Returns [(start_sample, end_sample), ...]."""
    max_span = int(max_span_s * sr)
    max_gap = int(max_gap_s * sr)
    chunks = []
    start = end = None
    for s, e in intervals:
        s, e = max(0, s), min(total_samples, e)
        if e <= s:
            continue
        pieces = []
        cur = s
        while e - cur > max_span:
            pieces.append((cur, cur + max_span))
            cur += max_span
        pieces.append((cur, e))
        for ps, pe in pieces:
            if start is None:
                start, end = ps, pe
            elif ps - end <= max_gap and pe - start <= max_span:
                end = pe
            else:
                chunks.append((start, end))
                start, end = ps, pe
    if start is not None:
        chunks.append((start, end))
    return chunks


def transcribe_mixed(model, audio, beam_size=5, verbose: bool = True, vad_threshold: float = 0.5,
                     min_speech_ms: int = 250):
    """Transcribe multilingual audio: detect the language per chunk.

    Stock Whisper locks one language (from the first 30s) for the whole file,
    which garbles later language switches. Here the audio is cut at pauses
    into <=27s chunks, each chunk is auto-detected and transcribed on its
    own, and word times are shifted back to absolute positions. Short
    interjections (<2s of speech) reuse the previous chunk's language.
    Returns (segments, info) with the same shape as WhisperModel.transcribe.
    """
    from types import SimpleNamespace as NS

    from faster_whisper.vad import VadOptions, get_speech_timestamps

    sr = 16000
    vad = VadOptions(threshold=vad_threshold, min_speech_duration_ms=min_speech_ms,
                     max_speech_duration_s=27, min_silence_duration_ms=500,
                     speech_pad_ms=100)
    intervals = [(d["start"], d["end"]) for d in get_speech_timestamps(audio, vad)]
    ranges = chunk_ranges(intervals, len(audio), sr=sr)
    duration = len(audio) / sr
    if not ranges:
        return [], NS(language="mixed (per-chunk)", language_probability=1.0, duration=duration)

    all_segments = []
    last_lang = None
    for i, (s, e) in enumerate(ranges):
        prev_end = ranges[i - 1][1] if i > 0 else 0
        next_start = ranges[i + 1][0] if i + 1 < len(ranges) else len(audio)
        pad_l = min(int(0.25 * sr), s - prev_end)
        pad_r = min(int(0.25 * sr), next_start - e)
        cs, ce = s - pad_l, e + pad_r
        lang_arg = last_lang if ((e - s) / sr < 2.0 and last_lang) else None
        segs, info = model.transcribe(
            audio[cs:ce], language=lang_arg, task="transcribe", beam_size=beam_size,
            vad_filter=False, word_timestamps=True, condition_on_previous_text=False,
        )
        if verbose:
            print(f"  chunk {i + 1}/{len(ranges)} {s / sr:.1f}s-{e / sr:.1f}s "
                  f"lang={info.language} (p={info.language_probability:.0%})")
        last_lang = info.language
        offset = cs / sr  # segment times are relative to the padded chunk start
        for seg in segs:
            words = [NS(start=w.start + offset, end=w.end + offset,
                        word=w.word, probability=w.probability) for w in (seg.words or [])]
            all_segments.append(NS(start=seg.start + offset, end=seg.end + offset,
                                   text=seg.text, words=words, language=info.language))
    return all_segments, NS(language="mixed (per-chunk)", language_probability=1.0, duration=duration)


def resolve_device_compute(args) -> tuple[str, str]:
    device = args.device
    if device == "auto":
        try:
            import ctranslate2
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    compute = ("float16" if device == "cuda" else "int8") if args.compute == "auto" else args.compute
    return device, compute


def default_data_dir() -> Path:
    """Per-user SRTMaker data dir (packs/models), beside-installed-build aware."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "SRTMaker"


def _apply_diarize(cue_objs, audio_array, data_dir, verbose=True):
    """Label speakers via sherpa-onnx when the optional pack is downloaded.

    Never fails transcription: any problem (missing pack/lib) warns and the
    unlabelled cues are returned unchanged.
    """
    try:
        import diarize as _diarize

        pack_dir = Path(data_dir) / "diarization_models"
        if not _diarize.pack_ready(pack_dir):
            print("WARNING: diarization skipped: speaker models not downloaded "
                  "(GUI: Download speaker models, or CLI --diarize --download-packs).",
                  file=sys.stderr)
            return cue_objs
        paths = _diarize.pack_paths(pack_dir)
        turns = _diarize.diarize_audio(
            audio_array, sr=16000,
            segmentation_model=str(paths["segmentation"]),
            embedding_model=str(paths["embedding"]))
        if verbose:
            print(f"Diarization: {len(turns)} speaker turn(s).")
        return _diarize.assign_speakers(cue_objs, turns)
    except Exception as e:  # diarization is best-effort, never fatal
        print(f"WARNING: diarization skipped: {e}", file=sys.stderr)
        return cue_objs


def _apply_translation(cue_objs, translate_to, data_dir, verbose=True):
    """Translate cues offline with downloaded Argos packs (packs.py).

    Missing packs warn and keep the original cues (use --download-packs or
    the GUI download button first; nothing downloads implicitly here).
    """
    try:
        import packs as _packs

        tgt = normalize_code(translate_to)
        out = _packs.translate_cues(cue_objs, tgt, Path(data_dir) / "packs")
        if verbose:
            print(f"Translated {len(out)} cue(s) to '{tgt}' (offline packs).")
        return out
    except Exception as e:  # keep the transcript on any pack problem
        print(f"WARNING: translation skipped: {e}", file=sys.stderr)
        return cue_objs


def ensure_packs_for_translate(translate_to, src_code, data_dir, verbose=True) -> bool:
    """Download missing Argos packs for src->translate_to (direct or via en).

    Explicit user action only (--download-packs / GUI button). Returns False
    when the source language is auto/mixed (unknown until transcription —
    download packs for a concrete source language instead).
    """
    try:
        import packs as _packs

        tgt = normalize_code(translate_to)
        src = normalize_code(src_code) if src_code else ""
        if not src or src in ("auto", "mixed") or src not in known_codes():
            print("WARNING: cannot download translation packs for auto/mixed source; "
                  "pick a concrete --language (or use the GUI's concrete language).",
                  file=sys.stderr)
            return False
        if src == tgt:
            return True
        packs_dir = Path(data_dir) / "packs"
        index = _packs.fetch_index()
        for info in _packs.find_packs(src, tgt, index=index):
            if _packs.is_installed(info.src, info.tgt, packs_dir):
                continue
            if verbose:
                print(f"Downloading translation pack {info.src}->{info.tgt} ({info.name}) ...")
            _packs.download_pack(info, packs_dir)
            if verbose:
                print(f"Installed pack {info.src}->{info.tgt}.")
        return True
    except Exception as e:
        print(f"WARNING: translation pack download failed: {e}", file=sys.stderr)
        return False


def transcribe_file(model, audio: Path, out_path: Path, language: str, timing: str,
                    output_format: str, beam_size: int, verbose: bool = True,
                    audio_mode: str = "none", translate_to=None, diarize: bool = False,
                    data_dir=None) -> int:
    """Transcribe one file to out_path (streamed via a .tmp suffix). Returns cue count."""
    if verbose:
        print("Decoding audio to 16 kHz mono ...")
    audio_array = decode_audio_16k(audio)
    if verbose:
        print(f"Decoded {len(audio_array) / 16000:.1f}s of audio.")
    if audio_mode in ("quiet", "noisy", "movie"):
        audio_array = enhance_audio(audio_array, audio_mode)
        if verbose:
            print(f"Audio enhancement ({audio_mode}) applied.")
    opts = decoding_options(audio_mode)
    # Normalise aliases (zh-TW -> zh, pt_BR -> pt, ...); unknown codes fall
    # back to auto-detect with a warning instead of a cryptic model error.
    detected = {"language": None}
    if language not in ("auto", "mixed"):
        normalized = normalize_code(language)
        if normalized in known_codes():
            language = normalized
            detected["language"] = normalized
        else:
            print(f"WARNING: unknown language code {language!r}; using auto-detect.")
            language = "auto"

    def _profile_resolver(seg):
        lang = getattr(seg, "language", None) or detected["language"] or "de"
        return get_profile(lang)

    def _lang_resolver(seg):
        lang = getattr(seg, "language", None) or detected["language"] or "de"
        return normalize_code(lang)

    if language == "mixed":
        segments, info = transcribe_mixed(model, audio_array, beam_size=beam_size, verbose=verbose,
                                          vad_threshold=opts["vad_parameters"].get("threshold", 0.5),
                                          min_speech_ms=opts["vad_parameters"].get("min_speech_duration_ms", 250))
    else:
        segments, info = model.transcribe(
            audio_array,
            language=None if language == "auto" else language,
            task="transcribe",
            beam_size=beam_size,
            vad_filter=True,
            vad_parameters=opts["vad_parameters"],
            no_speech_threshold=opts["no_speech_threshold"],
            log_prob_threshold=opts["log_prob_threshold"],
            **opts.get("extra", {}),
            without_timestamps=False,
            word_timestamps=(timing == "words"),
        )
    detected["language"] = getattr(info, "language", None) or detected["language"]
    if verbose:
        print(f"Detected language: {info.language} (p={info.language_probability:.0%}), "
              f"duration: {info.duration:.1f}s")
    # Optional post-processing on the finished cue list (diarize, then
    # translate). Both are best-effort and only run when requested.
    post_objs = None
    if diarize or translate_to:
        eff_data = Path(data_dir) if data_dir else default_data_dir()
        if timing == "words":
            post_objs = list(adjusted_word_cue_objects(
                segments, _profile_resolver, _lang_resolver))
        else:
            post_objs = _segments_to_cues(segments)
            for _c in post_objs:
                _c.lang = detected["language"]
        if diarize:
            post_objs = _apply_diarize(post_objs, audio_array, eff_data, verbose=verbose)
        if translate_to:
            post_objs = _apply_translation(post_objs, translate_to, eff_data, verbose=verbose)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
            if post_objs is not None:
                count = _write_cue_objects(f, post_objs, fmt=output_format, verbose=verbose)
            elif timing == "words":
                count = write_word_cues(f, segments, fmt=output_format, verbose=verbose,
                                        profile_resolver=_profile_resolver,
                                        lang_resolver=_lang_resolver)
            else:
                count = write_srt(segments, f, fmt=output_format, verbose=verbose)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    tmp_path.replace(out_path)
    return count


_WORKER_MODEL = None


def _init_worker(model_id: str, device: str, compute: str, offline: bool) -> None:
    global _WORKER_MODEL
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from faster_whisper import WhisperModel
    try:
        _WORKER_MODEL = WhisperModel(model_id, device=device, compute_type=compute,
                                     local_files_only=offline)
    except Exception:
        if device != "cuda":
            raise
        # Auto-selected CUDA but the libs/driver are unusable: fall back to
        # CPU instead of failing the whole batch (non-technical users).
        print("WARNING: CUDA model load failed in worker; retrying on CPU (int8).",
              file=sys.stderr)
        _WORKER_MODEL = WhisperModel(model_id, device="cpu", compute_type="int8",
                                     local_files_only=offline)


def _worker_transcribe(task: dict) -> dict:
    """Process-pool worker: transcribe one planned file, never raise."""
    t0 = time.time()
    audio = Path(task["audio"])
    out_path = Path(task["out_path"])
    try:
        count = transcribe_file(_WORKER_MODEL, audio, out_path, task["language"],
                                task["timing"], task["output_format"], task["beam_size"],
                                verbose=False, audio_mode=task.get("audio_mode", "none"),
                                translate_to=task.get("translate_to"),
                                diarize=bool(task.get("diarize", False)),
                                data_dir=task.get("data_dir"))
        return {"audio": str(audio), "out": str(out_path), "count": count,
                "seconds": time.time() - t0, "error": None}
    except Exception as e:
        return {"audio": str(audio), "out": str(out_path), "count": 0,
                "seconds": time.time() - t0, "error": str(e)}


def run_parallel(plans, args, device: str, compute: str) -> int:
    """Transcribe planned (audio, out_path) pairs in worker processes.

    Each worker loads its own model copy, so jobs>1 multiplies RAM/VRAM use.
    Workers are quiet; the parent prints one Done/ERROR line per file as
    futures complete (the GUI progress parser keys off those lines).
    """
    jobs = min(args.jobs, len(plans))
    print(f"Parallel: {len(plans)} file(s) on {jobs} worker(s) ...")
    eff_data = getattr(args, "data_dir", None) or str(default_data_dir())
    tasks = [{"audio": str(a), "out_path": str(o), "language": args.language,
              "timing": args.timing, "output_format": args.output_format,
              "beam_size": args.beam_size, "audio_mode": args.audio_mode,
              "translate_to": getattr(args, "translate_to", None),
              "diarize": bool(getattr(args, "diarize", False)),
              "data_dir": eff_data} for a, o in plans]
    try:
        with ProcessPoolExecutor(max_workers=jobs, initializer=_init_worker,
                                 initargs=(args.model, device, compute, args.offline)) as ex:
            futures = {ex.submit(_worker_transcribe, t): t for t in tasks}
            for fut in as_completed(futures):
                res = fut.result()
                if res["error"]:
                    print(f"ERROR transcribing {res['audio']}: {res['error']}", file=sys.stderr)
                    if "cublas" in res["error"] or "cuda" in res["error"].lower():
                        print("Hint: CUDA DLLs missing - install requirements.txt "
                              "(nvidia-cublas-cu12, nvidia-cuda-runtime-cu12), "
                              "or rerun with --device cpu.", file=sys.stderr)
                else:
                    print(f"Done: {res['out']}  ({res['count']} subtitles, {res['seconds']:.1f}s)")
    except Exception as e:
        print(f"ERROR running parallel workers: {e}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline audio/video -> SRT (German by default)")
    ap.add_argument("inputs", nargs="+", help="Audio/video file(s) or a folder")
    ap.add_argument("--model", default="large-v3-turbo",
                    help="Whisper model: tiny|base|small|medium|large-v3-turbo|large-v3 (default: large-v3-turbo)")
    ap.add_argument("--language", default="de",
                    help="Language code, e.g. de, en, fa; aliases like zh-TW/pt-BR accepted (default: de "
                         "for compatibility — the GUI defaults new installs to 'auto'). 'auto' detects "
                         "once from the start; 'mixed' detects the language per chunk.")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="default: auto")
    ap.add_argument("--output-dir", default=None, help="Where to put output files (default: next to each audio file)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing output file")
    ap.add_argument("--offline", action="store_true", help="Never touch network; use cached model only")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=1,
                    help="Parallel worker processes for batches of files (default: 1 = sequential). "
                         "Each worker loads its own model copy, so RAM/VRAM use grows with jobs. "
                         "A single file is not sped up by jobs>1.")
    ap.add_argument("--compute", default="auto",
                    choices=["auto", "float16", "float32", "int8", "int8_float16", "int8_float32"],
                    help="Weight compute type. auto: float16 on CUDA, int8 on CPU. "
                         "Use int8_float16 for int8-quantized models (e.g. Persian CT2) on GPU.")
    ap.add_argument("--timing", default="words", choices=["words", "segments"],
                    help="'words' (default): cue times from per-word timestamps — accurate starts/ends. "
                         "'segments': raw Whisper segment times (faster, often back-to-back/wrong).")
    ap.add_argument("--output-format", default="srt", choices=["srt", "vtt", "txt", "ass", "json"],
                    help="Output format (default: srt). 'txt' is a plain transcript, one cue per line. "
                         "'ass'/'json' carry per-cue words/language (json) or speaker styles (ass).")
    ap.add_argument("--audio-mode", default="none", choices=["none", "quiet", "noisy", "movie"],
                    help="'quiet': boost low-volume speech + sensitive VAD. 'noisy': light denoise + "
                         "normalization for crowded/noisy places. 'movie': dynamics compression + "
                         "high-pass/denoise + deterministic decoding for loud film/TV mixes. "
                         "Default: none (untouched audio).")
    ap.add_argument("--translate-to", default=None, metavar="CODE",
                    help="Translate subtitles to CODE (e.g. en, de, fa) offline with downloaded "
                         "Argos packs (see --download-packs). Source = --language/detected per cue.")
    ap.add_argument("--diarize", action="store_true",
                    help="Label speakers (Speaker 1/2...) via the optional sherpa-onnx pack "
                         "(see --download-packs). Off by default; best-effort, never fatal.")
    ap.add_argument("--download-packs", action="store_true",
                    help="Before transcribing, download missing optional packs: translation packs "
                         "for --language -> --translate-to and/or the diarization models.")
    ap.add_argument("--data-dir", default=None,
                    help="Where offline packs live (default: %%LOCALAPPDATA%%\\SRTMaker). "
                         "The GUI passes its own app-data folder.")
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error("--jobs must be >= 1")

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("Missing package 'faster-whisper'.\nInstall it with:\n  pip install -r requirements.txt", file=sys.stderr)
        return 2

    files = collect_inputs(args.inputs)
    if not files:
        print("No supported audio files found.", file=sys.stderr)
        return 1

    device, compute = resolve_device_compute(args)

    # Plan outputs first (also prints SKIP lines); workers/sequential loop
    # then only deal with files that actually need transcribing.
    plans: list[tuple[Path, Path]] = []
    ext = {"srt": ".srt", "vtt": ".vtt", "txt": ".txt", "ass": ".ass", "json": ".json"}[args.output_format]
    for audio in files:
        out_dir = Path(args.output_dir) if args.output_dir else audio.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / (audio.stem + ext)
        if out_path.exists() and not args.overwrite:
            print(f"SKIP (exists, use --overwrite): {out_path}")
            continue
        plans.append((audio, out_path))

    eff_data_dir = Path(args.data_dir) if args.data_dir else default_data_dir()
    args.data_dir = str(eff_data_dir)
    if args.download_packs:
        if args.diarize:
            try:
                import diarize as _diarize

                _diarize.download_pack(
                    eff_data_dir / "diarization_models",
                    progress_cb=lambda fn, done, total: print(
                        f"  {fn}: {done / 1e6:.1f}/{total / 1e6:.1f} MB", flush=True) if total else None)
                print("Diarization models downloaded.")
            except Exception as e:
                print(f"WARNING: diarization pack download failed: {e}", file=sys.stderr)
        if args.translate_to:
            ensure_packs_for_translate(args.translate_to, args.language, eff_data_dir)

    if args.jobs > 1 and len(plans) > 1:
        print(f"Model '{args.model}' on {device} ({compute}) ...")
        return run_parallel(plans, args, device, compute)

    print(f"Loading model '{args.model}' on {device} ({compute}) ...")
    print("(First run downloads the model once; afterwards it works fully offline.)")
    t0 = time.time()
    try:
        model = WhisperModel(args.model, device=device, compute_type=compute,
                             local_files_only=args.offline)
    except Exception as e:
        if device == "cuda" and args.device == "auto":
            # CUDA was auto-selected but libs/driver are unusable: retry on
            # CPU (int8) instead of failing — the common case on user PCs.
            print(f"WARNING: CUDA model load failed ({e}); retrying on CPU (int8).",
                  file=sys.stderr)
            device, compute = "cpu", "int8"
            try:
                model = WhisperModel(args.model, device=device, compute_type=compute,
                                     local_files_only=args.offline)
            except Exception as e2:
                print(f"ERROR loading model: {e2}\nTip: run once online, or download '{args.model}' first.", file=sys.stderr)
                return 1
        else:
            print(f"ERROR loading model: {e}\nTip: run once online, or download '{args.model}' first.", file=sys.stderr)
            return 1
    print(f"Model ready in {time.time()-t0:.1f}s. Files: {len(files)}")

    for audio, out_path in plans:
        print(f"\nTranscribing: {audio}  (language={args.language})")
        t0 = time.time()
        try:
            count = transcribe_file(model, audio, out_path, args.language, args.timing,
                                    args.output_format, args.beam_size, verbose=True,
                                    audio_mode=args.audio_mode,
                                    translate_to=args.translate_to,
                                    diarize=args.diarize,
                                    data_dir=str(eff_data_dir))
        except Exception as e:
            print(f"ERROR transcribing {audio}: {e}", file=sys.stderr)
            if "cublas" in str(e) or "cuda" in str(e).lower():
                print("Hint: CUDA DLLs missing - install requirements.txt "
                      "(nvidia-cublas-cu12, nvidia-cuda-runtime-cu12), "
                      "or rerun with --device cpu.", file=sys.stderr)
            continue
        print(f"Done: {out_path}  ({count} subtitles, {time.time()-t0:.1f}s)")

    return 0


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()  # required for frozen (PyInstaller) worker spawn
    raise SystemExit(main())
