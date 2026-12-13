"""Shared subtitle cue model, parsers/serializers and pure editor ops.

Pure stdlib (plus the local ``language_profiles`` module for weighted
character counting). No GUI, audio or network code lives here, so this
module is trivially headless-testable and safe to import from the CLI
backend, the Tk GUI, and future pack/diarization workers.

Shared contract (other Phase-2 modules depend on this exact shape)::

    @dataclass
    class Cue:
        id: int; start: float; end: float; text: str
        speaker: str | None = None
        lang: str | None = None
        words: list[tuple[float, float, str]] | None = None  # (start, end, word)

Conventions
-----------
* Times are seconds (float). Text is stored in logical order, UTF-8 safe
  (Persian/Arabic is never reshaped/reordered here).
* Parsers renumber ids 1..n and skip empty-text blocks.
* Serializers skip empty-text cues and renumber SRT cues 1..n regardless
  of the incoming ``id`` values.
* ``on_cue(start, end, text)`` (where a serializer accepts it) is invoked
  once per *written* cue, in order, with format-specific plain text:
  SRT passes the stripped cue text (internal newlines kept, matching the
  legacy backend), VTT/TXT/ASS/JSON pass whitespace-collapsed single-line
  text without any markup. The backend uses this to reproduce the legacy
  ``[HH:MM:SS,mmm --> HH:MM:SS,mmm] text`` stdout lines the GUI progress
  parser depends on.
* Editor ops are PURE: every op returns a NEW list of NEW ``Cue`` objects
  and never mutates its input list or cues. Ids are always renumbered
  1..n in the returned list. Use ``clone_cues`` for undo snapshots.
  The one deliberate exception is ``find_replace``: per its contract it
  returns the int replacement count and mutates the passed cue objects
  in place (ids renumbered in place). ``find_replace_cues`` is the pure
  variant returning ``(new_cues, count)`` for callers that prefer it.
"""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, replace

try:
    from language_profiles import count_weighted, get_profile, join_fragments
except Exception:  # cues.py copied alone: degrade to len()/space behaviour
    def get_profile(_code=None):  # type: ignore
        return {"joiner": " ", "count_mode": "graphemes"}

    def count_weighted(text, _profile=None):  # type: ignore
        return float(len(text or ""))

    def join_fragments(fragments, _profile=None):  # type: ignore
        return " ".join(fragments)


@dataclass
class Cue:
    id: int
    start: float
    end: float
    text: str
    speaker: str | None = None
    lang: str | None = None
    words: list[tuple[float, float, str]] | None = None  # (start, end, word)

    @property
    def duration(self) -> float:
        return float(self.end) - float(self.start)


# --------------------------------------------------------------- timestamps
_TS_RE = re.compile(r"^(?:(\d+):)?(\d+):(\d+)(?:[.,](\d+))?$")
_BARE_RE = re.compile(r"^\d+(?:[.,]\d+)?$")


def parse_timestamp(value) -> float:
    """Parse 'HH:MM:SS,mmm' / 'MM:SS.mmm' / 'H:MM:SS.cc' or bare seconds.

    Tolerant about comma/dot separators and missing hours/fraction.
    Raises ValueError on garbage.
    """
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if _BARE_RE.match(s):
        return float(s.replace(",", "."))
    m = _TS_RE.match(s)
    if not m:
        raise ValueError(f"not a timestamp: {value!r}")
    hours, minutes, seconds, frac = m.groups()
    ms = int((frac + "000")[:3]) if frac else 0
    total = int(seconds) * 1000 + ms + int(minutes) * 60_000
    if hours:
        total += int(hours) * 3_600_000
    return total / 1000.0


def format_timestamp(seconds: float, millis_sep: str = ",") -> str:
    """'HH:MM:SS,mmm' — identical rounding/clamping to audio_to_srt.fmt_ts."""
    if seconds < 0:
        seconds = 0
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{millis_sep}{ms:03d}"


# Backwards-friendly alias (the backend's historical name).
fmt_ts = format_timestamp


def _format_ass_timestamp(seconds: float) -> str:
    """ASS 'H:MM:SS.cc' (centiseconds)."""
    if seconds < 0:
        seconds = 0
    cs_total = int(round(seconds * 100))
    h, cs_total = divmod(cs_total, 360_000)
    m, cs_total = divmod(cs_total, 6_000)
    s, cs = divmod(cs_total, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


# ------------------------------------------------------------------- helpers
def _unescape(text: str) -> str:
    return html.unescape(text).replace("\xa0", " ")


def _strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text)


_VOICE_OPEN_RE = re.compile(r"<v\s+([^>]+)>", re.IGNORECASE)
_VOICE_TAG_RE = re.compile(r"</?v\b[^>]*>", re.IGNORECASE)


def _extract_voice(text: str):
    """Return (speaker_or_None, text_without_voice_tags)."""
    m = _VOICE_OPEN_RE.search(text)
    speaker = None
    if m:
        speaker = m.group(1).strip().strip("\"'") or None
    return speaker, _VOICE_TAG_RE.sub("", text)


def _clean_text(raw: str, *, strip_tags: bool):
    speaker, text = _extract_voice(raw) if strip_tags else (None, raw)
    if strip_tags:
        text = _strip_tags(text)
        text = _unescape(text)
        lines = [line.rstrip() for line in text.strip().splitlines()]
        return speaker, "\n".join(lines).strip()
    text = _unescape(text)
    return None, "\n".join(line.rstrip() for line in text.strip().splitlines()).strip()


def _blocks(text: str) -> list[list[str]]:
    """Split normalised text into blank-line-separated blocks of lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    blocks = []
    current: list[str] = []
    for line in text.split("\n"):
        if line.strip() == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(line)
    if current:
        blocks.append(current)
    return blocks


def _parse_timing_line(line: str):
    left, _, right = line.partition("-->")
    start_token = left.strip().split()[-1] if left.strip() else ""
    end_token = right.strip().split()[0] if right.strip() else ""
    return parse_timestamp(start_token), parse_timestamp(end_token)


def _collapse(text: str) -> str:
    """Single-line collapse (legacy VTT/TXT whitespace behaviour)."""
    return " ".join(str(text).split())


def _multiline_clean(text: str) -> str:
    """Per-line whitespace collapse with newlines kept (VTT output)."""
    lines = []
    for line in str(text).strip().splitlines():
        cleaned = " ".join(line.split())
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def _sanitize_speaker_name(speaker) -> str:
    return " ".join(str(speaker or "").replace(",", " ").replace("{", " ")
                    .replace("}", " ").replace("<", " ").replace(">", " ")
                    .split())


# ------------------------------------------------------------------- cloning
def clone_cue(cue: Cue) -> Cue:
    return replace(cue, words=list(cue.words) if cue.words is not None else None)


def clone_cues(cues) -> list[Cue]:
    """Deep-enough copy of a cue list (the undo/redo snapshot primitive)."""
    return [clone_cue(c) for c in cues]


def renumber(cues) -> list[Cue]:
    """New list of copies with ids renumbered 1..n (input untouched)."""
    out = []
    for i, cue in enumerate(cues):
        copied = clone_cue(cue)
        copied.id = i + 1
        out.append(copied)
    return out


# ------------------------------------------------------------------ parsers
def parse_srt(text: str) -> list[Cue]:
    """Tolerant SRT parser: optional indices, dot/comma millis, multiline."""
    cues: list[Cue] = []
    for block in _blocks(text or ""):
        timing_idx = next((i for i, ln in enumerate(block) if "-->" in ln), None)
        if timing_idx is None:
            continue
        try:
            start, end = _parse_timing_line(block[timing_idx])
        except (ValueError, IndexError):
            continue
        raw = "\n".join(block[timing_idx + 1:])
        speaker, cleaned = _clean_text(raw, strip_tags=False)
        # Tolerate (non-standard) <v Speaker>..</v> inside SRT text too.
        if "<v" in raw.lower():
            speaker, cleaned = _extract_voice(cleaned)
            cleaned = cleaned.strip()
        if not cleaned:
            continue
        cues.append(Cue(len(cues) + 1, float(start), float(end), cleaned,
                        speaker=speaker))
    return cues


def parse_vtt(text: str) -> list[Cue]:
    """Tolerant WebVTT parser: header, cue ids/settings, voice tags, entities."""
    raw_text = (text or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    lines = raw_text.split("\n")
    idx = 0
    while idx < len(lines) and lines[idx].strip() == "":
        idx += 1
    if idx < len(lines) and lines[idx].strip().upper().startswith("WEBVTT"):
        idx += 1
        # Header metadata lines run until the first blank line (or, in
        # tolerant files with no blank line, until the first cue timing).
        while (idx < len(lines) and lines[idx].strip() != ""
               and "-->" not in lines[idx]):
            idx += 1
    cues: list[Cue] = []
    for block in _blocks("\n".join(lines[idx:])):
        first = block[0].strip()
        upper = first.upper()
        if upper.startswith("NOTE") or upper == "STYLE" or upper == "REGION":
            continue
        timing_idx = next((i for i, ln in enumerate(block) if "-->" in ln), None)
        if timing_idx is None:
            continue
        try:
            start, end = _parse_timing_line(block[timing_idx])
        except (ValueError, IndexError):
            continue
        raw = "\n".join(block[timing_idx + 1:])
        speaker, cleaned = _clean_text(raw, strip_tags=True)
        if not cleaned:
            continue
        cues.append(Cue(len(cues) + 1, float(start), float(end), cleaned,
                        speaker=speaker))
    return cues


def _unescape_ass(text: str) -> str:
    # Single scan: escaped \{ \} \, and \N are literal text; a bare
    # {...} block is an override block and is dropped.
    out: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            if nxt in ("N", "n"):
                out.append("\n")
            elif nxt in ("{", "}", ","):
                out.append(nxt)
            else:
                out.append(ch)
                out.append(nxt)
            i += 2
        elif ch == "{":
            close = text.find("}", i + 1)
            if close == -1:
                break
            i = close + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_ass(text: str) -> list[Cue]:
    """Tolerant ASS parser (Dialogue lines; speaker from the Name field)."""
    fmt_fields = ["Layer", "Start", "End", "Style", "Name", "MarginL",
                  "MarginR", "MarginV", "Effect", "Text"]
    cues: list[Cue] = []
    in_events = False
    for raw_line in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.strip()
        if line.startswith("["):
            in_events = line.strip("[]").strip().lower() == "events"
            continue
        if not in_events:
            continue
        if line.lower().startswith("format:"):
            fmt_fields = [f.strip() for f in line.split(":", 1)[1].split(",") if f.strip()]
            continue
        if not line.lower().startswith("dialogue:"):
            continue
        payload = raw_line.split(":", 1)[1].lstrip() if ":" in raw_line else ""
        parts = payload.split(",", max(len(fmt_fields) - 1, 0))
        if len(parts) < 3:
            continue
        row = dict(zip(fmt_fields, parts))
        try:
            start = parse_timestamp(row.get("Start", "").strip())
            end = parse_timestamp(row.get("End", "").strip())
        except ValueError:
            continue
        cleaned = _unescape_ass(row.get("Text", "")).strip()
        if not cleaned:
            continue
        speaker = (row.get("Name") or "").strip() or None
        cues.append(Cue(len(cues) + 1, float(start), float(end), cleaned,
                        speaker=speaker))
    return cues


def parse_json(text: str) -> list[Cue]:
    """Parse the to_json shape (a list, or an object with a 'cues' list)."""
    data = json.loads(text)
    if isinstance(data, dict):
        data = data.get("cues") or []
    cues: list[Cue] = []
    for i, item in enumerate(data or []):
        if not isinstance(item, dict):
            continue
        words = item.get("words")
        parsed_words = None
        if words is not None:
            parsed_words = [(float(w[0]), float(w[1]), str(w[2]))
                            for w in words if len(w) >= 3]
        cues.append(Cue(
            int(item.get("id") or i + 1),
            float(item.get("start") or 0.0),
            float(item.get("end") or 0.0),
            str(item.get("text") or ""),
            speaker=item.get("speaker"),
            lang=item.get("lang"),
            words=parsed_words,
        ))
    return renumber([c for c in cues if c.text.strip()])


def parse_txt(text: str) -> list[Cue]:
    """Plain lines -> cues. '[ts --> ts] text' prefixes are honoured;
    bare lines get synthetic 2 s slots (timing is unknowable from .txt)."""
    cues: list[Cue] = []
    ts_prefix = re.compile(
        r"^\[(\d+:\d\d:\d\d[.,]\d+|\d+:\d\d[.,]\d+)\s*-->\s*"
        r"(\d+:\d\d:\d\d[.,]\d+|\d+:\d\d[.,]\d+)\]\s*(.*)$")
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m = ts_prefix.match(line)
        if m:
            start, end = parse_timestamp(m.group(1)), parse_timestamp(m.group(2))
            body = m.group(3).strip()
        else:
            start = float(len(cues) * 2)
            end = start + 2.0
            body = line
        if body:
            cues.append(Cue(len(cues) + 1, float(start), float(end), body))
    return cues


def parse_subtitles(text: str) -> list[Cue]:
    """Sniff the format from content (WEBVTT / ASS / JSON) else assume SRT."""
    stripped = (text or "").lstrip("\ufeff \t\r\n")
    head = stripped[:2048].upper()
    if stripped.startswith("WEBVTT"):
        return parse_vtt(text)
    if "[SCRIPT INFO]" in head or "[EVENTS]" in head:
        return parse_ass(text)
    if stripped[:1] in ("[", "{"):
        try:
            return parse_json(text)
        except Exception:
            pass
    return parse_srt(text)


# --------------------------------------------------------------- serializers
def to_srt(cues, on_cue=None) -> str:
    parts: list[str] = []
    n = 0
    for cue in cues:
        text = str(cue.text).strip()
        if not text:
            continue
        n += 1
        parts.append(
            f"{n}\n{format_timestamp(cue.start)} --> "
            f"{format_timestamp(cue.end)}\n{text}\n\n")
        if on_cue:
            on_cue(float(cue.start), float(cue.end), text)
    return "".join(parts)


def to_vtt(cues, on_cue=None) -> str:
    parts = ["WEBVTT\n\n"]
    for cue in cues:
        text = _multiline_clean(cue.text)
        if not text:
            continue
        plain = _collapse(cue.text)
        file_text = text
        speaker = _sanitize_speaker_name(cue.speaker)
        if speaker:
            file_text = f"<v {speaker}>{text}</v>"
        parts.append(
            f"{format_timestamp(cue.start, '.')} --> "
            f"{format_timestamp(cue.end, '.')}\n{file_text}\n\n")
        if on_cue:
            on_cue(float(cue.start), float(cue.end), plain)
    return "".join(parts)


def to_txt(cues, timestamps: bool = False, speakers: bool = False,
           on_cue=None) -> str:
    parts: list[str] = []
    for cue in cues:
        text = _collapse(cue.text)
        if not text:
            continue
        prefix = ""
        if timestamps:
            prefix += (f"[{format_timestamp(cue.start)} --> "
                       f"{format_timestamp(cue.end)}] ")
        if speakers and cue.speaker:
            prefix += f"{cue.speaker}: "
        parts.append(f"{prefix}{text}\n")
        if on_cue:
            on_cue(float(cue.start), float(cue.end), text)
    return "".join(parts)


_ASS_PALETTE = (
    "&H0000FFFF",  # yellow
    "&H00FFFF00",  # cyan
    "&H0000FF00",  # green
    "&H00FF00FF",  # magenta
    "&H000080FF",  # orange
    "&H00C080FF",  # pink
    "&H00FF0080",  # purple
    "&H0000FF80",  # lime
)
_ASS_STYLE_FORMAT = (
    "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,"
    "OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,"
    "ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,"
    "MarginL,MarginR,MarginV,Encoding")
_ASS_EVENT_FORMAT = (
    "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
    "Effect, Text")


def _ass_style_line(name: str, colour: str) -> str:
    return (f"Style: {name},Arial,20,{colour},&H00FFFFFF,&H00000000,"
            f"&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1")


def _escape_ass_text(text: str) -> str:
    out_lines = []
    for line in str(text).strip().splitlines():
        buf = []
        for ch in line:
            if ch == "{":
                buf.append("\\{")
            elif ch == "}":
                buf.append("\\}")
            elif ch == ",":
                buf.append("\\,")
            else:
                buf.append(ch)
        out_lines.append("".join(buf))
    return "\\N".join(out_lines)


def to_ass(cues, on_cue=None) -> str:
    written = [c for c in cues if str(c.text).strip()]
    speaker_styles: dict[str, str] = {}
    for cue in written:
        key = _sanitize_speaker_name(cue.speaker)
        if key and key not in speaker_styles:
            speaker_styles[key] = f"Speaker{len(speaker_styles) + 1}"
    lines = [
        "[Script Info]",
        "Title: SRTMaker subtitles",
        "ScriptType: v4.00+",
        "PlayResX: 384",
        "PlayResY: 288",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        _ASS_STYLE_FORMAT,
        _ass_style_line("Default", "&H00FFFFFF"),
    ]
    for i, (speaker, style_name) in enumerate(speaker_styles.items()):
        colour = _ASS_PALETTE[i % len(_ASS_PALETTE)]
        lines.append(_ass_style_line(style_name, colour))
    lines += ["", "[Events]", _ASS_EVENT_FORMAT]
    for cue in written:
        key = _sanitize_speaker_name(cue.speaker)
        style = speaker_styles.get(key, "Default") if key else "Default"
        lines.append(
            f"Dialogue: 0,{_format_ass_timestamp(cue.start)},"
            f"{_format_ass_timestamp(cue.end)},{style},{key or ''},"
            f"0,0,0,,{_escape_ass_text(cue.text)}")
        if on_cue:
            on_cue(float(cue.start), float(cue.end), _collapse(cue.text))
    return "\n".join(lines) + "\n"


def to_json(cues, on_cue=None) -> str:
    rows = []
    for cue in cues:
        text = str(cue.text).strip()
        if not text:
            continue
        row = {
            "id": int(cue.id) if cue.id else len(rows) + 1,
            "start": float(cue.start),
            "end": float(cue.end),
            "text": text,
            "speaker": cue.speaker,
            "lang": cue.lang,
        }
        if cue.words is not None:
            row["words"] = [[float(s), float(e), str(w)] for s, e, w in cue.words]
        rows.append(row)
        if on_cue:
            on_cue(float(cue.start), float(cue.end), _collapse(cue.text))
    return json.dumps(rows, ensure_ascii=False, indent=2) + "\n"


# ---------------------------------------------------------------------- CPS
def weighted_chars(cue: Cue, profile=None) -> float:
    if profile is not None:
        return count_weighted(cue.text, profile)
    if cue.lang:
        return count_weighted(cue.text, get_profile(cue.lang))
    return float(len(cue.text))


def cps(cue: Cue, profile=None) -> float:
    """Weighted chars-per-second. ``profile`` (a language_profiles dict)
    wins; else the cue's ``lang`` profile; else plain ``len(text)``."""
    dur = float(cue.end) - float(cue.start)
    if dur <= 0:
        return 0.0
    return weighted_chars(cue, profile) / dur


# -------------------------------------------------------------- editor ops
def _check_idx(cues, idx, what="cue index"):
    if not (0 <= idx < len(cues)):
        raise IndexError(f"{what} out of range: {idx}")


def _join_words(words, lang) -> str:
    fragments = [w for _, _, w in words]
    try:
        return join_fragments(fragments, get_profile(lang)).strip()
    except Exception:
        return " ".join(fragments).strip()


def _join_texts(left: str, right: str, lang) -> str:
    left, right = left.strip(), right.strip()
    if not left:
        return right
    if not right:
        return left
    try:
        joiner = get_profile(lang).get("joiner", " ")
    except Exception:
        joiner = " "
    return f"{left}{joiner}{right}" if joiner == "" else f"{left} {right}"


def _split_text_at_fraction(text: str, fraction: float):
    """Split at the whitespace nearest the proportional char position."""
    stripped = str(text).strip()
    if len(stripped) <= 1:
        return stripped, ""
    target = int(round(len(stripped) * fraction))
    target = min(max(target, 1), len(stripped) - 1)
    spaces = [i for i, ch in enumerate(stripped) if ch.isspace()]
    if spaces:
        idx = min(spaces, key=lambda i: (abs(i - target), i))
        if 0 < idx < len(stripped):
            return stripped[:idx].strip(), stripped[idx:].strip()
    return stripped[:target].strip(), stripped[target:].strip()


def split_cue(cues, idx: int, at_time: float) -> list[Cue]:
    """Split cue ``idx`` at ``at_time`` (clamped >=1ms inside the cue).

    Text is split by word times when ``words`` are present (and both sides
    get words), otherwise proportionally by character fraction, preferring
    the nearest whitespace. Speaker/lang are preserved on both halves.
    """
    cues = list(cues)
    _check_idx(cues, idx)
    orig = cues[idx]
    result = clone_cues(cues)
    start, end = float(orig.start), float(orig.end)
    duration = end - start
    if duration < 0.002 or not str(orig.text).strip():
        return renumber(result)
    at = min(max(float(at_time), start + 0.001), end - 0.001)
    fraction = (at - start) / duration if duration > 0 else 0.5

    left_words = right_words = None
    left_text = right_text = None
    if orig.words:
        left_words = [(float(s), float(e), str(w)) for s, e, w in orig.words
                      if float(s) < at]
        right_words = [(float(s), float(e), str(w)) for s, e, w in orig.words
                       if float(s) >= at]
        if left_words and right_words:
            lw = _join_words(left_words, orig.lang)
            rw = _join_words(right_words, orig.lang)
            if lw and rw:
                left_text, right_text = lw, rw
    if left_text is None:
        left_text, right_text = _split_text_at_fraction(orig.text, fraction)
        if orig.words:
            left_words = [(float(s), float(e), str(w)) for s, e, w in orig.words
                          if float(s) < at] or None
            right_words = [(float(s), float(e), str(w)) for s, e, w in orig.words
                           if float(s) >= at] or None
    left = Cue(0, start, at, left_text, speaker=orig.speaker,
               lang=orig.lang, words=left_words)
    right = Cue(0, at, end, right_text, speaker=orig.speaker,
                lang=orig.lang, words=right_words)
    result[idx:idx + 1] = [left, right]
    return renumber(result)


def merge_cues(cues, idx: int) -> list[Cue]:
    """Merge cue ``idx`` with the following cue (text joined, times span)."""
    cues = list(cues)
    _check_idx(cues, idx)
    if idx + 1 >= len(cues):
        raise IndexError(f"no next cue to merge with at index {idx}")
    left, right = cues[idx], cues[idx + 1]
    words = None
    if left.words is not None and right.words is not None:
        words = ([(float(s), float(e), str(w)) for s, e, w in left.words]
                 + [(float(s), float(e), str(w)) for s, e, w in right.words])
    merged = Cue(
        0, float(left.start), float(right.end),
        _join_texts(left.text, right.text, left.lang or right.lang),
        speaker=left.speaker if left.speaker is not None else right.speaker,
        lang=left.lang or right.lang,
        words=words,
    )
    result = clone_cues(cues)
    result[idx:idx + 2] = [merged]
    return renumber(result)


def shift_cues(cues, delta: float, only_idx=None) -> list[Cue]:
    """Shift cues by ``delta`` seconds keeping durations. Starts clamp at
    0 (the applied delta shrinks rather than inverting); word times shift
    by the actually-applied delta and clamp at 0 too."""
    cues = list(cues)
    result = clone_cues(cues)
    if only_idx is not None:
        _check_idx(result, only_idx)
        targets = [only_idx]
    else:
        targets = range(len(result))
    for i in targets:
        cue = result[i]
        dur = max(0.0, float(cue.end) - float(cue.start))
        new_start = max(0.0, float(cue.start) + float(delta))
        applied = new_start - float(cue.start)
        cue.start = new_start
        cue.end = new_start + dur
        if cue.words is not None:
            cue.words = [(max(0.0, float(s) + applied),
                          max(max(0.0, float(s) + applied), float(e) + applied),
                          str(w)) for s, e, w in cue.words]
    return renumber(result)


def insert_cue(cues, at_idx: int, start: float, end: float, text: str) -> list[Cue]:
    """Insert a new cue at ``at_idx`` (clamped to 0..len)."""
    cues = list(cues)
    at_idx = min(max(int(at_idx), 0), len(cues))
    start = max(0.0, float(start))
    end = max(start, float(end))
    result = clone_cues(cues)
    result.insert(at_idx, Cue(0, start, end, str(text)))
    return renumber(result)


def delete_cue(cues, idx: int) -> list[Cue]:
    cues = list(cues)
    _check_idx(cues, idx)
    result = clone_cues(cues)
    del result[idx]
    return renumber(result)


def find_replace_cues(cues, old: str, new: str, only_idx=None) -> tuple[list[Cue], int]:
    """Pure find/replace: return ``(new_cues, count)`` (see find_replace)."""
    result = clone_cues(list(cues))
    if not old:
        return renumber(result), 0
    if only_idx is not None:
        _check_idx(result, only_idx)
        targets = [only_idx]
    else:
        targets = range(len(result))
    count = 0
    for i in targets:
        cue = result[i]
        hits = cue.text.count(old)
        if not hits:
            continue
        count += hits
        cue.text = cue.text.replace(old, new)
        if cue.words is not None:
            new_words = []
            for s, e, w in cue.words:
                replaced = str(w).replace(old, new)
                if replaced.strip():
                    new_words.append((s, e, replaced))
            cue.words = new_words
    return renumber(result), count


def find_replace(cues, old: str, new: str, only_idx=None) -> int:
    """Replace ``old`` with ``new`` in cue texts; return occurrence count.

    Contract exception to the pure-ops rule: this mutates the passed cue
    objects in place (and renumbers their ids in place, 1..n). With
    ``only_idx`` only that cue is touched. Word lists are re-mapped per
    word (empty results dropped); if a word carried the match the
    replacement may introduce spaces inside it. Use
    ``find_replace_cues`` for the pure ``(new_cues, count)`` variant.
    """
    cues = list(cues)
    if not old:
        for i, cue in enumerate(cues):
            cue.id = i + 1
        return 0
    if only_idx is not None:
        _check_idx(cues, only_idx)
        targets = [only_idx]
    else:
        targets = range(len(cues))
    count = 0
    for i in targets:
        cue = cues[i]
        hits = cue.text.count(old)
        if not hits:
            continue
        count += hits
        cue.text = cue.text.replace(old, new)
        if cue.words is not None:
            new_words = []
            for s, e, w in cue.words:
                replaced = str(w).replace(old, new)
                if replaced.strip():
                    new_words.append((s, e, replaced))
            cue.words = new_words
    for i, cue in enumerate(cues):
        cue.id = i + 1
    return count


__all__ = [
    "Cue", "clone_cue", "clone_cues", "renumber", "cps", "weighted_chars",
    "parse_timestamp", "format_timestamp", "fmt_ts",
    "parse_srt", "parse_vtt", "parse_ass", "parse_json", "parse_txt",
    "parse_subtitles",
    "to_srt", "to_vtt", "to_txt", "to_ass", "to_json",
    "split_cue", "merge_cues", "shift_cues", "insert_cue", "delete_cue",
    "find_replace", "find_replace_cues",
]
