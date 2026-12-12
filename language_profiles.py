"""Per-language/script cue profiles for SRTMaker.

Pure stdlib. Loads ``languages.json`` (bundled next to this module, or in
the PyInstaller bundle) for: script profiles (joiner, terminators,
chars-per-line, chars-per-second limits), language metadata (native and
English names for the picker), and code aliases (`zh-TW` -> `zh`).

Lookup order: exact language code -> its script profile -> the Latin
default. Unknown codes fall back to the Latin profile (today's behaviour)
instead of raising; callers that offer validation warn beforehand.
"""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

_SPECIAL = ("auto", "mixed")

# In-code fallback profiles (mirrors languages.json defaults) so a missing
# or corrupt data file degrades to the pre-1.6 Latin behaviour, never crashes.
_FALLBACK_PROFILES = {
    "latin-spaced": {"joiner": " ", "terminators": [".", "!", "?", "…", "؟"],
                     "max_cps": 17, "max_chars_per_line": 42, "max_duration_s": 6.0,
                     "min_duration_s": 1.0, "pause_flush_s": 0.5, "count_mode": "graphemes"},
    "arabic-script": {"joiner": " ", "terminators": [".", "!", "?", "…", "؟", "۔"],
                      "max_cps": 17, "max_chars_per_line": 42, "max_duration_s": 6.0,
                      "min_duration_s": 1.0, "pause_flush_s": 0.5,
                      "count_mode": "graphemes-no-diacritics"},
    "devanagari-like": {"joiner": " ", "terminators": [".", "!", "?", "…", "।", "॥"],
                        "max_cps": 17, "max_chars_per_line": 42, "max_duration_s": 6.0,
                        "min_duration_s": 1.0, "pause_flush_s": 0.5,
                        "count_mode": "graphemes-no-diacritics"},
    "han": {"joiner": "", "terminators": ["。", "！", "？", ".", "!", "?", "…"],
            "max_cps": 9, "max_chars_per_line": 16, "max_duration_s": 6.0,
            "min_duration_s": 1.0, "pause_flush_s": 0.5, "count_mode": "east-asian-width"},
    "japanese": {"joiner": "", "terminators": ["。", "！", "？", "…"],
                 "max_cps": 7, "max_chars_per_line": 13, "max_duration_s": 6.0,
                 "min_duration_s": 1.0, "pause_flush_s": 0.5, "count_mode": "east-asian-width"},
    "hangul": {"joiner": " ", "terminators": [".", "!", "?", "…"],
               "max_cps": 12, "max_chars_per_line": 16, "max_duration_s": 6.0,
               "min_duration_s": 1.0, "pause_flush_s": 0.5, "count_mode": "east-asian-width"},
    "thai-like": {"joiner": "", "terminators": [".", "!", "?", "…"],
                  "max_cps": 17, "max_chars_per_line": 35, "max_duration_s": 6.0,
                  "min_duration_s": 1.0, "pause_flush_s": 0.8, "count_mode": "graphemes-no-marks"},
}

_FALLBACK_LANGUAGES = {
    "en": {"english": "English", "native": "English", "script": "latin-spaced"},
    "de": {"english": "German", "native": "Deutsch", "script": "latin-spaced"},
    "fa": {"english": "Persian", "native": "فارسی", "script": "arabic-script"},
    "zh": {"english": "Chinese", "native": "中文", "script": "han"},
    "ja": {"english": "Japanese", "native": "日本語", "script": "japanese"},
    "ar": {"english": "Arabic", "native": "العربية", "script": "arabic-script"},
}

_FALLBACK_ALIASES = {"zh-tw": "zh", "zh-cn": "zh", "zh-hk": "zh", "pt-br": "pt",
                     "en-us": "en", "en-gb": "en", "nb": "no", "iw": "he", "fil": "tl"}

# Trailing closers stripped before testing for a terminator ("word.\"" etc.)
_CLOSERS = "\"'”’)]}»」』】》"


def _candidate_paths() -> list[Path]:
    paths = [Path(__file__).resolve().parent / "languages.json"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        paths.append(Path(meipass) / "languages.json")
        paths.append(Path(meipass) / "_internal" / "languages.json")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        paths += [exe_dir / "languages.json", exe_dir / "_internal" / "languages.json"]
    return paths


def _load_data() -> dict:
    for path in _candidate_paths():
        try:
            with path.open(encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "languages" in data:
                return data
        except Exception:
            continue
    return {}


_DATA = _load_data()
PROFILES: dict = {**_FALLBACK_PROFILES, **(_DATA.get("script_profiles") or {})}
LANGUAGES: dict = {**_FALLBACK_LANGUAGES, **(_DATA.get("languages") or {})}
for _entry in LANGUAGES.values():
    _entry.setdefault("script", "latin-spaced")
ALIASES: dict = {**_FALLBACK_ALIASES, **(_DATA.get("aliases") or {})}
DEFAULT_PROFILE = _DATA.get("default") or "latin-spaced"


def known_codes() -> set[str]:
    """All Whisper language codes we know about (languages.json wins)."""
    return set(LANGUAGES)


def normalize_code(raw) -> str:
    """Map user input like `zh-TW`, `pt_BR`, `EN-us` to a bare Whisper code.

    Returns the normalised candidate even if unknown (callers decide how
    to warn); `auto`/`mixed` pass through. Never raises.
    """
    if raw is None:
        return ""
    code = str(raw).strip().lower().replace("_", "-")
    if code in _SPECIAL:
        return code
    if code in ALIASES:
        return ALIASES[code]
    if code in LANGUAGES:
        return code
    base = code.split("-", 1)[0]
    if base in ALIASES:
        return ALIASES[base]
    return base


def get_profile(code) -> dict:
    """Script profile dict for a language code (aliases normalised first)."""
    code = normalize_code(code) if code else ""
    entry = LANGUAGES.get(code)
    script = entry.get("script") if entry else None
    profile = dict(PROFILES.get(script or "", {}))
    if entry:  # per-language overrides such as en max_cps=20
        for key in ("max_cps", "max_chars_per_line"):
            if key in entry:
                profile[key] = entry[key]
    if not profile:
        profile = dict(PROFILES[DEFAULT_PROFILE])
    profile.setdefault("terminators", [".", "!", "?", "…"])
    return profile


def count_weighted(text: str, profile: dict) -> float:
    """Weighted character count for cue limits, per profile count_mode.

    Stdlib approximation of grapheme counting: combining marks (Mn/Me),
    ZWJ/ZWNJ and (depending on mode) spacing marks are not counted;
    East-Asian wide/fullwidth chars count 1, narrow/halfwidth 0.5 in CJK
    modes. This keeps Indic conjuncts and Thai tone marks from inflating
    counts the way raw ``len()`` does.
    """
    if not text:
        return 0.0
    mode = profile.get("count_mode", "graphemes")
    total = 0.0
    for ch in unicodedata.normalize("NFC", text):
        if ch in ("\u200c", "\u200d", "\ufeff"):
            continue
        cat = unicodedata.category(ch)
        if cat in ("Mn", "Me"):
            continue
        if mode in ("graphemes-no-marks", "graphemes-no-diacritics") and cat == "Mc":
            continue
        if mode == "east-asian-width":
            total += 1.0 if unicodedata.east_asian_width(ch) in ("W", "F") else 0.5
        else:
            total += 1.0
    return total


def ends_with_terminator(word: str, profile: dict) -> bool:
    text = str(word).strip().rstrip(_CLOSERS)
    if not text:
        return False
    return any(text.endswith(t) for t in profile.get("terminators", ()))


def join_fragments(fragments: list[str], profile: dict) -> str:
    """Join word fragments honouring the profile joiner ('' for zh/ja/th).

    With an empty joiner, a single space is still inserted between two
    fragments that are both plain Latin/digits (mixed CJK + English names).
    """
    joiner = profile.get("joiner", " ")
    if joiner != "":
        return joiner.join(fragments)
    out = ""
    for frag in fragments:
        if (out and frag and out[-1].isascii() and out[-1].isalnum()
                and frag[0].isascii() and frag[0].isalnum()):
            out += " "
        out += frag
    return out
