#!/usr/bin/env python3
"""SRTMaker 1.7.0 — desktop GUI for offline audio/video -> .srt transcription.

Front-end for audio_to_srt.py (faster-whisper, fully offline after the
first model download). The UI is available in English, German and Persian
(switchable in the top-right corner; the choice is persisted together with
the other settings in srtmaker_settings.json — next to this file in
portable/dev use, or under %LOCALAPPDATA%\\SRTMaker in the installed build).

Windows only. Launch with SRTMaker.bat (or the Desktop shortcut), the
installed SRTMaker.exe, or:
  .venv\\Scripts\\pythonw.exe srtmaker.py
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except Exception:  # drag-and-drop is optional; file picker always works
    TkinterDnD = None  # type: ignore
    HAS_DND = False

VERSION = "1.7.0"
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_SCRIPT = SCRIPT_DIR / "audio_to_srt.py"


def _default_settings_path() -> Path:
    # Frozen (installed) builds live in read-only Program Files, so settings
    # go to the per-user app-data folder; dev/portable builds keep the
    # historical beside-the-script location.
    if getattr(sys, "frozen", False):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        return Path(base) / "SRTMaker" / "srtmaker_settings.json"
    return SCRIPT_DIR / "srtmaker_settings.json"


SETTINGS_PATH = _default_settings_path()
LEGACY_SETTINGS_PATH = SCRIPT_DIR / "srtmaker_settings.json"


def resolve_settings_path() -> Path:
    """Settings file to load: the current path if present, else a legacy
    beside-the-executable file (migrated on next save)."""
    if SETTINGS_PATH.exists() or SETTINGS_PATH == LEGACY_SETTINGS_PATH \
            or not LEGACY_SETTINGS_PATH.exists():
        return SETTINGS_PATH
    return LEGACY_SETTINGS_PATH


def frozen_backend_exe() -> Path | None:
    """Path to the frozen backend executable, or None in dev mode."""
    if not getattr(sys, "frozen", False):
        return None
    exe = Path(sys.executable).resolve().parent / "SRTMakerBackend.exe"
    return exe if exe.exists() else None
SUPPORTED_EXTS = {".mp3", ".m4a", ".wav", ".ogg", ".flac", ".aac", ".opus", ".mp4", ".mkv"}

# name -> (model, language, compute)
PRESETS = {
    "German": ("large-v3-turbo", "de", "auto"),
    "Persian": ("Abol0pati/whisper-large-v3-turbo-persian-ct2", "fa", "int8_float16"),
    "English": ("large-v3-turbo", "en", "auto"),
    "Mixed languages": ("large-v3-turbo", "mixed", "auto"),
    "Auto-detect": ("large-v3-turbo", "auto", "auto"),
    "Best quality": ("large-v3", "auto", "auto"),
}
PRESET_LABEL_KEY = {
    "German": "preset_german",
    "Persian": "preset_persian",
    "English": "preset_english",
    "Mixed languages": "preset_mixed",
    "Auto-detect": "preset_auto",
    "Best quality": "preset_best",
}
COMPUTE_CHOICES = ["auto", "float16", "float32", "int8", "int8_float16", "int8_float32"]
DEVICE_CHOICES = ["auto", "cpu", "cuda"]
OUTPUT_FORMATS = {"srt": ".srt", "vtt": ".vtt", "txt": ".txt", "ass": ".ass", "json": ".json"}
AUDIO_MODES = ("none", "quiet", "noisy", "movie")
PRESET_INFO_KEY = {
    "German": "preset_info_german",
    "Persian": "preset_info_persian",
    "English": "preset_info_english",
    "Mixed languages": "preset_info_mixed",
    "Auto-detect": "preset_info_auto",
    "Best quality": "preset_info_best",
}


def parse_beam_size(value) -> int:
    try:
        return min(10, max(1, int(value)))
    except (TypeError, ValueError):
        return 5


def parse_jobs(value) -> int:
    try:
        return min(16, max(1, int(value)))
    except (TypeError, ValueError):
        return 1

UI_LANGUAGES = {"en": "English", "de": "Deutsch", "fa": "فارسی"}  # code -> native display name

# --- spoken-language picker data (from language_profiles / languages.json) --
try:
    from language_profiles import LANGUAGES as _SPOKEN_LANGUAGES
    from language_profiles import known_codes as _known_spoken_codes
    from language_profiles import normalize_code as _normalize_spoken_code
except Exception:  # degraded fallback if the data module is unavailable
    _SPOKEN_LANGUAGES = {
        "en": {"english": "English", "native": "English"},
        "de": {"english": "German", "native": "Deutsch"},
        "fa": {"english": "Persian", "native": "فارسی"},
    }

    def _normalize_spoken_code(raw):  # noqa: E731
        return str(raw or "").strip().lower().replace("_", "-").split("-", 1)[0]

    def _known_spoken_codes():  # noqa: E731
        return set(_SPOKEN_LANGUAGES)


SPECIAL_LANGUAGE_LABELS = {"auto": "Auto-detect", "mixed": "Mixed languages"}


def known_language_codes() -> set[str]:
    return set(_known_spoken_codes()) | set(SPECIAL_LANGUAGE_LABELS)


def format_language_option(code: str) -> str:
    """Display string for a spoken-language code, e.g. '中文 · Chinese (zh)'."""
    code = _normalize_spoken_code(code) if code else ""
    if code in SPECIAL_LANGUAGE_LABELS:
        return f"{SPECIAL_LANGUAGE_LABELS[code]} ({code})"
    entry = _SPOKEN_LANGUAGES.get(code) or {}
    native, english = entry.get("native", ""), entry.get("english", "")
    if native and english and native != english:
        return f"{native} · {english} ({code})"
    return f"{native or english or code} ({code})"


def language_options() -> list[str]:
    """All picker entries: the two special modes first, then every Whisper
    language sorted by English name."""
    options = [format_language_option(c) for c in SPECIAL_LANGUAGE_LABELS]
    codes = sorted(_SPOKEN_LANGUAGES,
                   key=lambda c: (_SPOKEN_LANGUAGES[c].get("english", c).casefold(), c))
    return options + [format_language_option(c) for c in codes]


def parse_language_selection(text) -> str:
    """Extract/normalise the bare code from picker text or typed input."""
    candidate = str(text or "").strip()
    m = re.search(r"\(([^()]*)\)\s*$", candidate)
    if m:
        candidate = m.group(1).strip()
    return _normalize_spoken_code(candidate)

STRINGS = {
    "en": {
        "files_frame": "Audio / video files",
        "add_files": "Add files...",
        "add_folder": "Add folder...",
        "remove_selected": "Remove selected",
        "clear": "Clear",
        "preset_frame": "Language preset",
        "preset_german": "German",
        "preset_persian": "Persian",
        "preset_english": "English",
        "preset_mixed": "Mixed languages",
        "preset_auto": "Auto-detect",
        "preset_best": "Best quality",
        "settings_frame": "Settings",
        "model": "Model:",
        "language_code": "Language code:",
        "compute": "Compute:",
        "output_folder": "Output folder:",
        "browse": "Browse...",
        "overwrite": "Overwrite existing output",
        "offline": "Offline only (cached models, no downloads)",
        "settings_hint": "(settings below the preset can be edited manually)",
        "ui_language": "UI language:",
        "start": "Start transcription",
        "stop": "Stop",
        "clear_log": "Clear log",
        "log_frame": "Log",
        "ready": "Ready — add audio/video files, then press Start.",
        "queued": "{n} file(s) queued.",
        "running": "Running...",
        "transcribing_file": "Transcribing file {i} of {n}...",
        "stopping": "Stopping...",
        "stopped": "Stopped.",
        "done_status": "Done.",
        "failed_status": "Stopped / failed (exit code {rc}).",
        "log_ready": "SRTMaker ready (offline transcription via audio_to_srt.py).",
        "drag_tip": "Tip: drag & drop audio files anywhere onto this window.",
        "stop_requested": "Stop requested — terminating transcription...",
        "finished_log": "Finished successfully.",
        "process_ended": "Process ended with exit code {rc} (see log above).",
        "cleaned_tmp": "Removed {n} orphaned partial subtitle file(s) (.srt.tmp).",
        "warn_no_files": "Add at least one audio/video file first.",
        "warn_unknown_language": "Unknown language code '{code}'. Auto-detect will be used instead.",
        "backend_missing": "Backend not found:\n{path}",
        "start_error": "Could not start transcription:\n{err}",
        "done_text": "Done! Output file(s):\n\n{paths}",
        "quit_text": "Transcription is running. Stop it and quit?",
        "startup_error": "Startup error:\n{err}",
        "word_timing_accurate": "Word timing (accurate)",
        "segment_timing_fast": "Segment timing (fast)",
        "device": "Device:",
        "format": "Format:",
        "beam_size": "Beam size:",
        "jobs": "Parallel jobs:",
        "audio_mode": "Audio:",
        "audio_none": "Normal",
        "audio_quiet": "Quiet voice (boost)",
        "audio_noisy": "Noisy place (denoise)",
        "audio_movie": "Movie (loud scenes)",
        "timing": "Timing:",
        "preview": "Preview",
        "edit_subtitles": "Edit subtitles",
        "translate_to": "Translate subtitles to:",
        "diarize_check": "Label speakers (diarization)",
        "download_translate_pack": "Download translation pack",
        "download_speaker_pack": "Download speaker models",
        "packs_downloading": "Downloading packs… (first time only, needs internet)",
        "packs_done": "Downloads finished.",
        "packs_failed": "Pack download failed:\n{err}",
        "packs_need_language": "Pick a concrete spoken language first (not Auto/Mixed) so the right translation pack can be downloaded.",
        "edit_load_error": "Could not open subtitle file:\n{err}",
        "preview_title": "Output preview",
        "search": "Search:",
        "copy_all": "Copy all",
        "no_output_preview": "No output file found yet. Transcribe a file first.",
        "file_menu": "File",
        "help_menu": "Help",
        "about_menu": "About SRTMaker",
        "recent_files_menu": "Recent files",
        "clear_recent": "Clear recent files",
        "no_recent_files": "No recent files",
        "browse_model_dir": "Browse model folder (fills Model:)...",
        "preset_info_german": "large-v3-turbo · de · ~1.6 GB · fast, best speed/quality balance",
        "preset_info_persian": "Persian CT2 (large-v3-turbo) · fa · ~1.6 GB int8 · best Persian accuracy",
        "preset_info_english": "large-v3-turbo · en · ~1.6 GB · fast, best speed/quality balance",
        "preset_info_mixed": "large-v3-turbo · language detected per chunk · for recordings that switch languages",
        "preset_info_auto": "large-v3-turbo · language detected once at the start",
        "preset_info_best": "large-v3 · auto · ~3 GB · slowest, best accuracy on hard/noisy audio (downloads once)",
        "about_text": "SRTMaker {version}\n\nOffline audio/video to subtitle transcription\npowered by faster-whisper (CTranslate2).\n\nRuns fully offline after the first model download.\nUI languages: English, Deutsch, فارسی.",
    },
    "de": {
        "files_frame": "Audio-/Videodateien",
        "add_files": "Dateien hinzufügen...",
        "add_folder": "Ordner hinzufügen...",
        "remove_selected": "Auswahl entfernen",
        "clear": "Leeren",
        "preset_frame": "Sprachvoreinstellung",
        "preset_german": "Deutsch",
        "preset_persian": "Persisch",
        "preset_english": "Englisch",
        "preset_mixed": "Gemischt (mehrere Sprachen)",
        "preset_auto": "Auto-Erkennung",
        "preset_best": "Beste Qualität",
        "settings_frame": "Einstellungen",
        "model": "Modell:",
        "language_code": "Sprachcode:",
        "compute": "Compute:",
        "output_folder": "Ausgabeordner:",
        "browse": "Durchsuchen...",
        "overwrite": "Vorhandene Ausgabe überschreiben",
        "offline": "Nur offline (gecachte Modelle, keine Downloads)",
        "settings_hint": "(die Einstellungen unter der Voreinstellung können manuell angepasst werden)",
        "ui_language": "Oberflächensprache:",
        "start": "Transkription starten",
        "stop": "Stopp",
        "clear_log": "Protokoll leeren",
        "log_frame": "Protokoll",
        "ready": "Bereit — Dateien hinzufügen und auf Start klicken.",
        "queued": "{n} Datei(en) in der Warteschlange.",
        "running": "Läuft...",
        "transcribing_file": "Datei {i} von {n} wird transkribiert...",
        "stopping": "Wird gestoppt...",
        "stopped": "Gestoppt.",
        "done_status": "Fertig.",
        "failed_status": "Beendet / fehlgeschlagen (Exit-Code {rc}).",
        "log_ready": "SRTMaker bereit (Offline-Transkription über audio_to_srt.py).",
        "drag_tip": "Tipp: Audiodateien einfach irgendwo auf dieses Fenster ziehen.",
        "stop_requested": "Stopp angefordert — Transkription wird beendet...",
        "finished_log": "Erfolgreich abgeschlossen.",
        "process_ended": "Prozess endete mit Exit-Code {rc} (siehe Protokoll oben).",
        "cleaned_tmp": "{n} verwaiste Teil-Untertiteldatei(en) (.srt.tmp) entfernt.",
        "warn_no_files": "Füge zuerst mindestens eine Audio-/Videodatei hinzu.",
        "warn_unknown_language": "Unbekannter Sprachcode '{code}'. Stattdessen wird Auto-Erkennung verwendet.",
        "backend_missing": "Backend nicht gefunden:\n{path}",
        "start_error": "Transkription konnte nicht gestartet werden:\n{err}",
        "done_text": "Fertig! Ausgabedatei(en):\n\n{paths}",
        "quit_text": "Die Transkription läuft noch. Stoppen und beenden?",
        "startup_error": "Startfehler:\n{err}",
        "word_timing_accurate": "Wortzeit (genau)",
        "segment_timing_fast": "Segmentzeit (schnell)",
        "device": "Gerät:",
        "format": "Format:",
        "beam_size": "Beamgröße:",
        "jobs": "Jobs parallel:",
        "audio_mode": "Audio:",
        "audio_none": "Normal",
        "audio_quiet": "Leise Stimme (verstärken)",
        "audio_noisy": "Laute Umgebung (entrauschen)",
        "audio_movie": "Film (laute Szenen)",
        "timing": "Zeitsteuerung:",
        "preview": "Vorschau",
        "edit_subtitles": "Untertitel bearbeiten",
        "translate_to": "Untertitel übersetzen nach:",
        "diarize_check": "Sprecher beschriften (Diarisierung)",
        "download_translate_pack": "Übersetzungspaket herunterladen",
        "download_speaker_pack": "Sprechermodelle herunterladen",
        "packs_downloading": "Pakete werden heruntergeladen… (nur beim ersten Mal, Internet nötig)",
        "packs_done": "Downloads abgeschlossen.",
        "packs_failed": "Paket-Download fehlgeschlagen:\n{err}",
        "packs_need_language": "Bitte zuerst eine konkrete Sprache wählen (nicht Auto/Gemischt), damit das passende Übersetzungspaket heruntergeladen werden kann.",
        "edit_load_error": "Untertiteldatei konnte nicht geöffnet werden:\n{err}",
        "preview_title": "Ausgabevorschau",
        "search": "Suche:",
        "copy_all": "Alles kopieren",
        "no_output_preview": "Noch keine Ausgabedatei gefunden. Transkribiere zuerst eine Datei.",
        "file_menu": "Datei",
        "help_menu": "Hilfe",
        "about_menu": "Über SRTMaker",
        "recent_files_menu": "Zuletzt verwendet",
        "clear_recent": "Liste leeren",
        "no_recent_files": "Keine zuletzt verwendeten Dateien",
        "browse_model_dir": "Modellordner wählen (füllt Modell:)...",
        "preset_info_german": "large-v3-turbo · de · ~1,6 GB · schnell, beste Balance",
        "preset_info_persian": "Persisches CT2 (large-v3-turbo) · fa · ~1,6 GB int8 · beste Genauigkeit",
        "preset_info_english": "large-v3-turbo · en · ~1,6 GB · schnell, beste Balance",
        "preset_info_mixed": "large-v3-turbo · Sprache pro Abschnitt erkannt · für Sprachwechsel",
        "preset_info_auto": "large-v3-turbo · Sprache wird einmal am Anfang erkannt",
        "preset_info_best": "large-v3 · auto · ~3 GB · langsamste, beste Genauigkeit bei schwierigem Audio (einmaliger Download)",
        "about_text": "SRTMaker {version}\n\nOffline-Transkription von Audio/Video zu Untertiteln\nmit faster-whisper (CTranslate2).\n\nLäuft nach dem ersten Modell-Download vollständig offline.\nOberflächensprachen: English, Deutsch, فارسی.",
    },
    "fa": {
        "files_frame": "فایل‌های صوتی / تصویری",
        "add_files": "افزودن فایل...",
        "add_folder": "افزودن پوشه...",
        "remove_selected": "حذف انتخاب‌شده",
        "clear": "پاک‌کردن",
        "preset_frame": "پیش‌تنظیم زبان",
        "preset_german": "آلمانی",
        "preset_persian": "فارسی",
        "preset_english": "انگلیسی",
        "preset_mixed": "مخلوط (چندزبانه)",
        "preset_auto": "تشخیص خودکار",
        "preset_best": "بهترین کیفیت",
        "settings_frame": "تنظیمات",
        "model": "مدل:",
        "language_code": "کد زبان:",
        "compute": "نوع محاسبه:",
        "output_folder": "پوشه خروجی:",
        "browse": "مرور...",
        "overwrite": "بازنویسی خروجی موجود",
        "offline": "فقط آفلاین (مدل‌های کش‌شده، بدون دانلود)",
        "settings_hint": "(تنظیمات زیر پیش‌تنظیم را می‌توانید دستی تغییر دهید)",
        "ui_language": "زبان رابط کاربری:",
        "start": "شروع رونویسی",
        "stop": "توقف",
        "clear_log": "پاک‌کردن گزارش",
        "log_frame": "گزارش",
        "ready": "آماده — فایل صوتی/تصویری اضافه کنید و روی شروع بزنید.",
        "queued": "{n} فایل در صف قرار دارد.",
        "running": "در حال اجرا...",
        "transcribing_file": "در حال رونویسی فایل {i} از {n}...",
        "stopping": "در حال توقف...",
        "stopped": "متوقف شد.",
        "done_status": "تمام شد.",
        "failed_status": "متوقف شد / خطا (کد خروج {rc}).",
        "log_ready": "SRTMaker آماده است (رونویسی آفلاین با audio_to_srt.py).",
        "drag_tip": "نکته: فایل‌های صوتی را می‌توانید روی پنجره رها کنید (کشیدن و رها کردن).",
        "stop_requested": "درخواست توقف — رونویسی در حال پایان است...",
        "finished_log": "با موفقیت تمام شد.",
        "process_ended": "فرایند با کد خروج {rc} پایان یافت (گزارش بالا را ببینید).",
        "cleaned_tmp": "{n} فایل زیرنویس ناقص رها‌شده (.srt.tmp) حذف شد.",
        "warn_no_files": "حداقل یک فایل صوتی/تصویری اضافه کنید.",
        "warn_unknown_language": "کد زبان «{code}» ناشناخته است. به‌جای آن تشخیص خودکار به کار می‌رود.",
        "backend_missing": "بک‌اند پیدا نشد:\n{path}",
        "start_error": "شروع رونویسی ممکن نشد:\n{err}",
        "done_text": "تمام شد! فایل(های) خروجی:\n\n{paths}",
        "quit_text": "رونویسی در حال انجام است. متوقف شود و خارج شوید؟",
        "startup_error": "خطای شروع:\n{err}",
        "word_timing_accurate": "زمان‌بندی کلمه (دقیق)",
        "segment_timing_fast": "زمان‌بندی بخش (سریع)",
        "device": "دستگاه:",
        "format": "قالب:",
        "beam_size": "عرض جستجو (Beam):",
        "jobs": "اجرای موازی:",
        "audio_mode": "صدا:",
        "audio_none": "معمولی",
        "audio_quiet": "صدای آرام (تقویت)",
        "audio_noisy": "محیط شلوغ (حذف نویز)",
        "audio_movie": "فیلم (صحنه‌های شلوغ)",
        "timing": "زمان‌بندی:",
        "preview": "پیش‌نمایش",
        "edit_subtitles": "ویرایش زیرنویس",
        "translate_to": "ترجمه زیرنویس به:",
        "diarize_check": "برچسب گوینده (تشخیص گوینده)",
        "download_translate_pack": "دانلود بسته ترجمه",
        "download_speaker_pack": "دانلود مدل‌های گوینده",
        "packs_downloading": "در حال دانلود بسته‌ها… (فقط بار اول، نیازمند اینترنت)",
        "packs_done": "دانلودها تمام شد.",
        "packs_failed": "دانلود بسته ناموفق بود:\n{err}",
        "packs_need_language": "ابتدا یک زبان مشخص انتخاب کنید (نه خودکار/مخلوط) تا بسته ترجمه درست دانلود شود.",
        "edit_load_error": "بازکردن فایل زیرنویس ممکن نشد:\n{err}",
        "preview_title": "پیش‌نمایش خروجی",
        "search": "جستجو:",
        "copy_all": "کپی همه",
        "no_output_preview": "هنوز فایل خروجی‌ای پیدا نشد. ابتدا یک فایل رونویسی کنید.",
        "file_menu": "فایل",
        "help_menu": "راهنما",
        "about_menu": "درباره SRTMaker",
        "recent_files_menu": "فایل‌های اخیر",
        "clear_recent": "پاک‌کردن فهرست اخیر",
        "no_recent_files": "فایل اخیری وجود ندارد",
        "browse_model_dir": "انتخاب پوشه مدل (پرکردن مدل:)...",
        "preset_info_german": "large-v3-turbo · de · حدود ۱٫۶ گیگابایت · سریع، بهترین تعادل",
        "preset_info_persian": "مدل فارسی CT2 (large-v3-turbo) · fa · حدود ۱٫۶ گیگابایت int8 · بهترین دقت فارسی",
        "preset_info_english": "large-v3-turbo · en · حدود ۱٫۶ گیگابایت · سریع، بهترین تعادل",
        "preset_info_mixed": "large-v3-turbo · تشخیص زبان برای هر بخش · مناسب تغییر زبان",
        "preset_info_auto": "large-v3-turbo · تشخیص زبان فقط در ابتدای فایل",
        "preset_info_best": "large-v3 · خودکار · حدود ۳ گیگابایت · کندترین، بهترین دقت در صدای دشوار (دانلود یک‌باره)",
        "about_text": "SRTMaker {version}\n\nرونویسی آفلاین صدا/تصویر به زیرنویس\nبا faster-whisper (CTranslate2).\n\nپس از دانلود نخست مدل، کاملاً آفلاین کار می‌کند.\nزبان‌های رابط: English، Deutsch، فارسی.",
    },
}

TS_RE = re.compile(r"\[(\d+):(\d\d):(\d\d),(\d\d\d) -->")
DUR_RE = re.compile(r"duration: ([\d.]+)s")


def resolve_python() -> str:
    venv_py = SCRIPT_DIR / ".venv" / "Scripts" / "python.exe"
    return str(venv_py) if venv_py.exists() else sys.executable


def build_command(files, model, language, compute, output_dir=None, overwrite=False, offline=False,
                  device="auto", timing="words", beam_size=5, output_format="srt", jobs=1,
                  audio_mode="none", translate_to="", diarize=False, data_dir=None) -> list[str]:
    backend_exe = frozen_backend_exe()
    if backend_exe is not None:  # installed build: backend is its own exe
        cmd = [str(backend_exe)]
    else:
        cmd = [resolve_python(), "-u", str(BACKEND_SCRIPT)]
    cmd += [str(f) for f in files]
    cmd += ["--model", model, "--language", language, "--compute", compute,
            "--device", device, "--timing", timing, "--beam-size", str(beam_size)]
    if parse_jobs(jobs) > 1:
        cmd += ["--jobs", str(parse_jobs(jobs))]
    if audio_mode in AUDIO_MODES and audio_mode != "none":
        cmd += ["--audio-mode", audio_mode]
    if output_format != "srt":
        cmd += ["--output-format", output_format]
    if translate_to:
        cmd += ["--translate-to", translate_to]
    if diarize:
        cmd += ["--diarize"]
    if data_dir:
        cmd += ["--data-dir", str(data_dir)]
    if output_dir:
        cmd += ["--output-dir", str(output_dir)]
    if overwrite:
        cmd += ["--overwrite"]
    if offline:
        cmd += ["--offline"]
    return cmd


def line_timestamp_seconds(line: str):
    m = TS_RE.search(line)
    if not m:
        return None
    h, mi, s, ms = (int(x) for x in m.groups())
    return h * 3600 + mi * 60 + s + ms / 1000.0


def line_duration_seconds(line: str):
    m = DUR_RE.search(line)
    return float(m.group(1)) if m else None


def load_subtitle_cues(path):
    """Parse a subtitle file (by extension) into a list of cues.Cue."""
    from cues import parse_ass, parse_json, parse_srt, parse_txt, parse_vtt

    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    ext = path.suffix.lower()
    if ext == ".vtt":
        return parse_vtt(text)
    if ext == ".ass":
        return parse_ass(text)
    if ext == ".json":
        return parse_json(text)
    if ext == ".txt":
        return parse_txt(text)
    return parse_srt(text)


# --------------------------------------------------------------- settings
def default_settings() -> dict:
    # New installs default to Auto-detect (worldwide); existing saved
    # choices (e.g. German) are preserved by load_settings below.
    return {
        "ui_language": "en",
        "preset": "Auto-detect",
        "model": PRESETS["Auto-detect"][0],
        "language": PRESETS["Auto-detect"][1],
        "compute": PRESETS["Auto-detect"][2],
        "device": "auto",
        "timing": "words",
        "beam_size": 5,
        "jobs": 1,
        "audio_mode": "none",
        "output_format": "srt",
        "output_dir": "",
        "overwrite": True,
        "offline": False,
        "translate_to": "",
        "diarize": False,
        "recent_files": [],
    }


def load_settings(path: Path = SETTINGS_PATH) -> dict:
    state = default_settings()
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return state
    if isinstance(data, dict):
        for key in state:
            if key in data:
                state[key] = data[key]
    # Normalise recent_files to a de-duplicated list of strings (cap 10)
    recent = []
    if isinstance(state.get("recent_files"), list):
        for p in state["recent_files"]:
            if isinstance(p, str) and p and p not in recent:
                recent.append(p)
    state["recent_files"] = recent[:10]
    if state["ui_language"] not in UI_LANGUAGES:
        state["ui_language"] = "en"
    if state["preset"] not in PRESETS:
        state["preset"] = "Auto-detect"
    if state["compute"] not in COMPUTE_CHOICES:
        state["compute"] = "auto"
    if state["device"] not in DEVICE_CHOICES:
        state["device"] = "auto"
    if state["timing"] not in ("words", "segments"):
        state["timing"] = "words"
    if state.get("output_format") not in OUTPUT_FORMATS:
        state["output_format"] = "srt"
    _tt = parse_language_selection(state.get("translate_to") or "")
    state["translate_to"] = _tt if _tt in known_language_codes() and _tt not in SPECIAL_LANGUAGE_LABELS else ""
    state["diarize"] = bool(state.get("diarize", False))
    state["beam_size"] = parse_beam_size(state.get("beam_size", 5))
    state["jobs"] = parse_jobs(state.get("jobs", 1))
    if state.get("audio_mode") not in AUDIO_MODES:
        state["audio_mode"] = "none"
    # Legacy migration: an old separate "custom_model" field becomes the model.
    # The old version always wrote both keys and gave custom_model precedence
    # over model, so a non-empty custom_model wins whenever present.
    if isinstance(data, dict):
        legacy = data.get("custom_model")
        if isinstance(legacy, str) and legacy.strip():
            state["model"] = legacy.strip()
    return state


def save_settings(state: dict, path: Path = SETTINGS_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class SRTMakerApp:
    def __init__(self, root):
        self.root = root
        self.files: list[Path] = []
        self.proc = None
        self.out_queue: queue.Queue = queue.Queue()
        self._file_idx = -1
        self._duration = None
        self._stopping = False
        self._log_lines = 0
        self._run_outputs: list[Path] | None = None  # output paths snapshot at Start
        self._run_file_count = 0
        self._run_jobs = 1
        self._run_completed = 0
        self._subtitle_editor = None

        settings = load_settings(resolve_settings_path())
        self.ui_lang = settings["ui_language"]
        self.var_ui_lang_name = tk.StringVar(value=UI_LANGUAGES[self.ui_lang])
        self.var_preset = tk.StringVar(value=settings["preset"])
        self.var_model = tk.StringVar(value=settings["model"])
        self.var_language = tk.StringVar(value=settings["language"])
        self.var_language_display = tk.StringVar(
            value=format_language_option(settings["language"]))
        self._syncing_language_display = False
        self.var_translate_to = tk.StringVar(value=settings.get("translate_to", ""))
        self.var_translate_display = tk.StringVar(
            value=format_language_option(settings.get("translate_to", ""))
            if settings.get("translate_to") else "")
        self.var_diarize = tk.BooleanVar(value=bool(settings.get("diarize", False)))
        self._pack_queue: queue.Queue = queue.Queue()
        self._pack_thread = None
        self.var_compute = tk.StringVar(value=settings["compute"])
        self.var_device = tk.StringVar(value=settings["device"])
        self.timing_mode = tk.StringVar(value=settings.get("timing", "words"))  # "words" or "segments"
        self.var_beam_size = tk.StringVar(value=str(settings.get("beam_size", 5)))
        self.var_jobs = tk.StringVar(value=str(settings.get("jobs", 1)))
        self.audio_mode = tk.StringVar(value=settings.get("audio_mode", "none"))
        self.var_overwrite = tk.BooleanVar(value=bool(settings["overwrite"]))
        self.var_offline = tk.BooleanVar(value=bool(settings["offline"]))
        self.var_output_dir = tk.StringVar(value=settings["output_dir"])
        self.var_output_format = tk.StringVar(value=settings.get("output_format", "srt"))
        self.recent_files: list[str] = list(settings.get("recent_files", []))[:10]
        self.var_status = tk.StringVar(value="")

        root.title(f"SRTMaker {VERSION}")
        root.geometry("880x820")
        root.minsize(760, 680)

        self._build_ui()
        for var in (self.var_preset, self.var_model, self.var_language, self.var_compute,
                    self.var_device, self.timing_mode, self.var_beam_size, self.var_jobs, self.audio_mode, self.var_output_format,
                    self.var_output_dir, self.var_overwrite, self.var_offline,
                    self.var_translate_to, self.var_diarize):
            var.trace_add("write", lambda *_a: self._save_settings())
        self.apply_language(self.ui_lang, log_ready=True)
        self.root.after(120, self._poll_queue)

    def t(self, key: str, **fmt) -> str:
        text = STRINGS[self.ui_lang][key]
        return text.format(**fmt) if fmt else text

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}

        header = ttk.Frame(self.root)
        header.pack(fill="x", padx=8, pady=(6, 0))
        self.cmb_ui_lang = ttk.Combobox(
            header, textvariable=self.var_ui_lang_name, state="readonly", width=14,
            values=list(UI_LANGUAGES.values()),
        )
        self.cmb_ui_lang.pack(side="right")
        self.lbl_ui_lang = ttk.Label(header, text="")
        self.lbl_ui_lang.pack(side="right", padx=(0, 6))
        self.cmb_ui_lang.bind("<<ComboboxSelected>>", self._on_ui_language_selected)

        self.frame_files = ttk.LabelFrame(self.root, text="")
        self.frame_files.pack(fill="x", **pad)
        btn_row = ttk.Frame(self.frame_files)
        btn_row.pack(side="bottom", fill="x", padx=4, pady=(0, 4))
        self.listbox = tk.Listbox(self.frame_files, height=4, exportselection=False)
        scroll = ttk.Scrollbar(self.frame_files, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        self.listbox.pack(side="left", fill="both", expand=True, padx=(4, 0), pady=4)
        scroll.pack(side="right", fill="y", pady=4)
        self.btn_add_files = ttk.Button(btn_row, text="", command=self.add_files_dialog)
        self.btn_add_files.pack(side="left")
        self.btn_add_folder = ttk.Button(btn_row, text="", command=self.add_folder_dialog)
        self.btn_add_folder.pack(side="left", padx=4)
        self.btn_remove = ttk.Button(btn_row, text="", command=self.remove_selected)
        self.btn_remove.pack(side="left")
        self.btn_clear = ttk.Button(btn_row, text="", command=self.clear_files)
        self.btn_clear.pack(side="left", padx=4)

        self.frame_preset = ttk.LabelFrame(self.root, text="")
        self.frame_preset.pack(fill="x", **pad)
        self.preset_radios = {}
        for i, name in enumerate(PRESETS):
            radio = ttk.Radiobutton(
                self.frame_preset, text=name, value=name, variable=self.var_preset,
                command=self.on_preset_change,
            )
            radio.grid(row=i // 3, column=i % 3, padx=8, pady=4, sticky="w")
            self.preset_radios[name] = radio
        self.lbl_preset_info = ttk.Label(self.frame_preset, text="", foreground="gray")
        info_row = (len(PRESETS) + 2) // 3
        self.lbl_preset_info.grid(row=info_row, column=0, columnspan=3, padx=8, pady=(0, 4), sticky="w")

        self.frame_settings = ttk.LabelFrame(self.root, text="")
        self.frame_settings.pack(fill="x", **pad)
        # Single 4-column grid (+ button column 4). No widget shares a cell.
        self.frame_settings.columnconfigure(1, weight=1)
        self.frame_settings.columnconfigure(3, weight=1)
        # Row 0: Model [+ model-folder browse, which fills the Model entry]
        self.lbl_model = ttk.Label(self.frame_settings, text="")
        self.lbl_model.grid(row=0, column=0, padx=6, pady=3, sticky="e")
        ttk.Entry(self.frame_settings, textvariable=self.var_model).grid(
            row=0, column=1, columnspan=3, pady=3, sticky="ew")
        self.btn_browse_model = ttk.Button(self.frame_settings, text="", command=self.browse_model_dir)
        self.btn_browse_model.grid(row=0, column=4, pady=3, sticky="w")
        # Row 1: Language code | Compute
        self.lbl_language = ttk.Label(self.frame_settings, text="")
        self.lbl_language.grid(row=1, column=0, padx=6, pady=3, sticky="e")
        self.cmb_language = ttk.Combobox(
            self.frame_settings, textvariable=self.var_language_display,
            values=language_options(), width=28)
        self.cmb_language.grid(row=1, column=1, pady=3, sticky="ew")
        self.cmb_language.bind("<<ComboboxSelected>>",
                               lambda e: self._sync_language_from_display())
        self.cmb_language.bind("<FocusOut>", lambda e: self._sync_language_from_display())
        self.cmb_language.bind("<Return>", lambda e: self._sync_language_from_display())
        self.cmb_language.bind("<KeyRelease>", self._filter_language_options)
        self.lbl_compute = ttk.Label(self.frame_settings, text="")
        self.lbl_compute.grid(row=1, column=2, padx=6, pady=3, sticky="e")
        ttk.Combobox(self.frame_settings, textvariable=self.var_compute,
                     values=COMPUTE_CHOICES, state="readonly", width=14).grid(
                         row=1, column=3, pady=3, sticky="ew")
        # Row 2: Device | Format
        self.lbl_device = ttk.Label(self.frame_settings, text="")
        self.lbl_device.grid(row=2, column=0, padx=6, pady=3, sticky="e")
        ttk.Combobox(self.frame_settings, textvariable=self.var_device,
                     values=DEVICE_CHOICES, state="readonly", width=14).grid(
                         row=2, column=1, pady=3, sticky="ew")
        self.lbl_format = ttk.Label(self.frame_settings, text="")
        self.lbl_format.grid(row=2, column=2, padx=6, pady=3, sticky="e")
        ttk.Combobox(self.frame_settings, textvariable=self.var_output_format,
                     values=list(OUTPUT_FORMATS), state="readonly", width=14).grid(
                         row=2, column=3, pady=3, sticky="ew")
        # Row 3: Timing radios + Beam size (one row, spanning cols 1-3 so the
        # long radio labels cannot push column 1 wider than the window)
        self.lbl_timing = ttk.Label(self.frame_settings, text="")
        self.lbl_timing.grid(row=3, column=0, padx=6, pady=3, sticky="e")
        timing_row = ttk.Frame(self.frame_settings)
        timing_row.grid(row=3, column=1, columnspan=3, pady=3, sticky="w")
        self.rad_timing_words = ttk.Radiobutton(
            timing_row, text="", value="words", variable=self.timing_mode)
        self.rad_timing_words.pack(side="left")
        self.rad_timing_segments = ttk.Radiobutton(
            timing_row, text="", value="segments", variable=self.timing_mode)
        self.rad_timing_segments.pack(side="left", padx=(10, 0))
        self.lbl_beam = ttk.Label(timing_row, text="")
        self.lbl_beam.pack(side="left", padx=(18, 4))
        ttk.Spinbox(timing_row, from_=1, to=10, width=6,
                    textvariable=self.var_beam_size).pack(side="left")
        self.lbl_jobs = ttk.Label(timing_row, text="")
        self.lbl_jobs.pack(side="left", padx=(18, 4))
        ttk.Spinbox(timing_row, from_=1, to=16, width=6,
                    textvariable=self.var_jobs).pack(side="left")
        # Row 4: Audio enhancement mode (quiet / noisy recordings)
        self.lbl_audio = ttk.Label(self.frame_settings, text="")
        self.lbl_audio.grid(row=4, column=0, padx=6, pady=3, sticky="e")
        audio_row = ttk.Frame(self.frame_settings)
        audio_row.grid(row=4, column=1, columnspan=3, pady=3, sticky="w")
        self.rad_audio_none = ttk.Radiobutton(audio_row, text="", value="none", variable=self.audio_mode)
        self.rad_audio_none.pack(side="left")
        self.rad_audio_quiet = ttk.Radiobutton(audio_row, text="", value="quiet", variable=self.audio_mode)
        self.rad_audio_quiet.pack(side="left", padx=(10, 0))
        self.rad_audio_noisy = ttk.Radiobutton(audio_row, text="", value="noisy", variable=self.audio_mode)
        self.rad_audio_noisy.pack(side="left", padx=(10, 0))
        self.rad_audio_movie = ttk.Radiobutton(audio_row, text="", value="movie", variable=self.audio_mode)
        self.rad_audio_movie.pack(side="left", padx=(10, 0))
        # Row 5: Output folder
        self.lbl_output = ttk.Label(self.frame_settings, text="")
        self.lbl_output.grid(row=5, column=0, padx=6, pady=3, sticky="e")
        ttk.Entry(self.frame_settings, textvariable=self.var_output_dir).grid(
            row=5, column=1, columnspan=3, pady=3, sticky="ew")
        self.btn_browse = ttk.Button(self.frame_settings, text="", command=self.browse_output_dir)
        self.btn_browse.grid(row=5, column=4, pady=3, sticky="w")
        # Row 6: checkboxes
        self.chk_overwrite = ttk.Checkbutton(self.frame_settings, text="", variable=self.var_overwrite)
        self.chk_overwrite.grid(row=6, column=1, pady=2, sticky="w")
        self.chk_offline = ttk.Checkbutton(self.frame_settings, text="", variable=self.var_offline)
        self.chk_offline.grid(row=6, column=2, columnspan=2, pady=2, sticky="w")
        # Row 7: hint
        self.lbl_hint = ttk.Label(self.frame_settings, text="", foreground="gray")
        self.lbl_hint.grid(row=7, column=0, columnspan=5, padx=6, pady=2, sticky="w")

        # Translate + diarization row (optional offline packs, Phase 2)
        self.frame_packs = ttk.Frame(self.root)
        self.frame_packs.pack(fill="x", **pad)
        self.lbl_translate = ttk.Label(self.frame_packs, text="")
        self.lbl_translate.pack(side="left")
        self.cmb_translate = ttk.Combobox(
            self.frame_packs, textvariable=self.var_translate_display,
            values=[""] + language_options()[len(SPECIAL_LANGUAGE_LABELS):], width=24)
        self.cmb_translate.pack(side="left", padx=(4, 8))
        self.cmb_translate.bind("<<ComboboxSelected>>", lambda e: self._sync_translate_from_display())
        self.cmb_translate.bind("<FocusOut>", lambda e: self._sync_translate_from_display())
        self.chk_diarize = ttk.Checkbutton(self.frame_packs, text="", variable=self.var_diarize)
        self.chk_diarize.pack(side="left")
        self.btn_download_translate_pack = ttk.Button(
            self.frame_packs, text="", command=lambda: self._start_pack_download("translate"))
        self.btn_download_translate_pack.pack(side="left", padx=(8, 0))
        self.btn_download_speaker_pack = ttk.Button(
            self.frame_packs, text="", command=lambda: self._start_pack_download("speakers"))
        self.btn_download_speaker_pack.pack(side="left", padx=4)

        action_row = ttk.Frame(self.root)
        action_row.pack(fill="x", **pad)
        self.btn_start = ttk.Button(action_row, text="", command=self.start)
        self.btn_start.pack(side="left")
        self.btn_stop = ttk.Button(action_row, text="", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        self.btn_preview = ttk.Button(action_row, text="", command=self.show_preview)
        self.btn_preview.pack(side="left", padx=6)
        self.btn_edit_subtitles = ttk.Button(action_row, text="", command=self.show_editor)
        self.btn_edit_subtitles.pack(side="left", padx=6)
        self.btn_clear_log = ttk.Button(action_row, text="", command=self.clear_log)
        self.btn_clear_log.pack(side="left")
        ttk.Label(action_row, textvariable=self.var_status).pack(side="left", padx=12)

        self.progress = ttk.Progressbar(self.root, mode="determinate", maximum=100, value=0)
        self.progress.pack(fill="x", padx=8, pady=2)
        # Keyboard shortcuts: Ctrl+O add files, Ctrl+Enter start, Esc stop
        self.root.bind("<Control-o>", lambda e: self.add_files_dialog())
        self.root.bind("<Control-Return>", lambda e: self.start())
        self.root.bind("<Escape>", lambda e: self.stop() if self.proc else None)
        self.listbox.bind("<Delete>", lambda e: self.remove_selected())

        # Menubar: File (Recent files submenu + Clear) | Help (About)
        self.menubar = tk.Menu(self.root, tearoff=0)
        self.root.config(menu=self.menubar)
        self.file_menu = tk.Menu(self.menubar, tearoff=0)
        self._recent_files_menu = tk.Menu(self.file_menu, tearoff=0)
        self.file_menu.add_cascade(label="", menu=self._recent_files_menu)
        self.file_menu.add_separator()
        self.file_menu.add_command(label="", command=self._clear_recent_files)
        self.menubar.add_cascade(label="", menu=self.file_menu)
        self.help_menu = tk.Menu(self.menubar, tearoff=0)
        self.help_menu.add_command(label="", command=self.show_about)
        self.menubar.add_cascade(label="", menu=self.help_menu)
        self._update_recent_files_menu()

        self.frame_log = ttk.LabelFrame(self.root, text="")
        self.frame_log.pack(fill="both", expand=True, **pad)
        self.log_text = tk.Text(self.frame_log, height=10, wrap="word", font=("Consolas", 10))
        log_scroll = ttk.Scrollbar(self.frame_log, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

        if HAS_DND:
            for widget in (self.root, self.listbox):
                widget.drop_target_register(DND_FILES)
                widget.bind("<<Drop>>", self.on_drop)

    # ------------------------------------------------------------ i18n core
    def apply_language(self, lang: str, log_ready: bool = False):
        if lang not in UI_LANGUAGES:
            lang = "en"
        self.ui_lang = lang
        self.var_ui_lang_name.set(UI_LANGUAGES[lang])

        self.lbl_ui_lang.configure(text=self.t("ui_language"))
        self.frame_files.configure(text=self.t("files_frame"))
        self.btn_add_files.configure(text=self.t("add_files"))
        self.btn_add_folder.configure(text=self.t("add_folder"))
        self.btn_remove.configure(text=self.t("remove_selected"))
        self.btn_clear.configure(text=self.t("clear"))
        self.frame_preset.configure(text=self.t("preset_frame"))
        for name, radio in self.preset_radios.items():
            radio.configure(text=self.t(PRESET_LABEL_KEY[name]))
        self.frame_settings.configure(text=self.t("settings_frame"))
        self.lbl_model.configure(text=self.t("model"))
        self.lbl_language.configure(text=self.t("language_code"))
        self.lbl_compute.configure(text=self.t("compute"))
        self.lbl_device.configure(text=self.t("device"))
        self.lbl_format.configure(text=self.t("format"))
        self.lbl_timing.configure(text=self.t("timing"))
        self.lbl_beam.configure(text=self.t("beam_size"))
        self.lbl_jobs.configure(text=self.t("jobs"))
        self.rad_timing_words.configure(text=self.t("word_timing_accurate"))
        self.rad_timing_segments.configure(text=self.t("segment_timing_fast"))
        self.lbl_audio.configure(text=self.t("audio_mode"))
        self.rad_audio_none.configure(text=self.t("audio_none"))
        self.rad_audio_quiet.configure(text=self.t("audio_quiet"))
        self.rad_audio_noisy.configure(text=self.t("audio_noisy"))
        self.rad_audio_movie.configure(text=self.t("audio_movie"))
        self.lbl_output.configure(text=self.t("output_folder"))
        self.btn_browse.configure(text=self.t("browse"))
        self.btn_browse_model.configure(text=self.t("browse"))
        self.chk_overwrite.configure(text=self.t("overwrite"))
        self.chk_offline.configure(text=self.t("offline"))
        self.lbl_hint.configure(text=self.t("settings_hint"))
        self.btn_start.configure(text=self.t("start"))
        self.btn_stop.configure(text=self.t("stop"))
        self.btn_preview.configure(text=self.t("preview"))
        self.btn_edit_subtitles.configure(text=self.t("edit_subtitles"))
        self.lbl_translate.configure(text=self.t("translate_to"))
        self.chk_diarize.configure(text=self.t("diarize_check"))
        self.btn_download_translate_pack.configure(text=self.t("download_translate_pack"))
        self.btn_download_speaker_pack.configure(text=self.t("download_speaker_pack"))
        self.btn_clear_log.configure(text=self.t("clear_log"))
        self.frame_log.configure(text=self.t("log_frame"))
        self._update_preset_info()
        # Menubar labels: File cascade is index 0, Help index 1 (both tearoff=0)
        self.menubar.entryconfigure(0, label=self.t("file_menu"))
        self.menubar.entryconfigure(1, label=self.t("help_menu"))
        self.file_menu.entryconfigure(0, label=self.t("recent_files_menu"))
        self.file_menu.entryconfigure(2, label=self.t("clear_recent"))
        self.help_menu.entryconfigure(0, label=self.t("about_menu"))
        self._update_recent_files_menu()

        if self.proc is None and not self._stopping:
            self.var_status.set(self.t("ready") if not self.files
                                  else self.t("queued", n=len(self.files)))
        if log_ready:
            self._log(self.t("log_ready"))
            if HAS_DND:
                self._log(self.t("drag_tip"))
        self._save_settings()

    def _on_ui_language_selected(self, _event=None):
        chosen = self.var_ui_lang_name.get()
        for code, native in UI_LANGUAGES.items():
            if native == chosen:
                self.apply_language(code)
                break

    # -------------------------------------------------------------- settings
    def current_settings(self) -> dict:
        return {
            "ui_language": self.ui_lang,
            "preset": self.var_preset.get(),
            "model": self.var_model.get(),
            "language": self.var_language.get(),
            "compute": self.var_compute.get(),
            "device": self.var_device.get(),
            "timing": self.timing_mode.get(),
            "beam_size": parse_beam_size(self.var_beam_size.get()),
            "jobs": parse_jobs(self.var_jobs.get()),
            "audio_mode": self.audio_mode.get() if self.audio_mode.get() in AUDIO_MODES else "none",
            "output_dir": self.var_output_dir.get(),
            "output_format": self.var_output_format.get() if self.var_output_format.get() in OUTPUT_FORMATS else "srt",
            "overwrite": bool(self.var_overwrite.get()),
            "offline": bool(self.var_offline.get()),
            "translate_to": self.var_translate_to.get().strip() if hasattr(self, "var_translate_to") else "",
            "diarize": bool(self.var_diarize.get()) if hasattr(self, "var_diarize") else False,
            "recent_files": list(self.recent_files),
        }

    def _save_settings(self):
        try:
            save_settings(self.current_settings())
        except Exception:
            pass  # persistence is best-effort; never block the UI over it

    # ------------------------------------------------------------- file list
    def add_files(self, paths):
        added = 0
        fresh_recent: list[str] = []
        for raw in paths:
            p = Path(str(raw))
            if p.is_dir():
                candidates = sorted(x for x in p.iterdir()
                                      if x.is_file() and x.suffix.lower() in SUPPORTED_EXTS)
            elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                candidates = [p]
            else:
                continue
            for c in candidates:
                if c not in self.files:
                    self.files.append(c)
                    self.listbox.insert("end", str(c))
                    added += 1
                if str(c) not in fresh_recent:
                    fresh_recent.append(str(c))
        if fresh_recent:
            merged = fresh_recent + [r for r in self.recent_files if r not in fresh_recent]
            self.recent_files = merged[:10]
            self._update_recent_files_menu()
            self._save_settings()
        if added and self.proc is None:
            self.var_status.set(self.t("queued", n=len(self.files)))
        return added

    def add_files_dialog(self):
        types = [("Audio/video", "*.mp3 *.m4a *.wav *.ogg *.flac *.aac *.opus *.mp4 *.mkv"),
                 ("All files", "*.*")]
        chosen = filedialog.askopenfilenames(title="SRTMaker", filetypes=types)
        if chosen:
            self.add_files(chosen)

    def add_folder_dialog(self):
        chosen = filedialog.askdirectory(title="SRTMaker")
        if chosen:
            self.add_files([chosen])

    def remove_selected(self):
        for idx in reversed(self.listbox.curselection()):
            del self.files[idx]
            self.listbox.delete(idx)
        if self.proc is None:
            self.var_status.set(self.t("queued", n=len(self.files)) if self.files else self.t("ready"))

    def clear_files(self):
        self.files.clear()
        self.listbox.delete(0, "end")
        if self.proc is None:
            self.var_status.set(self.t("ready"))

    def on_drop(self, event):
        try:
            paths = self.root.tk.splitlist(event.data)
        except Exception:
            paths = [event.data]
        self.add_files(list(paths))

    # --------------------------------------------------------------- presets
    def _sync_language_from_display(self):
        if self._syncing_language_display:
            return
        code = parse_language_selection(self.var_language_display.get())
        if code:
            self.var_language.set(code)

    def _set_language_display(self, code):
        self._syncing_language_display = True
        try:
            self.var_language_display.set(format_language_option(code))
        finally:
            self._syncing_language_display = False

    def _sync_translate_from_display(self):
        code = parse_language_selection(self.var_translate_display.get())
        if code in SPECIAL_LANGUAGE_LABELS:
            code = ""
        self.var_translate_to.set(code)

    def _packs_dir(self) -> Path:
        return SETTINGS_PATH.parent / "packs"

    def _diarize_dir(self) -> Path:
        return SETTINGS_PATH.parent / "diarization_models"

    def _start_pack_download(self, kind):
        if self._pack_thread is not None and self._pack_thread.is_alive():
            return
        src = tgt = ""
        if kind == "translate":
            self._sync_translate_from_display()
            self._sync_language_from_display()
            src = self.var_language.get().strip()
            tgt = self.var_translate_to.get().strip()
            if not tgt or not src or src in SPECIAL_LANGUAGE_LABELS or tgt in SPECIAL_LANGUAGE_LABELS:
                messagebox.showwarning("SRTMaker", self.t("packs_need_language"))
                return
        self.btn_download_translate_pack.configure(state="disabled")
        self.btn_download_speaker_pack.configure(state="disabled")
        self._log(self.t("packs_downloading"))
        packs_dir, diarize_dir = self._packs_dir(), self._diarize_dir()

        def worker():
            try:
                if kind == "translate":
                    import packs as _packs

                    index = _packs.fetch_index()
                    for info in _packs.find_packs(src, tgt, index=index):
                        if not _packs.is_installed(info.src, info.tgt, packs_dir):
                            _packs.download_pack(info, packs_dir)
                else:
                    import diarize as _diarize

                    _diarize.download_pack(diarize_dir)
                self._pack_queue.put(("ok", kind))
            except Exception as e:  # noqa: BLE001 - reported to the user verbatim
                self._pack_queue.put(("err", f"{kind}: {e}"))

        self._pack_thread = threading.Thread(target=worker, daemon=True)
        self._pack_thread.start()
        self.root.after(250, self._drain_pack_queue)

    def _drain_pack_queue(self):
        try:
            status, payload = self._pack_queue.get_nowait()
        except queue.Empty:
            if self._pack_thread is not None and self._pack_thread.is_alive():
                self.root.after(250, self._drain_pack_queue)
            return
        self.btn_download_translate_pack.configure(state="normal")
        self.btn_download_speaker_pack.configure(state="normal")
        self._pack_thread = None
        if status == "ok":
            self._log(self.t("packs_done"))
        else:
            self._log(self.t("packs_failed", err=payload))
            messagebox.showerror("SRTMaker", self.t("packs_failed", err=payload))

    def _filter_language_options(self, _event=None):
        text = self.var_language_display.get().strip().casefold()
        options = language_options()
        if text:
            filtered = [o for o in options if text in o.casefold()][:60]
            options = filtered or options[:60]
        self.cmb_language.configure(values=options)

    def on_preset_change(self):
        model, language, compute = PRESETS[self.var_preset.get()]
        self.var_model.set(model)
        self.var_language.set(language)
        self.var_compute.set(compute)
        if hasattr(self, "var_language_display"):
            self._set_language_display(language)
        self._update_preset_info()
        self._save_settings()

    def _update_preset_info(self):
        key = PRESET_INFO_KEY.get(self.var_preset.get())
        if key and hasattr(self, "lbl_preset_info"):
            self.lbl_preset_info.configure(text=self.t(key))

    def show_about(self):
        messagebox.showinfo(f"SRTMaker {VERSION}", self.t("about_text", version=VERSION))

    def browse_output_dir(self):
        chosen = filedialog.askdirectory(title="SRTMaker")
        if chosen:
            self.var_output_dir.set(chosen)

    def browse_model_dir(self):
        # faster-whisper models are folders (or HF repo ids typed by hand);
        # picking a local model folder fills the Model entry with its path.
        chosen = filedialog.askdirectory(title="SRTMaker")
        if chosen:
            self.var_model.set(chosen)

    # ------------------------------------------------------------- processes
    def build_current_command(self):
        self._sync_language_from_display()
        self._sync_translate_from_display()
        translate_code = self.var_translate_to.get().strip()
        if translate_code == self.var_language.get().strip():
            translate_code = ""  # same language: nothing to translate
        out_fmt = self.var_output_format.get().strip().lower()
        return build_command(
            self.files,
            self.var_model.get().strip(),
            self.var_language.get().strip(),
            self.var_compute.get().strip(),
            output_dir=self.var_output_dir.get().strip() or None,
            overwrite=self.var_overwrite.get(),
            offline=self.var_offline.get(),
            device=self.var_device.get().strip() or "auto",
            timing=self.timing_mode.get().strip() or "words",
            beam_size=parse_beam_size(self.var_beam_size.get()),
            output_format=out_fmt if out_fmt in OUTPUT_FORMATS else "srt",
            jobs=parse_jobs(self.var_jobs.get()),
            audio_mode=self.audio_mode.get() if self.audio_mode.get() in AUDIO_MODES else "none",
            translate_to=translate_code,
            diarize=bool(self.var_diarize.get()),
            data_dir=str(SETTINGS_PATH.parent),
        )

    def start(self):
        if self.proc is not None:
            return
        if not self.files:
            messagebox.showwarning("SRTMaker", self.t("warn_no_files"))
            return
        self._sync_language_from_display()
        lang_code = self.var_language.get().strip()
        if lang_code not in known_language_codes():
            messagebox.showwarning(
                "SRTMaker",
                self.t("warn_unknown_language",
                       code=self.var_language_display.get().strip() or lang_code))
            self.var_language.set("auto")
            self._set_language_display("auto")
        if not BACKEND_SCRIPT.exists():
            messagebox.showerror("SRTMaker", self.t("backend_missing", path=str(BACKEND_SCRIPT)))
            return
        self._save_settings()
        cmd = self.build_current_command()
        self._log(" ".join(f'"{c}"' if " " in c else c for c in cmd))
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
                creationflags=flags,
            )
        except Exception as e:
            messagebox.showerror("SRTMaker", self.t("start_error", err=e))
            self.proc = None
            return
        self._file_idx = -1
        self._duration = None
        self._stopping = False
        # Snapshot run state: settings/file edits made during the (possibly
        # long) run must not change which paths _finish/_cleanup report.
        self._run_outputs = [self._output_path_for(f) for f in self.files]
        self._run_file_count = len(self.files)
        self._run_jobs = parse_jobs(self.var_jobs.get())
        self._run_completed = 0
        # Reset language tracking for new transcription
        self._last_detected_lang = None
        self._last_lang_prob = None
        self.progress.configure(value=0)
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.var_status.set(self.t("running"))
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        proc = self.proc
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                self.out_queue.put(line.rstrip("\n"))
        except Exception:
            pass
        rc = proc.wait()
        self.out_queue.put(("__DONE__", rc))

    def stop(self):
        if self.proc is None:
            return
        self._stopping = True
        self.var_status.set(self.t("stopping"))
        self._log(self.t("stop_requested"))
        pid = self.proc.pid
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass

    def _output_path_for(self, media: Path) -> Path:
        ext = OUTPUT_FORMATS.get(self.var_output_format.get().strip().lower(), ".srt")
        out_dir = self.var_output_dir.get().strip()
        return (Path(out_dir) / (media.stem + ext)) if out_dir else (media.parent / (media.stem + ext))

    def _cleanup_tmp_files(self, outputs=None):
        removed = 0
        if outputs is None:
            outputs = [self._output_path_for(f) for f in self.files]
        for out in outputs:
            tmp = out.with_suffix(out.suffix + ".tmp")
            try:
                if tmp.exists():
                    tmp.unlink()
                    removed += 1
            except OSError:
                pass
        if removed:
            self._log(self.t("cleaned_tmp", n=removed))

    def _finish(self, rc, detected_language=None, language_probability=None):
        self.proc = None
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        lang_suffix = ""
        if detected_language:
            lang_suffix = f" · {detected_language}"
            if language_probability is not None:
                lang_suffix += f" ({language_probability:.0%})"
        if rc == 0 and not self._stopping:
            self.progress.configure(value=100)
            self.var_status.set(self.t("done_status") + lang_suffix)
            self._log(self.t("finished_log"))
            outs = self._run_outputs if self._run_outputs is not None else \
                [self._output_path_for(f) for f in self.files]
            messagebox.showinfo("SRTMaker", self.t("done_text", paths="\n".join(str(p) for p in outs)))
        elif self._stopping:
            self._cleanup_tmp_files(self._run_outputs)
            self.var_status.set(self.t("stopped") + lang_suffix)
            self._log(self.t("process_ended", rc=rc))
        else:
            self.var_status.set(self.t("failed_status", rc=rc) + lang_suffix)
            self._log(self.t("process_ended", rc=rc))
        self._run_outputs = None
        self._run_file_count = 0
        self._run_jobs = 1
        self._run_completed = 0
        self._stopping = False

    # ---------------------------------------------------------------- output
    def _log(self, line):
        self.log_text.insert("end", line + "\n")
        self.log_text.see("end")
        self._log_lines += 1
        if self._log_lines % 500 == 0:  # cap the widget; keep the log bounded
            try:
                total = int(self.log_text.index("end-1c").split(".")[0])
            except Exception:
                total = 0
            if total > 6000:
                self.log_text.delete("1.0", f"{total - 5000}.0")
                self._log_lines = 5000

    def clear_log(self):
        self.log_text.delete("1.0", "end")
        self._log_lines = 0

    def _find_output_preview(self):
        """First existing output file for the queued inputs, or None.

        Shared by Preview and the subtitle editor: run outputs first,
        then per-file output paths, then (when idle) the newest matching
        file in the chosen output folder.
        """
        if self._run_outputs:
            candidates = [p for p in self._run_outputs if p.exists()]
        else:
            candidates = [self._output_path_for(f) for f in self.files if self._output_path_for(f).exists()]
        if not candidates and not self._run_outputs:
            out_dir = self.var_output_dir.get().strip()
            ext = OUTPUT_FORMATS.get(self.var_output_format.get().strip().lower(), ".srt")
            if out_dir and Path(out_dir).is_dir():
                found = sorted(Path(out_dir).glob("*" + ext),
                               key=lambda p: p.stat().st_mtime, reverse=True)
                candidates = found[:1]
        return candidates[0] if candidates else None

    def _media_for_subtitle(self, subtitle_path):
        """Queued media file matching a subtitle path's stem, or None."""
        subtitle_path = Path(subtitle_path)
        for media in self.files:
            if media.name == subtitle_path.stem:
                return media
        for media in self.files:
            if media.stem == subtitle_path.stem:
                return media
        return None

    def show_editor(self):
        """Open the subtitle editor on the newest output, else a picker."""
        subtitle_path = self._find_output_preview()
        if subtitle_path is None:
            chosen = filedialog.askopenfilename(
                title=self.t("edit_subtitles"),
                filetypes=[("Subtitles", "*.srt *.vtt *.ass *.json *.txt"),
                           ("All files", "*.*")])
            if not chosen:
                return
            subtitle_path = Path(chosen)
        try:
            subtitle_cues = load_subtitle_cues(subtitle_path)
        except Exception as e:
            messagebox.showerror("SRTMaker", self.t("edit_load_error", err=e))
            return
        try:
            from editor import SubtitleEditor, save_cues_atomic

            def _on_save(new_cues, path):
                save_cues_atomic(new_cues, Path(path))

            self._subtitle_editor = SubtitleEditor(
                self.root, subtitle_cues,
                media_path=self._media_for_subtitle(subtitle_path),
                on_save=_on_save, subtitle_path=subtitle_path,
                ui_lang=self.ui_lang)
        except Exception as e:
            messagebox.showerror("SRTMaker", self.t("edit_load_error", err=e))

    def show_preview(self):
        """Show the first existing output file for the queued inputs."""
        preview_path = self._find_output_preview()
        if preview_path is None:
            messagebox.showinfo("SRTMaker", self.t("no_output_preview"))
            return
        try:
            out_text = preview_path.read_text(encoding="utf-8")
        except Exception as e:
            messagebox.showerror("SRTMaker", f"{preview_path}:\n{e}")
            return

        preview_win = tk.Toplevel(self.root)
        preview_win.title(f"{self.t('preview_title')} — {preview_path.name}")
        preview_win.geometry("640x440")
        preview_win.transient(self.root)
        preview_win.grab_set()

        preview_top = ttk.Frame(preview_win, padding=8)
        preview_top.pack(fill="x", side="top")
        ttk.Label(preview_top, text=self.t("search")).pack(side="left")
        search_var = tk.StringVar()
        search_entry = ttk.Entry(preview_top, textvariable=search_var, width=30)
        search_entry.pack(side="left", padx=4)
        search_entry.focus_set()
        ttk.Button(preview_top, text=self.t("copy_all"),
                   command=lambda: self._copy_srt_text(out_text)).pack(side="right", padx=4)

        text_frame = ttk.Frame(preview_win)
        text_frame.pack(fill="both", expand=True, padx=8, pady=4)
        text_area = tk.Text(text_frame, wrap="word", font=("Segoe UI", 10))
        scroll = ttk.Scrollbar(text_frame, orient="vertical", command=text_area.yview)
        text_area.configure(yscrollcommand=scroll.set)
        text_area.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        text_area.insert("1.0", out_text)
        text_area.tag_config("highlight", background="yellow", foreground="black")
        text_area.configure(state="disabled")

        def do_search(event=None):
            term = search_var.get()
            text_area.tag_remove("highlight", "1.0", "end")
            if not term:
                return
            start_idx = "1.0"
            while True:
                pos = text_area.search(term, start_idx, stopindex="end")
                if not pos:
                    break
                end_pos = f"{pos}+{len(term)}c"
                text_area.tag_add("highlight", pos, end_pos)
                start_idx = end_pos

        search_entry.bind("<KeyRelease>", do_search)
        preview_win.bind("<Escape>", lambda e: preview_win.destroy())

    def _copy_srt_text(self, text):
        """Copy text to the clipboard (preview window stays open)."""
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()

    def _update_recent_files_menu(self):
        """Rebuild only the Recent-files submenu (parent File menu is untouched)."""
        self._recent_files_menu.delete(0, "end")
        if not self.recent_files:
            self._recent_files_menu.add_command(label=self.t("no_recent_files"), state="disabled")
            return
        for path in self.recent_files[:10]:
            self._recent_files_menu.add_command(
                label=Path(path).name,
                command=lambda p=path: self._open_recent_file(p),
            )

    def _clear_recent_files(self):
        self.recent_files = []
        self._save_settings()
        self._update_recent_files_menu()

    def _open_recent_file(self, path: str):
        p = Path(path)
        if p.exists():
            self.add_files([p])  # add_files refreshes the menu + saves
        else:
            self.recent_files = [r for r in self.recent_files if r != path]
            self._save_settings()
            self._update_recent_files_menu()

    def _poll_queue(self):
        # Track last detected language from output lines
        if not hasattr(self, "_last_detected_lang"):
            self._last_detected_lang = None
            self._last_lang_prob = None
        try:
            while True:
                item = self.out_queue.get_nowait()
                if isinstance(item, tuple) and item and item[0] == "__DONE__":
                    self._finish(item[1], self._last_detected_lang, self._last_lang_prob)
                    self._last_detected_lang = None
                    self._last_lang_prob = None
                    continue
                line = str(item)
                self._log(line)
                self._update_progress(line)
                # Parse "Detected language: xx (p=yy%)" from output lines
                m = re.search(r"Detected language:\s*(\S+)\s*\(p=(\d+)%\)", line)
                if m:
                    self._last_detected_lang = m.group(1)
                    self._last_lang_prob = float(m.group(2)) / 100.0
        except queue.Empty:
            pass
        self.root.after(120, self._poll_queue)

    def _update_progress(self, line):
        if not line:
            return
        total = self._run_file_count or len(self.files)
        if "Transcribing:" in line:
            self._file_idx += 1
            self._duration = None
            self.var_status.set(self.t("transcribing_file", i=self._file_idx + 1, n=total))
            return
        # Parallel mode: workers are quiet; the parent prints one
        # Done:/ERROR line per finished file, which drives progress here.
        if self._run_jobs > 1 and (line.startswith("Done:") or line.startswith("ERROR transcribing")):
            self._run_completed += 1
            done_n = min(self._run_completed, total)
            self.progress.configure(value=min(self._run_completed / max(total, 1), 1.0) * 100.0)
            self.var_status.set(self.t("transcribing_file", i=done_n, n=total))
            return
        dur = line_duration_seconds(line)
        if dur:
            self._duration = dur
            return
        # Works for both timing modes: the backend prints "[start --> end] text".
        ts = line_timestamp_seconds(line)
        if ts is not None and self._duration and self._file_idx >= 0:
            frac = min(ts / self._duration, 1.0)
            overall = (self._file_idx + frac) / max(total, 1) * 100.0
            self.progress.configure(value=overall)
            self.var_status.set(
                f"{self.t('transcribing_file', i=self._file_idx + 1, n=total)} · {frac:.0%}"
            )

    def on_close(self):
        if self.proc is not None:
            if not messagebox.askyesno("SRTMaker", self.t("quit_text")):
                return
            self.stop()
        self._save_settings()
        self.root.destroy()


def main():
    import multiprocessing

    multiprocessing.freeze_support()  # required for frozen worker spawn
    try:  # crisper widgets on high-DPI displays (Windows only, best effort)
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    try:
        root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
        app = SRTMakerApp(root)
        if len(sys.argv) > 1:  # files passed as arguments (e.g. dropped on shortcut)
            app.add_files(sys.argv[1:])
        root.protocol("WM_DELETE_WINDOW", app.on_close)
        root.mainloop()
    except Exception as e:  # pythonw hides tracebacks; at least show the error
        try:
            messagebox.showerror("SRTMaker", STRINGS["en"]["startup_error"].format(err=e))
        except Exception:
            raise


if __name__ == "__main__":
    main()
