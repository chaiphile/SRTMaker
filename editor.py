"""Tkinter subtitle editor window (Phase 2).

``SubtitleEditor(parent, cues, media_path=None, on_save=None)`` — a
Toplevel with a cue table, per-cue timing/text/speaker editing, pure
``cues`` ops, snapshot undo/redo and atomic save in SRT/VTT/ASS/TXT/JSON.

RTL note: cue files stay correct logical-order UTF-8 (see cues.py). Tk's
own text shaping on Windows is imperfect for Persian/Arabic display
(missing glyph joining / bidi reordering in places); that is a display
limitation only — we deliberately do not attempt reshaper hacks here.
"""
from __future__ import annotations

import shutil
import subprocess
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from cues import (Cue, clone_cues, cps, delete_cue, find_replace_cues,
                  format_timestamp, insert_cue, merge_cues, parse_timestamp,
                  renumber, shift_cues, split_cue, to_ass, to_json, to_srt,
                  to_txt, to_vtt)

# Editor-local strings (kept out of srtmaker.STRINGS so the enforced
# 3-language parity test there is unaffected). srtmaker passes its
# current ui_lang; a caller may pass a partial `strings` dict override.
EDITOR_STRINGS = {
    "en": {
        "title": "Subtitle editor",
        "save": "Save",
        "save_as": "Save As...",
        "undo": "Undo",
        "redo": "Redo",
        "play_from_here": "Play from here",
        "split": "Split at cursor",
        "merge_next": "Merge with next",
        "insert": "Insert cue",
        "delete": "Delete cue",
        "find": "Find:",
        "replace": "Replace:",
        "replace_all": "Replace all",
        "start": "Start:",
        "end": "End:",
        "speaker": "Speaker:",
        "shift_all": "Shift all:",
        "apply_shift": "Apply shift",
        "cue_text": "Cue text:",
        "col_num": "#",
        "col_start": "Start",
        "col_end": "End",
        "col_dur": "Duration",
        "col_cps": "CPS",
        "col_speaker": "Speaker",
        "col_text": "Text",
        "play_no_player": "No media player found. Install VLC or mpv to use Play from here.",
        "play_no_media": "No media file is linked to this editor.",
        "unsaved_changes": "Discard unsaved changes?",
        "invalid_time": "Invalid time format (use HH:MM:SS,mmm).",
        "save_failed": "Could not save:\n{err}",
        "no_cue_selected": "Select a cue first.",
    },
    "de": {
        "title": "Untertitel-Editor",
        "save": "Speichern",
        "save_as": "Speichern unter...",
        "undo": "Rückgängig",
        "redo": "Wiederholen",
        "play_from_here": "Von hier abspielen",
        "split": "Bei Cursor teilen",
        "merge_next": "Mit nächster verbinden",
        "insert": "Einfügen",
        "delete": "Löschen",
        "find": "Suchen:",
        "replace": "Ersetzen:",
        "replace_all": "Alle ersetzen",
        "start": "Start:",
        "end": "Ende:",
        "speaker": "Sprecher:",
        "shift_all": "Alle verschieben:",
        "apply_shift": "Verschieben",
        "cue_text": "Cue-Text:",
        "col_num": "#",
        "col_start": "Start",
        "col_end": "Ende",
        "col_dur": "Dauer",
        "col_cps": "CPS",
        "col_speaker": "Sprecher",
        "col_text": "Text",
        "play_no_player": "Kein Medienplayer gefunden. Installiere VLC oder mpv, um „Von hier abspielen“ zu nutzen.",
        "play_no_media": "Mit diesem Editor ist keine Mediendatei verknüpft.",
        "unsaved_changes": "Nicht gespeicherte Änderungen verwerfen?",
        "invalid_time": "Ungültiges Zeitformat (HH:MM:SS,mmm verwenden).",
        "save_failed": "Speichern fehlgeschlagen:\n{err}",
        "no_cue_selected": "Wähle zuerst einen Cue aus.",
    },
    "fa": {
        "title": "ویرایشگر زیرنویس",
        "save": "ذخیره",
        "save_as": "ذخیره به‌عنوان...",
        "undo": "واگرد",
        "redo": "بازانجام",
        "play_from_here": "پخش از اینجا",
        "split": "تقسیم در مکان‌نما",
        "merge_next": "ادغام با بعدی",
        "insert": "درج",
        "delete": "حذف",
        "find": "جستجو:",
        "replace": "جایگزینی:",
        "replace_all": "جایگزینی همه",
        "start": "شروع:",
        "end": "پایان:",
        "speaker": "گوینده:",
        "shift_all": "جابه‌جایی همه:",
        "apply_shift": "اعمال جابه‌جایی",
        "cue_text": "متن زیرنویس:",
        "col_num": "#",
        "col_start": "شروع",
        "col_end": "پایان",
        "col_dur": "مدت",
        "col_cps": "CPS",
        "col_speaker": "گوینده",
        "col_text": "متن",
        "play_no_player": "پخش‌کننده‌ای یافت نشد. برای استفاده از «پخش از اینجا» VLC یا mpv را نصب کنید.",
        "play_no_media": "هیچ فایل رسانه‌ای به این ویرایشگر پیوند داده نشده است.",
        "unsaved_changes": "تغییرات ذخیره‌نشده دور ریخته شود؟",
        "invalid_time": "قالب زمان نامعتبر است (از HH:MM:SS,mmm استفاده کنید).",
        "save_failed": "ذخیره ممکن نشد:\n{err}",
        "no_cue_selected": "ابتدا یک زیرنویس را انتخاب کنید.",
    },
}

_SAVE_FILETYPES = [
    ("SubRip (SRT)", "*.srt"),
    ("WebVTT (VTT)", "*.vtt"),
    ("ASS", "*.ass"),
    ("Plain text (TXT)", "*.txt"),
    ("JSON", "*.json"),
    ("All files", "*.*"),
]

# Extension (lowercase, with dot) -> serializer. Unknown extensions -> SRT.
_SERIALIZERS = {".srt": to_srt, ".vtt": to_vtt, ".ass": to_ass,
                ".txt": to_txt, ".json": to_json}


def serialize_cues_for_path(cues, path) -> str:
    path = Path(path)
    serializer = _SERIALIZERS.get(path.suffix.lower(), to_srt)
    return serializer(cues)


def save_cues_atomic(cues, path) -> Path:
    """Write cues to ``path`` atomically (.tmp + replace, like the backend)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(serialize_cues_for_path(cues, path),
                        encoding="utf-8", newline="\n")
    tmp_path.replace(path)
    return path


def parse_shift_value(text) -> float:
    """Tolerant shift amount: seconds float, '250ms', '1.5s', or a signed
    timestamp like '-0:01.500' / '+00:00:02,000'."""
    s = str(text or "").strip()
    if not s:
        raise ValueError("empty shift")
    low = s.lower()
    if low.endswith("ms"):
        return float(s[:-2].replace(",", ".")) / 1000.0
    if low.endswith("s") and ":" not in s:
        return float(s[:-1].replace(",", "."))
    try:
        return float(s.replace(",", "."))
    except ValueError:
        pass
    sign = 1.0
    body = s
    if body[0] in "+-":
        sign = -1.0 if body[0] == "-" else 1.0
        body = body[1:]
    return sign * parse_timestamp(body)


class SubtitleEditor(tk.Toplevel):
    """Modal-ish Toplevel subtitle editor over a list of ``cues.Cue``.

    ``on_save(cues, path)``, when given, performs the actual write (the
    main window passes an atomic writer); otherwise Save writes via
    ``save_cues_atomic``. ``subtitle_path`` is the file Save writes back
    to without prompting. ``strings``/``ui_lang`` select EDITOR_STRINGS.
    """

    def __init__(self, parent, cues, media_path=None, on_save=None,
                 subtitle_path=None, strings=None, ui_lang=None):
        merged = dict(EDITOR_STRINGS["en"])
        if ui_lang in EDITOR_STRINGS:
            merged.update(EDITOR_STRINGS[ui_lang])
        if strings:
            merged.update(strings)
        self._strings = merged

        super().__init__(parent)
        self._parent = parent
        self.cues: list[Cue] = renumber(clone_cues(list(cues or [])))
        self.media_path = Path(media_path) if media_path else None
        self.on_save = on_save
        self._current_path = Path(subtitle_path) if subtitle_path else None
        self._saved_cues = clone_cues(self.cues)
        self._undo: list[list[Cue]] = []
        self._redo: list[list[Cue]] = []
        self._selected_idx: int | None = None
        self._loading = False
        self._playhead: float | None = None

        self.var_start = tk.StringVar()
        self.var_end = tk.StringVar()
        self.var_speaker = tk.StringVar()
        self.var_shift = tk.StringVar()
        self.var_find = tk.StringVar()
        self.var_replace = tk.StringVar()

        self.geometry("920x580")
        self.minsize(720, 440)
        self.transient(parent)
        self._build_ui()
        self._refresh_tree(select_idx=0 if self.cues else None)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind("<Control-z>", lambda e: self.undo())
        self.bind("<Control-y>", lambda e: self.redo())
        self.bind("<Control-s>", lambda e: self.save())

    # --------------------------------------------------------------- strings
    def t(self, key: str, **fmt) -> str:
        text = self._strings[key]
        return text.format(**fmt) if fmt else text

    # ------------------------------------------------------------------- UI
    def _build_ui(self):
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", padx=8, pady=(6, 2))
        ttk.Button(toolbar, text=self.t("save"), command=self.save).pack(side="left")
        ttk.Button(toolbar, text=self.t("save_as"), command=self.save_as).pack(side="left", padx=4)
        self._btn_undo = ttk.Button(toolbar, text=self.t("undo"), command=self.undo)
        self._btn_undo.pack(side="left")
        self._btn_redo = ttk.Button(toolbar, text=self.t("redo"), command=self.redo)
        self._btn_redo.pack(side="left", padx=4)
        ttk.Button(toolbar, text=self.t("play_from_here"),
                   command=self.play_from_here).pack(side="right")

        tree_frame = ttk.Frame(self)
        tree_frame.pack(fill="both", expand=True, padx=8, pady=4)
        columns = ("num", "start", "end", "dur", "cps", "speaker", "text")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="headings",
                                 selectmode="browse")
        headings = {"num": self.t("col_num"), "start": self.t("col_start"),
                    "end": self.t("col_end"), "dur": self.t("col_dur"),
                    "cps": self.t("col_cps"), "speaker": self.t("col_speaker"),
                    "text": self.t("col_text")}
        widths = {"num": 38, "start": 105, "end": 105, "dur": 65, "cps": 55,
                  "speaker": 110, "text": 320}
        for col in columns:
            self.tree.heading(col, text=headings[col])
            self.tree.column(col, width=widths[col],
                             anchor="center" if col not in ("speaker", "text") else "w",
                             stretch=(col == "text"))
        scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        # Delete key handled ONLY on the tree: text editing keeps its own
        # Delete/Backspace behaviour untouched.
        self.tree.bind("<Delete>", self._on_tree_delete)

        detail = ttk.Frame(self)
        detail.pack(fill="x", padx=8, pady=2)
        for col in (1, 3, 5):
            detail.columnconfigure(col, weight=1)
        ttk.Label(detail, text=self.t("start")).grid(row=0, column=0, sticky="e", padx=4, pady=2)
        self._ent_start = ttk.Entry(detail, textvariable=self.var_start, width=16)
        self._ent_start.grid(row=0, column=1, sticky="w", pady=2)
        ttk.Label(detail, text=self.t("end")).grid(row=0, column=2, sticky="e", padx=4, pady=2)
        self._ent_end = ttk.Entry(detail, textvariable=self.var_end, width=16)
        self._ent_end.grid(row=0, column=3, sticky="w", pady=2)
        ttk.Label(detail, text=self.t("speaker")).grid(row=0, column=4, sticky="e", padx=4, pady=2)
        self._ent_speaker = ttk.Entry(detail, textvariable=self.var_speaker, width=18)
        self._ent_speaker.grid(row=0, column=5, sticky="ew", pady=2)
        for entry in (self._ent_start, self._ent_end, self._ent_speaker):
            entry.bind("<FocusOut>", lambda e: self._commit_details())
            entry.bind("<Return>", lambda e: self._commit_details())

        nudge_row = ttk.Frame(self)
        nudge_row.pack(fill="x", padx=8, pady=2)
        for delta_ms in (-100, -10, 10, 100):
            label = f"{delta_ms:+d}ms"
            ttk.Button(nudge_row, text=label,
                       command=lambda d=delta_ms: self._nudge(d / 1000.0)).pack(side="left", padx=2)
        ttk.Label(nudge_row, text=self.t("shift_all")).pack(side="left", padx=(14, 4))
        ttk.Entry(nudge_row, textvariable=self.var_shift, width=12).pack(side="left")
        ttk.Button(nudge_row, text=self.t("apply_shift"),
                   command=self._shift_all).pack(side="left", padx=4)

        ttk.Label(self, text=self.t("cue_text")).pack(fill="x", padx=8, pady=(4, 0))
        text_frame = ttk.Frame(self)
        text_frame.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        self._text = tk.Text(text_frame, height=4, wrap="word", font=("Segoe UI", 11))
        tscroll = ttk.Scrollbar(text_frame, orient="vertical", command=self._text.yview)
        self._text.configure(yscrollcommand=tscroll.set)
        self._text.pack(side="left", fill="both", expand=True)
        tscroll.pack(side="right", fill="y")
        self._text.bind("<FocusOut>", lambda e: self._commit_details())

        ops_row = ttk.Frame(self)
        ops_row.pack(fill="x", padx=8, pady=2)
        ttk.Button(ops_row, text=self.t("split"), command=self.do_split).pack(side="left")
        ttk.Button(ops_row, text=self.t("merge_next"), command=self.do_merge).pack(side="left", padx=4)
        ttk.Button(ops_row, text=self.t("insert"), command=self.do_insert).pack(side="left")
        ttk.Button(ops_row, text=self.t("delete"), command=self.do_delete).pack(side="left", padx=4)

        find_row = ttk.Frame(self)
        find_row.pack(fill="x", padx=8, pady=(2, 6))
        ttk.Label(find_row, text=self.t("find")).pack(side="left")
        ttk.Entry(find_row, textvariable=self.var_find, width=22).pack(side="left", padx=4)
        ttk.Label(find_row, text=self.t("replace")).pack(side="left", padx=(8, 0))
        ttk.Entry(find_row, textvariable=self.var_replace, width=22).pack(side="left", padx=4)
        ttk.Button(find_row, text=self.t("replace_all"),
                   command=self.do_find_replace).pack(side="left")

    # ------------------------------------------------------------- row values
    @staticmethod
    def _row_values(cue: Cue) -> tuple:
        preview = " ".join(cue.text.split())
        if len(preview) > 90:
            preview = preview[:87] + "..."
        return (cue.id, format_timestamp(cue.start), format_timestamp(cue.end),
                f"{max(0.0, cue.end - cue.start):.2f}s", f"{cps(cue):.1f}",
                cue.speaker or "-", preview)

    # --------------------------------------------------------------- dirty
    @property
    def dirty(self) -> bool:
        return self._is_dirty()

    def _is_dirty(self) -> bool:
        if self.cues != self._saved_cues:
            return True
        idx = self._selected_idx
        if idx is None or not (0 <= idx < len(self.cues)):
            return False
        cue = self.cues[idx]
        try:
            if hasattr(self, "_text") and self._text.get("1.0", "end-1c").strip() != cue.text.strip():
                return True
            if self.var_speaker.get().strip() != (cue.speaker or ""):
                return True
            for var, expected in ((self.var_start, cue.start), (self.var_end, cue.end)):
                try:
                    if abs(parse_timestamp(var.get()) - float(expected)) > 1e-9:
                        return True
                except Exception:
                    if var.get().strip():
                        return True
        except tk.TclError:  # widgets already destroyed (close path)
            pass
        return False

    def _update_title(self):
        suffix = f" — {self._current_path.name}" if self._current_path else ""
        mark = " *" if getattr(self, "_text", None) is not None and self._is_dirty() else ""
        try:
            self.title(self.t("title") + suffix + mark)
        except tk.TclError:
            pass

    # -------------------------------------------------------- history / undo
    def _snapshot(self):
        self._undo.append(clone_cues(self.cues))
        self._redo.clear()
        self._update_history_buttons()
        self._update_title()

    def _update_history_buttons(self):
        if hasattr(self, "_btn_undo"):
            self._btn_undo.configure(state="normal" if self._undo else "disabled")
            self._btn_redo.configure(state="normal" if self._redo else "disabled")

    def undo(self):
        if not self._undo:
            return
        self._redo.append(clone_cues(self.cues))
        self.cues = self._undo.pop()
        idx = self._selected_idx
        if idx is not None and idx >= len(self.cues):
            idx = len(self.cues) - 1 if self.cues else None
        self._refresh_tree(select_idx=idx)
        self._update_history_buttons()

    def redo(self):
        if not self._redo:
            return
        self._undo.append(clone_cues(self.cues))
        self.cues = self._redo.pop()
        idx = self._selected_idx
        if idx is not None and idx >= len(self.cues):
            idx = len(self.cues) - 1 if self.cues else None
        self._refresh_tree(select_idx=idx)
        self._update_history_buttons()

    # --------------------------------------------------------- detail editor
    def _clear_details(self):
        self.var_start.set("")
        self.var_end.set("")
        self.var_speaker.set("")
        if hasattr(self, "_text"):
            self._text.delete("1.0", "end")

    def _load_selected(self):
        idx = self._selected_idx
        self._loading = True
        try:
            if idx is None or not (0 <= idx < len(self.cues)):
                self._clear_details()
                return
            cue = self.cues[idx]
            self.var_start.set(format_timestamp(cue.start))
            self.var_end.set(format_timestamp(cue.end))
            self.var_speaker.set(cue.speaker or "")
            self._text.delete("1.0", "end")
            self._text.insert("1.0", cue.text)
        finally:
            self._loading = False
        self._update_title()

    def _commit_details(self) -> bool:
        """Write detail widgets back into the selected cue (one snapshot)."""
        if self._loading:
            return True
        idx = self._selected_idx
        if idx is None or not (0 <= idx < len(self.cues)):
            return True
        cue = self.cues[idx]
        try:
            new_start = parse_timestamp(self.var_start.get())
            new_end = parse_timestamp(self.var_end.get())
        except Exception:
            messagebox.showerror(self.t("title"), self.t("invalid_time"))
            self._load_selected()
            return False
        if new_end < new_start:
            messagebox.showerror(self.t("title"), self.t("invalid_time"))
            self._load_selected()
            return False
        new_text = self._text.get("1.0", "end-1c").strip()
        new_speaker = self.var_speaker.get().strip() or None
        if (new_text == cue.text and abs(new_start - cue.start) < 1e-9
                and abs(new_end - cue.end) < 1e-9 and new_speaker == cue.speaker):
            return True
        self._snapshot()
        text_changed = new_text != cue.text
        cue.text = new_text
        cue.start = float(new_start)
        cue.end = float(new_end)
        cue.speaker = new_speaker
        if text_changed:
            cue.words = None  # word timings no longer match the edited text
        if self.tree.exists(str(idx)):
            self.tree.item(str(idx), values=self._row_values(cue))
        self._update_title()
        return True

    def _selected_or_warn(self):
        idx = self._selected_idx
        if idx is None or not (0 <= idx < len(self.cues)):
            messagebox.showinfo(self.t("title"), self.t("no_cue_selected"))
            return None
        return idx

    # ------------------------------------------------------------------ tree
    def _refresh_tree(self, select_idx=None):
        self._loading = True
        try:
            for iid in self.tree.get_children():
                self.tree.delete(iid)
            for i, cue in enumerate(self.cues):
                self.tree.insert("", "end", iid=str(i), values=self._row_values(cue))
            if select_idx is not None and 0 <= select_idx < len(self.cues):
                self._selected_idx = select_idx
                self.tree.selection_set(str(select_idx))
                self.tree.focus(str(select_idx))
                self.tree.see(str(select_idx))
            else:
                self._selected_idx = None
                self.tree.selection_remove(self.tree.selection())
        finally:
            self._loading = False
        self._load_selected()
        self._update_history_buttons()
        self._update_title()

    def _on_tree_select(self, _event=None):
        if self._loading:
            return
        selection = self.tree.selection()
        if not selection:
            return
        try:
            new_idx = int(selection[0])
        except (ValueError, IndexError):
            return
        if new_idx == self._selected_idx:
            return
        if not self._commit_details():
            # Invalid pending times were reverted; keep old selection.
            self._loading = True
            try:
                self.tree.selection_set(str(self._selected_idx))
            finally:
                self._loading = False
            return
        self._selected_idx = new_idx
        self._load_selected()

    def _on_tree_delete(self, _event=None):
        if self._selected_idx is not None:
            self.do_delete()
        return "break"

    # ------------------------------------------------------------------- ops
    def do_split(self):
        if not self._commit_details():
            return
        idx = self._selected_or_warn()
        if idx is None:
            return
        cue = self.cues[idx]
        playhead = self._playhead
        if playhead is not None and cue.start < playhead < cue.end:
            at_time = playhead
        else:
            text = self._text.get("1.0", "end-1c")
            try:
                offset = int(self._text.count("1.0", "insert"))
            except Exception:
                offset = 0
            if 0 < offset < len(text):
                at_time = cue.start + (offset / len(text)) * (cue.end - cue.start)
            else:
                at_time = (cue.start + cue.end) / 2.0
        self._snapshot()
        self.cues = split_cue(self.cues, idx, at_time)
        self._playhead = None
        self._refresh_tree(select_idx=idx)

    def do_merge(self):
        if not self._commit_details():
            return
        idx = self._selected_or_warn()
        if idx is None or idx + 1 >= len(self.cues):
            return
        self._snapshot()
        self.cues = merge_cues(self.cues, idx)
        self._refresh_tree(select_idx=idx)

    def do_insert(self):
        if not self._commit_details():
            return
        idx = self._selected_idx
        if idx is not None and 0 <= idx < len(self.cues):
            selected = self.cues[idx]
            start = float(selected.end)
            end = start + max(1.0, float(selected.end) - float(selected.start))
            at_idx = idx + 1
        elif self.cues:
            start = float(self.cues[-1].end)
            end = start + 2.0
            at_idx = len(self.cues)
        else:
            start, end, at_idx = 0.0, 2.0, 0
        self._snapshot()
        self.cues = insert_cue(self.cues, at_idx, start, end, "")
        self._refresh_tree(select_idx=at_idx)
        self._text.focus_set()

    def do_delete(self):
        if not self._commit_details():
            return
        idx = self._selected_or_warn()
        if idx is None:
            return
        self._snapshot()
        self.cues = delete_cue(self.cues, idx)
        select_idx = None
        if self.cues:
            select_idx = min(idx, len(self.cues) - 1)
        self._refresh_tree(select_idx=select_idx)

    def _nudge(self, delta: float):
        if not self._commit_details():
            return
        idx = self._selected_or_warn()
        if idx is None:
            return
        self._snapshot()
        self.cues = shift_cues(self.cues, delta, only_idx=idx)
        self._refresh_tree(select_idx=idx)

    def _shift_all(self):
        try:
            delta = parse_shift_value(self.var_shift.get())
        except Exception:
            messagebox.showerror(self.t("title"), self.t("invalid_time"))
            return
        if not self._commit_details():
            return
        self._snapshot()
        self.cues = shift_cues(self.cues, delta)
        self._refresh_tree(select_idx=self._selected_idx)

    def do_find_replace(self):
        old = self.var_find.get()
        if not old:
            return
        if not self._commit_details():
            return
        new_cues, count = find_replace_cues(self.cues, old, self.var_replace.get())
        if not count:
            return
        self._snapshot()
        self.cues = new_cues
        self._refresh_tree(select_idx=self._selected_idx)

    # ------------------------------------------------------------ play / save
    def play_from_here(self):
        if self.media_path is None:
            messagebox.showinfo(self.t("title"), self.t("play_no_media"))
            return
        if not self._commit_details():
            return
        idx = self._selected_or_warn()
        if idx is None:
            return
        start = float(self.cues[idx].start)
        player = shutil.which("vlc") or shutil.which("mpv")
        if player is None:
            messagebox.showinfo(self.t("title"), self.t("play_no_player"))
            return
        try:
            if Path(player).name.lower().startswith("mpv"):
                subprocess.Popen([player, f"--start={start:.3f}", str(self.media_path)])
            else:  # vlc --start-time is in seconds
                subprocess.Popen([player, f"--start-time={start:.3f}", str(self.media_path)])
        except OSError:
            messagebox.showinfo(self.t("title"), self.t("play_no_player"))
            return
        self._playhead = start

    def _ask_save_path(self) -> Path | None:
        initial = self._current_path
        if initial is None and self.media_path is not None:
            initial = self.media_path.with_suffix(".srt")
        if initial is None:
            initial = Path("subtitles.srt")
        chosen = filedialog.asksaveasfilename(
            parent=self, title=self.t("save_as"), filetypes=_SAVE_FILETYPES,
            defaultextension=".srt", initialdir=str(initial.parent),
            initialfile=initial.name)
        return Path(chosen) if chosen else None

    def _save_to(self, path: Path) -> bool:
        try:
            if self.on_save is not None:
                self.on_save(clone_cues(self.cues), Path(path))
            else:
                save_cues_atomic(self.cues, path)
        except Exception as e:
            messagebox.showerror(self.t("title"), self.t("save_failed", err=e))
            return False
        self._current_path = Path(path)
        self._saved_cues = clone_cues(self.cues)
        self._update_title()
        return True

    def save(self) -> bool:
        if not self._commit_details():
            return False
        path = self._current_path or self._ask_save_path()
        if path is None:
            return False
        return self._save_to(Path(path))

    def save_as(self) -> bool:
        if not self._commit_details():
            return False
        path = self._ask_save_path()
        if path is None:
            return False
        return self._save_to(path)

    # ------------------------------------------------------------------ close
    def _on_close(self):
        self._commit_details()
        if self._is_dirty() and not messagebox.askyesno(
                self.t("title"), self.t("unsaved_changes")):
            return
        self.destroy()

    def close_editor(self):
        self._on_close()
