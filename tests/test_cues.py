"""Headless tests for cues.py (parsers/serializers/ops) and the backend
write path in audio_to_srt.py. No display, GPU or model downloads.

Run: .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import audio_to_srt as cli  # noqa: E402
import cues as cm  # noqa: E402
import editor  # noqa: E402  (import only — no Tk widgets are created)


def seg(words, language=None, text=None):
    ws = [NS(start=s, end=e, word=w, probability=1.0) for s, e, w in words]
    return NS(start=words[0][0] if words else 0.0,
              end=words[-1][1] if words else 0.0,
              text=text if text is not None else " ".join(w for _, _, w in words),
              words=ws, language=language)


class TestSrtRoundTrip(unittest.TestCase):
    SAMPLE = (
        "1\n"
        "00:00:00,000 --> 00:00:01,500\n"
        "Hallo Welt.\n"
        "Zweite Zeile\n"
        "\n"
        "2\n"
        "00:00:02,000 --> 00:00:03,250\n"
        "سلام دنیا\n"
        "این یک آزمایش است\n"
        "\n"
    )

    def test_parse_multiline_and_persian(self):
        cues = cm.parse_srt(self.SAMPLE)
        self.assertEqual(len(cues), 2)
        self.assertEqual([c.id for c in cues], [1, 2])
        self.assertEqual(cues[0].text, "Hallo Welt.\nZweite Zeile")
        self.assertEqual(cues[0].start, 0.0)
        self.assertEqual(cues[0].end, 1.5)
        self.assertEqual(cues[1].text, "سلام دنیا\nاین یک آزمایش است")
        self.assertIsNone(cues[0].speaker)
        self.assertIsNone(cues[0].words)

    def test_round_trip_stable(self):
        once = cm.to_srt(cm.parse_srt(self.SAMPLE))
        self.assertEqual(once, self.SAMPLE)
        twice = cm.to_srt(cm.parse_srt(once))
        self.assertEqual(twice, once)
        self.assertEqual(cm.parse_srt(twice), cm.parse_srt(once))

    def test_tolerant_no_index_dot_millis_bom(self):
        cues = cm.parse_srt("\ufeff00:00:00.000 --> 00:00:01.000\nNo index\n\n")
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].text, "No index")
        self.assertEqual(cm.to_srt(cues),
                         "1\n00:00:00,000 --> 00:00:01,000\nNo index\n\n")

    def test_on_cue_callback(self):
        seen = []
        out = cm.to_srt(cm.parse_srt(self.SAMPLE),
                        on_cue=lambda s, e, t: seen.append((s, e, t)))
        self.assertEqual([s for s, _, _ in seen], [0.0, 2.0])
        self.assertEqual(seen[0][2], "Hallo Welt.\nZweite Zeile")
        self.assertIn("سلام دنیا", out)


class TestVtt(unittest.TestCase):
    SAMPLE = (
        "WEBVTT\n"
        "\n"
        "cue-1\n"
        "00:00:00.000 --> 00:00:01.500 position:50%\n"
        "<v Alice>Hallo &amp; Welt.</v>\n"
        "\n"
        "00:00:02.000 --> 00:00:03.000\n"
        "Mehrzeilig eins\n"
        "zwei &lt;tag&gt;\n"
        "\n"
    )

    def test_parse_voice_ids_settings_entities(self):
        cues = cm.parse_vtt(self.SAMPLE)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].speaker, "Alice")
        self.assertEqual(cues[0].text, "Hallo & Welt.")
        self.assertEqual((cues[0].start, cues[0].end), (0.0, 1.5))
        self.assertIsNone(cues[1].speaker)
        self.assertEqual(cues[1].text, "Mehrzeilig eins\nzwei <tag>")

    def test_mmss_timestamps_and_note_skip(self):
        text = ("WEBVTT\n\nNOTE this is a comment\n\n"
                "01:02.500 --> 01:04.000\nTiming kurz\n\n")
        cues = cm.parse_vtt(text)
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].start, 62.5)
        self.assertEqual(cues[0].end, 64.0)

    def test_to_vtt_voice_round_trip(self):
        cues = [cm.Cue(1, 0.0, 1.5, "Hallo Welt.\nZweite Zeile", speaker="Alice"),
                cm.Cue(2, 2.0, 3.0, "Ohne Sprecher", speaker=None)]
        out = cm.to_vtt(cues)
        self.assertTrue(out.startswith("WEBVTT\n\n"))
        self.assertIn("<v Alice>Hallo Welt.\nZweite Zeile</v>", out)
        back = cm.parse_vtt(out)
        self.assertEqual(back[0].speaker, "Alice")
        self.assertEqual(back[0].text, "Hallo Welt.\nZweite Zeile")
        self.assertIsNone(back[1].speaker)


class TestAss(unittest.TestCase):
    def _cues(self):
        return [
            cm.Cue(1, 0.0, 1.5, 'Hallo, {Welt} "Zitat"\nZweite Zeile', speaker="Alice"),
            cm.Cue(2, 2.0, 3.0, "Hi, Bob!", speaker="Bob"),
            cm.Cue(3, 3.0, 4.0, "Neutral", speaker=None),
        ]

    def test_header_styles_and_mapping(self):
        out = cm.to_ass(self._cues())
        self.assertIn("PlayResX: 384", out)
        self.assertIn("PlayResY: 288", out)
        self.assertIn("Style: Default,", out)
        self.assertIn("Style: Speaker1,", out)
        self.assertIn("Style: Speaker2,", out)
        style_lines = [ln for ln in out.splitlines() if ln.startswith("Style: Speaker")]
        self.assertEqual(len(style_lines), 2)
        colours = {ln.split(",")[3] for ln in style_lines}
        self.assertEqual(len(colours), 2)  # distinct per-speaker colours
        dialogues = [ln for ln in out.splitlines() if ln.startswith("Dialogue:")]
        self.assertIn(",Speaker1,Alice,", dialogues[0])
        self.assertIn(",Speaker2,Bob,", dialogues[1])
        self.assertIn(",Default,,", dialogues[2])

    def test_escaping_commas_braces_newlines(self):
        out = cm.to_ass(self._cues())
        self.assertIn(r'Hallo\, \{Welt\} "Zitat"\NZweite Zeile', out)
        self.assertIn(r"Hi\, Bob!", out)

    def test_parse_ass_round_trip(self):
        back = cm.parse_ass(cm.to_ass(self._cues()))
        self.assertEqual(back[0].text, 'Hallo, {Welt} "Zitat"\nZweite Zeile')
        self.assertEqual(back[0].speaker, "Alice")
        self.assertEqual(back[1].speaker, "Bob")
        self.assertIsNone(back[2].speaker)
        self.assertEqual((back[0].start, back[0].end), (0.0, 1.5))


class TestJsonAndTxt(unittest.TestCase):
    def test_json_shape_with_words(self):
        cue = cm.Cue(7, 0.0, 1.0, "Hallo Welt.", speaker="Alice", lang="de",
                     words=[(0.0, 0.4, "Hallo"), (0.4, 0.9, "Welt.")])
        plain = cm.Cue(8, 1.0, 2.0, "سلام دنیا", lang="fa")
        data = json.loads(cm.to_json([cue, plain]))
        self.assertEqual(data[0]["words"], [[0.0, 0.4, "Hallo"], [0.4, 0.9, "Welt."]])
        self.assertEqual(data[0]["speaker"], "Alice")
        self.assertEqual(data[0]["lang"], "de")
        self.assertIsNone(data[1]["speaker"])
        self.assertNotIn("words", data[1])
        self.assertIn("سلام دنیا", cm.to_json([plain]))  # ensure_ascii=False

    def test_json_parse_round_trip(self):
        cue = cm.Cue(3, 0.0, 1.0, "Hallo", lang="de",
                     words=[(0.0, 0.5, "Hallo")])
        back = cm.parse_json(cm.to_json([cue]))
        self.assertEqual(back[0].id, 1)
        self.assertEqual(back[0].lang, "de")
        self.assertEqual(back[0].words, [(0.0, 0.5, "Hallo")])

    def test_txt_modes(self):
        cues = [cm.Cue(1, 0.0, 1.0, "Hallo Welt", speaker="Alice"),
                cm.Cue(2, 2.0, 3.0, "Zweite  Zeile\nUmbruch")]
        self.assertEqual(cm.to_txt(cues), "Hallo Welt\nZweite Zeile Umbruch\n")
        self.assertEqual(
            cm.to_txt(cues, timestamps=True),
            "[00:00:00,000 --> 00:00:01,000] Hallo Welt\n"
            "[00:00:02,000 --> 00:00:03,000] Zweite Zeile Umbruch\n")
        self.assertEqual(cm.to_txt(cues, speakers=True),
                         "Alice: Hallo Welt\nZweite Zeile Umbruch\n")
        self.assertEqual(
            cm.to_txt(cues, timestamps=True, speakers=True),
            "[00:00:00,000 --> 00:00:01,000] Alice: Hallo Welt\n"
            "[00:00:02,000 --> 00:00:03,000] Zweite Zeile Umbruch\n")


class TestEditorOps(unittest.TestCase):
    def base(self):
        return [
            cm.Cue(10, 0.0, 2.0, "eins zwei drei vier", lang="de",
                   words=[(0.0, 0.5, "eins"), (0.5, 1.0, "zwei"),
                          (1.0, 1.5, "drei"), (1.5, 2.0, "vier")]),
            cm.Cue(20, 2.5, 3.5, "Hallo Welt.", speaker="Alice"),
        ]

    def test_split_with_words(self):
        cues = self.base()
        out = cm.split_cue(cues, 0, 1.0)
        self.assertEqual([c.id for c in out], [1, 2, 3])  # renumbered
        self.assertEqual(out[0].text, "eins zwei")
        self.assertEqual((out[0].start, out[0].end), (0.0, 1.0))
        self.assertEqual(out[0].words, [(0.0, 0.5, "eins"), (0.5, 1.0, "zwei")])
        self.assertEqual(out[1].text, "drei vier")
        self.assertEqual((out[1].start, out[1].end), (1.0, 2.0))
        self.assertEqual(out[1].lang, "de")
        self.assertEqual(len(cues), 2)  # pure: input untouched
        self.assertEqual(cues[0].id, 10)

    def test_split_by_characters_and_clamp(self):
        cues = [cm.Cue(5, 0.0, 3.0, "Hallo Welt zusammen")]
        out = cm.split_cue(cues, 0, 1.0)
        self.assertEqual(out[0].text, "Hallo")
        self.assertEqual(out[1].text, "Welt zusammen")
        clamped = cm.split_cue(cues, 0, 99.0)
        self.assertLess(clamped[1].start, clamped[1].end)
        self.assertEqual(clamped[1].end, 3.0)
        self.assertEqual(clamped[1].text, "zusammen")
        with self.assertRaises(IndexError):
            cm.split_cue(cues, 7, 1.0)

    def test_merge(self):
        cues = [cm.Cue(1, 0.0, 1.0, "Hallo", speaker="Alice",
                       words=[(0.0, 1.0, "Hallo")]),
                cm.Cue(2, 1.0, 2.5, "Welt.", speaker="Bob",
                       words=[(1.0, 2.5, "Welt.")]),
                cm.Cue(3, 3.0, 4.0, "Ende")]
        out = cm.merge_cues(cues, 0)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].text, "Hallo Welt.")
        self.assertEqual((out[0].start, out[0].end), (0.0, 2.5))
        self.assertEqual(out[0].speaker, "Alice")
        self.assertEqual(out[0].words, [(0.0, 1.0, "Hallo"), (1.0, 2.5, "Welt.")])
        self.assertEqual([c.id for c in out], [1, 2])
        with self.assertRaises(IndexError):
            cm.merge_cues(cues, 2)

    def test_shift_clamps_and_preserves_duration(self):
        cues = [cm.Cue(1, 0.05, 1.05, "a", words=[(0.05, 0.5, "a")]),
                cm.Cue(2, 2.0, 3.0, "b")]
        out = cm.shift_cues(cues, -0.5)
        self.assertEqual((out[0].start, out[0].end), (0.0, 1.0))
        self.assertEqual(out[0].words, [(0.0, 0.45, "a")])
        self.assertEqual((out[1].start, out[1].end), (1.5, 2.5))
        only = cm.shift_cues(cues, 1.0, only_idx=1)
        self.assertEqual((only[0].start, only[0].end), (0.05, 1.05))
        self.assertEqual((only[1].start, only[1].end), (3.0, 4.0))
        self.assertEqual((cues[0].start, cues[1].start), (0.05, 2.0))  # pure

    def test_insert_delete(self):
        cues = self.base()
        out = cm.insert_cue(cues, 99, 5.0, 6.0, "Neu")  # clamped to end
        self.assertEqual([c.text for c in out],
                         ["eins zwei drei vier", "Hallo Welt.", "Neu"])
        self.assertEqual([c.id for c in out], [1, 2, 3])
        out2 = cm.delete_cue(out, 0)
        self.assertEqual([c.text for c in out2], ["Hallo Welt.", "Neu"])
        self.assertEqual([c.id for c in out2], [1, 2])
        self.assertEqual(len(cues), 2)
        with self.assertRaises(IndexError):
            cm.delete_cue(cues, 9)

    def test_find_replace_pure_and_count(self):
        cues = [cm.Cue(4, 0.0, 1.0, "Hallo Welt. Hallo!"),
                cm.Cue(9, 1.0, 2.0, "Hallo")]
        new_cues, count = cm.find_replace_cues(cues, "Hallo", "Servus")
        self.assertEqual(count, 3)
        self.assertEqual(new_cues[0].text, "Servus Welt. Servus!")
        self.assertEqual(cues[0].text, "Hallo Welt. Hallo!")  # pure variant
        only, count1 = cm.find_replace_cues(cues, "Hallo", "Servus", only_idx=1)
        self.assertEqual(count1, 1)
        self.assertEqual(only[0].text, "Hallo Welt. Hallo!")

    def test_find_replace_mutating_returns_int(self):
        cues = [cm.Cue(7, 0.0, 1.0, "Hallo Welt"), cm.Cue(9, 1.0, 2.0, "Hallo")]
        count = cm.find_replace(cues, "Hallo", "Servus")
        self.assertEqual(count, 2)
        self.assertIsInstance(count, int)
        self.assertEqual(cues[0].text, "Servus Welt")
        self.assertEqual([c.id for c in cues], [1, 2])

    def test_undo_at_logic_level(self):
        cues = self.base()
        snapshot = cm.clone_cues(cues)
        edited = cm.split_cue(cues, 0, 1.0)
        edited = cm.shift_cues(edited, 0.25)
        self.assertNotEqual(edited, snapshot)
        restored = snapshot  # undo = swap the snapshot back in
        self.assertEqual(restored, cues)
        # Snapshots are independent copies (word lists included).
        snapshot[0].words.append((9.0, 9.5, "x"))
        self.assertEqual(len(cues[0].words), 4)

    def test_cps_values(self):
        from language_profiles import get_profile

        self.assertEqual(cm.cps(cm.Cue(1, 0.0, 1.0, "Hallo", lang="de")), 5.0)
        self.assertEqual(cm.cps(cm.Cue(1, 0.0, 2.0, "你好世界", lang="zh")), 2.0)
        self.assertEqual(cm.cps(cm.Cue(1, 0.0, 1.0, "می‌شود", lang="fa")), 5.0)
        self.assertEqual(cm.cps(cm.Cue(1, 0.0, 2.0, "abcd")), 2.0)
        override = cm.Cue(1, 0.0, 1.0, "你好", lang="en")
        self.assertEqual(cm.cps(override, get_profile("zh")), 2.0)
        self.assertEqual(cm.cps(cm.Cue(1, 1.0, 1.0, "abcd")), 0.0)


class TestBackendGolden(unittest.TestCase):
    """Legacy (pre-refactor) byte formats for write_cues/write_word_cues."""

    TUPLES = [(0.0, 1.5, "Hallo Welt."), (2.0, 3.0, "Zweite  Zeile\nmit Umbruch")]

    def test_write_cues_srt_golden_and_stdout(self):
        out, loud = io.StringIO(), io.StringIO()
        with redirect_stdout(loud):
            n = cli.write_cues(out, self.TUPLES, fmt="srt")
        self.assertEqual(n, 2)
        self.assertEqual(
            out.getvalue(),
            "1\n00:00:00,000 --> 00:00:01,500\nHallo Welt.\n\n"
            "2\n00:00:02,000 --> 00:00:03,000\nZweite  Zeile\nmit Umbruch\n\n")
        self.assertEqual(
            loud.getvalue(),
            "[00:00:00,000 --> 00:00:01,500] Hallo Welt.\n"
            "[00:00:02,000 --> 00:00:03,000] Zweite  Zeile\nmit Umbruch\n")

    def test_write_cues_vtt_txt_golden(self):
        out, loud = io.StringIO(), io.StringIO()
        with redirect_stdout(loud):
            n = cli.write_cues(out, self.TUPLES, fmt="vtt")
        self.assertEqual(n, 2)
        self.assertEqual(
            out.getvalue(),
            "WEBVTT\n\n"
            "00:00:00.000 --> 00:00:01.500\nHallo Welt.\n\n"
            "00:00:02.000 --> 00:00:03.000\nZweite Zeile mit Umbruch\n\n")
        self.assertEqual(
            loud.getvalue(),
            "[00:00:00,000 --> 00:00:01,500] Hallo Welt.\n"
            "[00:00:02,000 --> 00:00:03,000] Zweite Zeile mit Umbruch\n")

        out2, quiet = io.StringIO(), io.StringIO()
        with redirect_stdout(quiet):
            n2 = cli.write_cues(out2, self.TUPLES, fmt="txt", verbose=False)
        self.assertEqual(n2, 2)
        self.assertEqual(quiet.getvalue(), "")
        self.assertEqual(out2.getvalue(), "Hallo Welt.\nZweite Zeile mit Umbruch\n")

    def test_write_cues_quiet_and_unknown_format(self):
        out = io.StringIO()
        with redirect_stdout(io.StringIO()):
            n = cli.write_cues(out, [(0.0, 1.0, "  Hallo  ")], fmt="bogus")
        self.assertEqual(n, 1)  # unknown formats fall back to srt (legacy)
        self.assertEqual(out.getvalue(),
                         "1\n00:00:00,000 --> 00:00:01,000\nHallo\n\n")

    def test_word_path_golden_srt_vtt_json(self):
        segments = [seg([(0.0, 0.4, "Hallo"), (0.4, 0.9, "Welt.")], "de")]

        out, loud = io.StringIO(), io.StringIO()
        with redirect_stdout(loud):
            n = cli.write_word_cues(out, segments, fmt="srt")
        self.assertEqual(n, 1)
        self.assertEqual(out.getvalue(),
                         "1\n00:00:00,000 --> 00:00:01,020\nHallo Welt.\n\n")
        self.assertEqual(loud.getvalue(),
                         "[00:00:00,000 --> 00:00:01,020] Hallo Welt.\n")

        out_vtt = io.StringIO()
        cli.write_word_cues(out_vtt, segments, fmt="vtt", verbose=False)
        self.assertEqual(out_vtt.getvalue(),
                         "WEBVTT\n\n00:00:00.000 --> 00:00:01.020\nHallo Welt.\n\n")

        out_json = io.StringIO()
        cli.write_word_cues(out_json, segments, fmt="json", verbose=False)
        row = json.loads(out_json.getvalue())[0]
        self.assertEqual(row["text"], "Hallo Welt.")
        self.assertEqual(row["lang"], "de")
        self.assertIsNone(row["speaker"])
        self.assertEqual(row["words"], [[0.0, 0.4, "Hallo"], [0.4, 0.9, "Welt."]])

    def test_word_path_ass_stdout_lines(self):
        segments = [seg([(0.0, 0.4, "Hallo"), (0.4, 0.9, "Welt.")], "de")]
        out, loud = io.StringIO(), io.StringIO()
        with redirect_stdout(loud):
            n = cli.write_word_cues(out, segments, fmt="ass")
        self.assertEqual(n, 1)
        self.assertIn("Dialogue: 0,0:00:00.00,0:00:01.02,Default,,0,0,0,,Hallo Welt.",
                      out.getvalue())
        self.assertEqual(loud.getvalue(),
                         "[00:00:00,000 --> 00:00:01,020] Hallo Welt.\n")

    def test_segment_path_and_public_helpers_unchanged(self):
        segments = [NS(start=0.0, end=1.0, text=" Hallo Welt. ", words=[])]
        self.assertEqual(list(cli.cues_from_segments(segments)),
                         [(0.0, 1.0, "Hallo Welt.")])
        out = io.StringIO()
        with redirect_stdout(io.StringIO()):
            n = cli.write_srt(segments, out, fmt="txt")
        self.assertEqual(n, 1)
        self.assertEqual(out.getvalue(), "Hallo Welt.\n")
        word_seg = [seg([(0.0, 0.4, "Hallo"), (0.4, 0.9, "Welt.")], "de")]
        self.assertEqual(list(cli.cues_from_words(word_seg)),
                         [(0.0, 0.9, "Hallo Welt.")])
        self.assertEqual(list(cli.adjusted_word_cues(word_seg)),
                         [(0.0, 1.02, "Hallo Welt.")])


class TestEditorModuleSmoke(unittest.TestCase):
    def test_imports_and_string_parity_no_gui(self):
        self.assertEqual(set(editor.EDITOR_STRINGS), {"en", "de", "fa"})
        keys = set(editor.EDITOR_STRINGS["en"])
        self.assertLessEqual(len(keys), 35)
        for lang in ("de", "fa"):
            self.assertEqual(set(editor.EDITOR_STRINGS[lang]), keys, lang)
        self.assertEqual(editor.parse_shift_value("250ms"), 0.25)
        self.assertEqual(editor.parse_shift_value("-100ms"), -0.1)
        self.assertEqual(editor.parse_shift_value("+0:01.500"), 1.5)
        with self.assertRaises(ValueError):
            editor.parse_shift_value("bogus")

    def test_serialize_for_path_dispatch(self):
        cues = [cm.Cue(1, 0.0, 1.0, "Hallo")]
        self.assertTrue(editor.serialize_cues_for_path(cues, "x.srt").startswith("1\n"))
        self.assertTrue(editor.serialize_cues_for_path(cues, "x.vtt").startswith("WEBVTT"))
        self.assertIn("Dialogue:", editor.serialize_cues_for_path(cues, "x.ass"))
        self.assertEqual(editor.serialize_cues_for_path(cues, "x.txt"), "Hallo\n")
        self.assertEqual(json.loads(editor.serialize_cues_for_path(cues, "x.json"))[0]["text"],
                         "Hallo")
        self.assertTrue(editor.serialize_cues_for_path(cues, "x.??").startswith("1\n"))


if __name__ == "__main__":
    unittest.main()
