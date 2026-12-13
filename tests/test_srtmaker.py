"""Unit tests for SRTMaker GUI helpers, CLI helpers, i18n and settings.

Run from the project root with the project venv:
    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
No GPU, model download or display is required.
"""
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from string import Formatter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import audio_to_srt as cli  # noqa: E402
import srtmaker as gui  # noqa: E402


class TestBuildCommand(unittest.TestCase):
    def test_persian_preset(self):
        cmd = gui.build_command([Path("a.mp4")], *gui.PRESETS["Persian"], "", True)
        self.assertEqual(cmd[cmd.index("--language") + 1], "fa")
        self.assertEqual(cmd[cmd.index("--compute") + 1], "int8_float16")
        self.assertIn("Abol0pati/whisper-large-v3-turbo-persian-ct2", cmd)
        self.assertIn("--overwrite", cmd)
        self.assertNotIn("--output-dir", cmd)
        self.assertNotIn("--offline", cmd)

    def test_mixed_preset_and_offline(self):
        cmd = gui.build_command([Path("x.mp4")], *gui.PRESETS["Mixed languages"],
                                "out", False, offline=True)
        self.assertEqual(cmd[cmd.index("--language") + 1], "mixed")
        self.assertEqual(cmd[cmd.index("--output-dir") + 1], "out")
        self.assertIn("--offline", cmd)
        self.assertNotIn("--overwrite", cmd)

    def test_german_preset(self):
        cmd = gui.build_command([Path("x.wav")], *gui.PRESETS["German"], "", True)
        self.assertEqual(cmd[cmd.index("--language") + 1], "de")
        self.assertEqual(cmd[cmd.index("--model") + 1], "large-v3-turbo")

    def test_jobs_flag(self):
        cmd = gui.build_command([Path("x.wav")], *gui.PRESETS["German"], "", True, jobs=3)
        self.assertEqual(cmd[cmd.index("--jobs") + 1], "3")
        default_cmd = gui.build_command([Path("x.wav")], *gui.PRESETS["German"], "", True)
        self.assertNotIn("--jobs", default_cmd)

    def test_translate_diarize_flags(self):
        cmd = gui.build_command([Path("x.wav")], *gui.PRESETS["German"], "", True,
                                translate_to="en", diarize=True, data_dir="C:/data")
        self.assertEqual(cmd[cmd.index("--translate-to") + 1], "en")
        self.assertIn("--diarize", cmd)
        self.assertEqual(cmd[cmd.index("--data-dir") + 1], "C:/data")
        default_cmd = gui.build_command([Path("x.wav")], *gui.PRESETS["German"], "", True)
        self.assertNotIn("--translate-to", default_cmd)
        self.assertNotIn("--diarize", default_cmd)
        self.assertNotIn("--data-dir", default_cmd)

    def test_ass_json_formats_offered(self):
        self.assertIn("ass", gui.OUTPUT_FORMATS)
        self.assertIn("json", gui.OUTPUT_FORMATS)

    def test_parse_jobs_clamps(self):
        self.assertEqual(gui.parse_jobs("4"), 4)
        self.assertEqual(gui.parse_jobs(0), 1)
        self.assertEqual(gui.parse_jobs(999), 16)
        self.assertEqual(gui.parse_jobs("bogus"), 1)

    def test_audio_mode_flag(self):
        cmd = gui.build_command([Path("x.wav")], *gui.PRESETS["German"], "", True,
                                audio_mode="noisy")
        self.assertEqual(cmd[cmd.index("--audio-mode") + 1], "noisy")
        cmd = gui.build_command([Path("x.wav")], *gui.PRESETS["German"], "", True,
                                audio_mode="movie")
        self.assertEqual(cmd[cmd.index("--audio-mode") + 1], "movie")
        default_cmd = gui.build_command([Path("x.wav")], *gui.PRESETS["German"], "", True)
        self.assertNotIn("--audio-mode", default_cmd)


class TestParsers(unittest.TestCase):
    def test_timestamp(self):
        self.assertEqual(gui.line_timestamp_seconds("[01:02:03,500 --> 01:02:04,000] Hallo"), 3723.5)
        self.assertIsNone(gui.line_timestamp_seconds("Loading model ..."))

    def test_duration(self):
        self.assertEqual(
            gui.line_duration_seconds("Detected language: de (p=100%), duration: 7488.7s"), 7488.7)
        self.assertIsNone(gui.line_duration_seconds("no duration here"))


class TestCliHelpers(unittest.TestCase):
    def test_fmt_ts(self):
        self.assertEqual(cli.fmt_ts(3661.5), "01:01:01,500")
        self.assertEqual(cli.fmt_ts(0), "00:00:00,000")

    def test_write_cues_quiet(self):
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace as NS
        segs = [NS(start=0.0, end=1.0, text=" Hallo Welt. ", words=[])]
        out = io.StringIO()
        loud = io.StringIO()
        with redirect_stdout(loud):
            cli.write_cues(out, cli.cues_from_segments(segs), fmt="txt")
        self.assertIn("[00:00:00,000 -->", loud.getvalue())  # verbose default prints progress lines
        out2 = io.StringIO()
        quiet = io.StringIO()
        with redirect_stdout(quiet):
            cli.write_cues(out2, cli.cues_from_segments(segs), fmt="txt", verbose=False)
        self.assertEqual(quiet.getvalue(), "")
        self.assertEqual(out2.getvalue(), "Hallo Welt.\n")

    def test_enhance_audio_quiet_boosts_and_preserves_length(self):
        import numpy as np
        sr = 16000
        t = np.arange(sr) / sr
        quiet_sine = (0.01 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        out = cli.enhance_audio(quiet_sine, "quiet")
        self.assertEqual(len(out), len(quiet_sine))
        self.assertGreater(float(np.sqrt(np.mean(out ** 2))),
                           5 * float(np.sqrt(np.mean(quiet_sine ** 2))))
        self.assertLessEqual(float(np.max(np.abs(out))), 0.99)
        # none mode is untouched; empty input is safe in every mode
        self.assertTrue(np.array_equal(cli.enhance_audio(quiet_sine, "none"), quiet_sine))
        self.assertEqual(len(cli.enhance_audio(np.empty(0, dtype=np.float32), "noisy")), 0)
        # shorter than one 25 ms analysis frame must not crash
        tiny = (0.01 * np.sin(np.arange(100) * 0.1)).astype(np.float32)
        self.assertEqual(len(cli.enhance_audio(tiny, "quiet")), 100)

    def test_normalize_sparse_speech_uses_speech_not_noise_floor(self):
        import numpy as np
        rng = np.random.default_rng(1)
        sr = 16000
        audio = (0.001 * rng.standard_normal(60 * sr)).astype(np.float32)
        t = np.arange(2 * sr) / sr
        audio[-2 * sr:] += (0.01 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
        out = cli._normalize_level(audio)
        noise_rms = float(np.sqrt(np.mean(out[: 30 * sr] ** 2)))
        self.assertLess(noise_rms, 0.05)  # was 0.10 when gain keyed off the noise floor (p95)
        self.assertGreater(float(np.sqrt(np.mean(out[-2 * sr:] ** 2))), 0.1)

    def test_spectral_denoise_blocks_long_audio(self):
        import numpy as np
        rng = np.random.default_rng(5)
        sr = 16000
        audio = (0.03 * rng.standard_normal(45 * sr)).astype(np.float32)  # >30 s block size
        out = cli._spectral_denoise(audio)
        self.assertEqual(len(out), len(audio))
        self.assertTrue(np.all(np.isfinite(out)))

    def test_enhance_audio_noisy_improves_snr(self):
        import numpy as np
        rng = np.random.default_rng(7)
        sr = 16000
        # 1 s noise-only, then 1 s tone bursts over the same noise
        noise = (0.03 * rng.standard_normal(2 * sr)).astype(np.float32)
        t = np.arange(sr) / sr
        sig = noise.copy()
        sig[sr:] += (0.05 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)

        def snr_ratio(a):
            return (float(np.sqrt(np.mean(a[sr:] ** 2))) /
                    float(np.sqrt(np.mean(a[:sr] ** 2))))

        before = snr_ratio(sig)
        after = snr_ratio(cli.enhance_audio(sig, "noisy"))
        self.assertGreater(after, 1.3 * before, f"before={before:.2f} after={after:.2f}")

    def test_decoding_options(self):
        self.assertEqual(cli.decoding_options("none")["vad_parameters"],
                         {"min_silence_duration_ms": 500})
        self.assertEqual(cli.decoding_options("none")["extra"], {})
        self.assertLess(cli.decoding_options("quiet")["vad_parameters"]["threshold"], 0.5)
        self.assertEqual(cli.decoding_options("noisy")["no_speech_threshold"], 0.75)
        movie = cli.decoding_options("movie")
        self.assertEqual(movie["extra"], {"temperature": 0.0, "condition_on_previous_text": False})
        self.assertEqual(movie["vad_parameters"]["threshold"], 0.35)

    def test_movie_enhance_tames_loud_bursts_relative_to_dialogue(self):
        import numpy as np
        sr = 16000
        t = np.arange(20 * sr) / sr
        audio = (0.02 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)  # steady quiet "dialogue"
        burst = (0.8 * np.sin(2 * np.pi * 110 * t[: sr // 5])).astype(np.float32)
        for s in (2, 7, 12, 17):
            audio[s * sr: s * sr + sr // 5] = burst

        def ratio(a):
            burst_rms = float(np.sqrt(np.mean(a[2 * sr: 2 * sr + sr // 5] ** 2)))
            dialogue_rms = float(np.sqrt(np.mean(a[5 * sr: 6 * sr] ** 2)))
            return burst_rms / dialogue_rms

        before = ratio(audio)
        enhanced = cli.enhance_audio(audio, "movie")
        self.assertEqual(len(enhanced), len(audio))
        self.assertTrue(np.all(np.isfinite(enhanced)))
        self.assertLess(ratio(enhanced), 0.6 * before,
                        f"before={before:.1f} after={ratio(enhanced):.1f}")

    def test_chunk_ranges_grouping(self):
        S = lambda sec: int(sec * 16000)  # noqa: E731
        self.assertEqual(
            cli.chunk_ranges([(0, S(10)), (S(11), S(20)), (S(60), S(70))], S(80)),
            [(0, S(20)), (S(60), S(70))],
        )

    def test_chunk_ranges_long_split(self):
        S = lambda sec: int(sec * 16000)  # noqa: E731
        self.assertEqual(
            cli.chunk_ranges([(0, S(60))], S(60)),
            [(0, S(27)), (S(27), S(54)), (S(54), S(60))],
        )
        self.assertEqual(cli.chunk_ranges([], S(10)), [])


class TestLanguageProfiles(unittest.TestCase):
    def _seg(self, words, language=None):
        from types import SimpleNamespace as NS
        ws = [NS(start=s, end=e, word=w, probability=1.0) for s, e, w in words]
        return NS(start=words[0][0], end=words[-1][1], text=" ".join(w for _, _, w in words),
                  words=ws, language=language)

    def test_chinese_no_spaces_and_terminator_split(self):
        seg = self._seg([(0.0, 0.3, "你"), (0.3, 0.6, "好"), (0.6, 0.9, "世界"),
                         (0.9, 1.2, "。"), (1.3, 1.6, "再见"), (1.6, 1.9, "！")], "zh")
        cues = list(cli.cues_from_words([seg]))
        self.assertEqual([c[2] for c in cues], ["你好世界。", "再见！"])

    def test_german_regression(self):
        seg = self._seg([(0.0, 0.4, "Hallo"), (0.4, 0.9, "Welt.")], "de")
        self.assertEqual([c[2] for c in cli.cues_from_words([seg])], ["Hallo Welt."])

    def test_hindi_danda_terminates(self):
        seg = self._seg([(0.0, 0.5, "राम"), (0.5, 0.8, "आया।"),
                         (1.0, 1.5, "वह"), (1.5, 1.8, "गया।")], "hi")
        self.assertEqual(len(list(cli.cues_from_words([seg]))), 2)

    def test_mixed_language_change_flushes(self):
        zh = self._seg([(0.0, 0.3, "你好")], "zh")
        en = self._seg([(0.35, 0.6, "hello"), (0.6, 0.9, "world.")], "en")
        cues = list(cli.cues_from_words([zh, en]))
        self.assertEqual([c[2] for c in cues], ["你好", "hello world."])

    def test_normalize_code_aliases(self):
        from language_profiles import normalize_code
        self.assertEqual(normalize_code("zh-TW"), "zh")
        self.assertEqual(normalize_code("pt_BR"), "pt")
        self.assertEqual(normalize_code("EN-us"), "en")
        self.assertEqual(normalize_code("auto"), "auto")
        self.assertEqual(normalize_code("xx"), "xx")

    def test_count_weighted_scripts(self):
        from language_profiles import count_weighted, get_profile
        fa = get_profile("fa")
        self.assertEqual(count_weighted("می‌شود", fa), 5)  # ZWNJ counts 0
        hi = get_profile("hi")
        self.assertLess(count_weighted("नमस्ते", hi), len("नमस्ते"))  # marks skipped
        han = get_profile("zh")
        self.assertEqual(count_weighted("你好", han), 2.0)

    def test_languages_json_loaded(self):
        import language_profiles as lp
        self.assertGreaterEqual(len(lp.LANGUAGES), 100)
        self.assertEqual(lp.LANGUAGES["yue"]["native"], "廣東話")
        self.assertEqual(lp.get_profile("zh")["max_chars_per_line"], 16)
        self.assertEqual(lp.get_profile("xx-unknown")["max_chars_per_line"], 42)


class TestI18n(unittest.TestCase):
    def test_exactly_three_ui_languages(self):
        self.assertEqual(set(gui.UI_LANGUAGES), {"en", "de", "fa"})
        self.assertEqual(set(gui.STRINGS), {"en", "de", "fa"})

    def test_all_languages_have_all_keys(self):
        keys = set(gui.STRINGS["en"])
        for lang in ("de", "fa"):
            self.assertEqual(set(gui.STRINGS[lang]), keys, lang)
        for lang, strings in gui.STRINGS.items():
            for key, value in strings.items():
                self.assertTrue(value.strip(), f"{lang}:{key} is empty")

    def test_placeholders_match_across_languages(self):
        fmt = Formatter()
        for key, en_text in gui.STRINGS["en"].items():
            en_fields = {f for _, f, _, _ in fmt.parse(en_text) if f}
            for lang in ("de", "fa"):
                fields = {f for _, f, _, _ in fmt.parse(gui.STRINGS[lang][key]) if f}
                self.assertEqual(fields, en_fields, f"{lang}:{key} placeholders differ")

    def test_preset_labels_translated(self):
        for key in gui.PRESET_LABEL_KEY.values():
            for lang in gui.STRINGS:
                self.assertIn(key, gui.STRINGS[lang])


class TestPostProcessing(unittest.TestCase):
    def _wav_and_fake(self, td):
        import wave
        from types import SimpleNamespace as NS
        wav_path = Path(td) / "a.wav"
        with wave.open(str(wav_path), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes(b"\x00\x00" * 16000)

        class FakeModel:
            def transcribe(self, audio, **kw):
                seg = NS(start=0.0, end=1.0, text="Hello.", language="en",
                         words=[NS(start=0.0, end=1.0, word="Hello.", probability=1.0)])
                return [seg], NS(language="en", language_probability=1.0, duration=2.0)

        return wav_path, FakeModel()

    def test_diarize_missing_pack_keeps_cues(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            wav_path, model = self._wav_and_fake(td)
            out = Path(td) / "a.json"
            count = cli.transcribe_file(model, wav_path, out, "en", "words", "json", 1,
                                        verbose=False, diarize=True, data_dir=td)
            self.assertEqual(count, 1)
            cues = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(cues[0]["text"], "Hello.")
            self.assertIsNone(cues[0]["speaker"])

    def test_translate_missing_pack_keeps_cues(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            wav_path, model = self._wav_and_fake(td)
            out = Path(td) / "a.json"
            count = cli.transcribe_file(model, wav_path, out, "en", "words", "json", 1,
                                        verbose=False, translate_to="de", data_dir=td)
            self.assertEqual(count, 1)
            cues = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(cues[0]["text"], "Hello.")  # untranslated, not lost


class TestLanguagePicker(unittest.TestCase):
    def test_format_and_parse_roundtrip(self):
        for code in ("en", "de", "fa", "zh", "ja", "yue", "auto", "mixed"):
            self.assertEqual(gui.parse_language_selection(gui.format_language_option(code)), code)

    def test_parse_aliases_and_codes(self):
        self.assertEqual(gui.parse_language_selection("中文 · Chinese (zh)"), "zh")
        self.assertEqual(gui.parse_language_selection("zh-TW"), "zh")
        self.assertEqual(gui.parse_language_selection("pt_BR"), "pt")
        self.assertEqual(gui.parse_language_selection("fa"), "fa")
        self.assertEqual(gui.parse_language_selection(""), "")

    def test_options_cover_whisper_codes(self):
        options = gui.language_options()
        self.assertGreaterEqual(len(options), 100)
        self.assertIn("Auto-detect (auto)", options)

    def test_new_install_defaults_to_auto_detect(self):
        defaults = gui.default_settings()
        self.assertEqual(defaults["preset"], "Auto-detect")
        self.assertEqual(defaults["language"], "auto")

    def test_saved_german_preset_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "s.json"
            path.write_text('{"preset": "German", "language": "de"}', encoding="utf-8")
            loaded = gui.load_settings(path)
            self.assertEqual(loaded["preset"], "German")
            self.assertEqual(loaded["language"], "de")


class TestFrozenPaths(unittest.TestCase):
    def test_dev_settings_path_beside_script(self):
        self.assertFalse(getattr(sys, "frozen", False))
        self.assertEqual(gui.SETTINGS_PATH, gui.SCRIPT_DIR / "srtmaker_settings.json")

    def test_frozen_settings_path_in_localappdata(self):
        import os
        old = getattr(sys, "frozen", None)
        with tempfile.TemporaryDirectory() as td:
            try:
                sys.frozen = True  # type: ignore[attr-defined]
                with unittest.mock.patch.dict(os.environ, {"LOCALAPPDATA": td}):
                    path = gui._default_settings_path()
                self.assertEqual(path, Path(td) / "SRTMaker" / "srtmaker_settings.json")
            finally:
                if old is None:
                    del sys.frozen  # type: ignore[attr-defined]
                else:
                    sys.frozen = old  # type: ignore[attr-defined]

    def test_frozen_build_command_uses_backend_exe(self):
        fake_exe = Path("C:/SRTMaker/SRTMakerBackend.exe")
        with unittest.mock.patch.object(gui, "frozen_backend_exe", return_value=fake_exe):
            cmd = gui.build_command([Path("x.wav")], *gui.PRESETS["German"], "", True)
        self.assertEqual(cmd[0], str(fake_exe))
        self.assertNotIn("-u", cmd)
        self.assertFalse(any(c.endswith("audio_to_srt.py") for c in cmd))


class TestSettings(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "nested" / "dir" / "settings.json"  # parent must be created
            state = gui.default_settings()
            state.update({"ui_language": "fa", "preset": "Persian",
                          "model": "some/model", "overwrite": False,
                          "translate_to": "en", "diarize": True})
            gui.save_settings(state, path)
            loaded = gui.load_settings(path)
            self.assertEqual(loaded["ui_language"], "fa")
            self.assertEqual(loaded["preset"], "Persian")
            self.assertEqual(loaded["model"], "some/model")
            self.assertFalse(loaded["overwrite"])
            self.assertEqual(loaded["translate_to"], "en")
            self.assertTrue(loaded["diarize"])

    def test_missing_and_corrupt_file_gives_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "nope.json"
            self.assertEqual(gui.load_settings(missing)["ui_language"], "en")
            bad = Path(td) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            self.assertEqual(gui.load_settings(bad), gui.default_settings())

    def test_invalid_values_reset(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "settings.json"
            path.write_text('{"ui_language": "xx", "preset": "nope", "compute": "bogus", '
                            '"audio_mode": "bogus"}', encoding="utf-8")
            loaded = gui.load_settings(path)
            self.assertEqual(loaded["ui_language"], "en")
            self.assertEqual(loaded["preset"], "Auto-detect")
            self.assertEqual(loaded["compute"], "auto")
            self.assertEqual(loaded["audio_mode"], "none")


class TestSubtitleLoading(unittest.TestCase):
    """Editor hook helpers: parse-by-extension and edit button strings."""

    def test_edit_button_strings_in_all_languages(self):
        for lang in ("en", "de", "fa"):
            self.assertTrue(gui.STRINGS[lang]["edit_subtitles"].strip())
            self.assertIn("{err}", gui.STRINGS[lang]["edit_load_error"])

    def test_load_subtitle_cues_dispatch(self):
        import cues as cm

        with tempfile.TemporaryDirectory() as td:
            srt_path = Path(td) / "a.srt"
            srt_path.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\nHallo\n\n", encoding="utf-8")
            cues = gui.load_subtitle_cues(srt_path)
            self.assertEqual(cues, cm.parse_srt(srt_path.read_text(encoding="utf-8")))
            self.assertEqual(cues[0].text, "Hallo")

            vtt_path = Path(td) / "a.vtt"
            vtt_path.write_text(
                "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\n<v Alice>Hallo</v>\n\n",
                encoding="utf-8")
            vtt_cues = gui.load_subtitle_cues(vtt_path)
            self.assertEqual(vtt_cues[0].speaker, "Alice")


if __name__ == "__main__":
    unittest.main()
