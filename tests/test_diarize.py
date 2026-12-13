"""Tests for diarize.py: pure speaker assignment + pack management.

No network and no sherpa_onnx are required.  Run from the project root:
    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import io
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import diarize  # noqa: E402


def cue(i=1, start=0.0, end=2.0, text="hello world", words=None,
        speaker=None, lang="de"):
    return NS(id=i, start=start, end=end, text=text, speaker=speaker,
              lang=lang, words=words)


class TestAssignSpeakers(unittest.TestCase):
    def test_no_turns_keeps_speaker_none_and_renumbers(self):
        out = diarize.assign_speakers([cue(7, 0, 2, "hello world")], [])
        self.assertEqual(len(out), 1)
        self.assertIsNone(out[0].speaker)
        self.assertEqual(out[0].text, "hello world")
        self.assertEqual(out[0].id, 1)  # sequential new ids

    def test_turns_none_same(self):
        out = diarize.assign_speakers([cue(3, 0, 2, "hi")], None)
        self.assertEqual([(c.speaker, c.text) for c in out], [(None, "hi")])

    def test_empty_cues(self):
        self.assertEqual(diarize.assign_speakers([], [diarize.Turn(0, 1, 0)]), [])
        self.assertEqual(diarize.assign_speakers(None, [diarize.Turn(0, 1, 0)]), [])

    def test_fully_inside_one_turn_1_based_label(self):
        out = diarize.assign_speakers(
            [cue(1, 2, 4, "inside")],
            [diarize.Turn(0, 10, 0)])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].speaker, "Speaker 1")
        self.assertEqual((out[0].start, out[0].end), (2.0, 4.0))
        self.assertEqual(out[0].text, "inside")

    def test_second_speaker_label(self):
        out = diarize.assign_speakers(
            [cue(1, 2, 4, "inside")],
            [diarize.Turn(0, 10, 1)])
        self.assertEqual(out[0].speaker, "Speaker 2")

    def test_no_overlapping_turn_keeps_none(self):
        out = diarize.assign_speakers(
            [cue(1, 20, 22, "far away")],
            [diarize.Turn(0, 10, 0)])
        self.assertEqual(len(out), 1)
        self.assertIsNone(out[0].speaker)

    def test_turn_exactly_at_cue_edges_no_split(self):
        # Turn covering exactly the cue: full assignment, no split.
        out = diarize.assign_speakers(
            [cue(1, 0, 5, "hello world")],
            [diarize.Turn(0, 5, 0)])
        self.assertEqual([(c.start, c.end, c.speaker) for c in out],
                         [(0.0, 5.0, "Speaker 1")])
        # Turn starting exactly at cue end: zero overlap, not assigned.
        out = diarize.assign_speakers(
            [cue(1, 0, 5, "hello world")],
            [diarize.Turn(5, 9, 3)])
        self.assertEqual(len(out), 1)
        self.assertIsNone(out[0].speaker)
        # Turn ending exactly at cue start: same.
        out = diarize.assign_speakers(
            [cue(1, 5, 9, "hello world")],
            [diarize.Turn(0, 5, 0)])
        self.assertIsNone(out[0].speaker)

    def test_three_speakers_in_one_long_cue(self):
        out = diarize.assign_speakers(
            [cue(1, 0, 9, "aaaa bbbb cccc dddd eeee ffff")],
            [diarize.Turn(0, 3, 0), diarize.Turn(3, 6, 1),
             diarize.Turn(6, 9, 2)])
        self.assertEqual([c.speaker for c in out],
                         ["Speaker 1", "Speaker 2", "Speaker 3"])
        self.assertEqual([(c.start, c.end) for c in out],
                         [(0.0, 3.0), (3.0, 6.0), (6.0, 9.0)])
        joined = " ".join(c.text for c in out)
        self.assertEqual(joined, "aaaa bbbb cccc dddd eeee ffff")

    def test_overlapping_turns_choose_max_overlap(self):
        # Turns overlap each other on [4, 6]; the middle fragment is
        # equally overlapped, so the later-starting (more specific)
        # turn wins there; the sides belong to the single covering turn.
        out = diarize.assign_speakers(
            [cue(1, 0, 10, "0123456789")],
            [diarize.Turn(0, 6, 0), diarize.Turn(4, 10, 1)])
        self.assertEqual([(c.start, c.end, c.speaker) for c in out],
                         [(0.0, 4.0, "Speaker 1"), (4.0, 10.0, "Speaker 2")])
        self.assertEqual("".join(c.text for c in out), "0123456789")

    def test_word_time_split_boundary_inside_word(self):
        # Boundary 1.5 falls inside the word 'world' (1..2); the split is
        # proportional, so some of 'world' lands on each side.
        c = cue(9, 0, 2, "你好 world",
                words=[(0, 1, "你好"), (1, 2, "world")])
        out = diarize.assign_speakers(
            [c], [diarize.Turn(0, 1.5, 0), diarize.Turn(1.5, 2, 1)])
        self.assertEqual(len(out), 2)
        self.assertEqual([(o.start, o.end) for o in out],
                         [(0.0, 1.5), (1.5, 2.0)])
        self.assertEqual([o.speaker for o in out], ["Speaker 1", "Speaker 2"])
        # Text properties (exact split of 'world' is proportional/time-based):
        self.assertTrue(out[0].text.startswith("你好"))
        self.assertTrue(out[0].text.endswith("wo"))
        self.assertEqual(out[1].text, "rld")
        self.assertIn("world", out[0].text + out[1].text)
        self.assertEqual([o.id for o in out], [1, 2])
        self.assertEqual([o.lang for o in out], ["de", "de"])  # attrs preserved

    def test_word_gap_boundary_splits_between_words(self):
        c = cue(1, 0, 4, "hello brave world",
                words=[NS(start=0, end=1, word="hello"),
                       NS(start=2, end=3, word="brave"),
                       NS(start=3, end=4, word="world")])
        out = diarize.assign_speakers(
            [c], [diarize.Turn(0, 1.5, 0), diarize.Turn(1.5, 4, 1)])
        self.assertEqual([o.text for o in out], ["hello", "brave world"])
        self.assertEqual([o.speaker for o in out], ["Speaker 1", "Speaker 2"])
        self.assertEqual([(o.start, o.end) for o in out], [(0.0, 1.5), (1.5, 4.0)])

    def test_dict_words_supported(self):
        c = cue(1, 0, 2, "hello world",
                words=[{"start": 0, "end": 1, "word": "hello"},
                       {"start": 1, "end": 2, "word": "world"}])
        out = diarize.assign_speakers(
            [c], [diarize.Turn(0, 1, 0), diarize.Turn(1, 2, 1)])
        self.assertEqual([o.text for o in out], ["hello", "world"])
        self.assertEqual([o.speaker for o in out], ["Speaker 1", "Speaker 2"])

    def test_never_merges_across_cues(self):
        cues = [cue(1, 0, 2, "first part"), cue(2, 2, 4, "second part")]
        out = diarize.assign_speakers(cues, [diarize.Turn(0, 4, 0)])
        self.assertEqual(len(out), 2)
        self.assertEqual([o.text for o in out], ["first part", "second part"])
        self.assertEqual([o.speaker for o in out], ["Speaker 1", "Speaker 1"])

    def test_gap_between_turns_inside_cue_gets_none_piece(self):
        out = diarize.assign_speakers(
            [cue(1, 0, 6, "aaaa bbbb cccc")],
            [diarize.Turn(0, 2, 0), diarize.Turn(4, 6, 1)])
        speakers = [o.speaker for o in out]
        self.assertEqual(speakers[0], "Speaker 1")
        self.assertEqual(speakers[-1], "Speaker 2")
        # Middle (silence-gap) text is preserved, unattributed.
        self.assertIn("bbbb", " ".join(o.text for o in out))

    def test_inputs_not_mutated(self):
        c = cue(9, 0, 2, "hello world")
        diarize.assign_speakers([c], [diarize.Turn(0, 1, 0)])
        self.assertEqual((c.id, c.start, c.end, c.speaker), (9, 0.0, 2.0, None))

    def test_turns_may_be_tuples_and_dicts(self):
        out = diarize.assign_speakers(
            [cue(1, 0, 4, "hello brave new world")],
            [(0, 2, 0), {"start": 2, "end": 4, "speaker": 1}])
        self.assertEqual([o.speaker for o in out], ["Speaker 1", "Speaker 2"])


class TestLazyImport(unittest.TestCase):
    def test_module_imports_without_sherpa_onnx(self):
        # The invariant is structural: module-level imports are stdlib
        # only, so 'import diarize' cannot pull in sherpa_onnx/numpy.
        self.assertNotIn("sherpa_onnx", sys.modules)
        src = Path(diarize.__file__).read_text(encoding="utf-8")
        top = src.split("\n\n", 1)[0] + "\n" + "\n".join(
            line for line in src.splitlines()[:60]
            if line.startswith(("import ", "from ")))
        self.assertNotIn("sherpa_onnx", top)
        self.assertNotIn("import numpy", top)

    def test_assign_works_without_numpy_or_sherpa(self):
        # No numpy array is involved above; just ensure the public API
        # exists and is importable in this environment.
        for name in ("Turn", "assign_speakers", "diarize_audio",
                     "diarize_file", "download_pack", "pack_ready",
                     "DiarizationUnavailable", "PACK_MODELS"):
            self.assertTrue(hasattr(diarize, name), name)


class TestPack(unittest.TestCase):
    def _write_sized(self, path: Path, size: int):
        with path.open("wb") as f:
            f.truncate(size)

    def test_pack_ready_false_then_true(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            self.assertFalse(diarize.pack_ready(dest))
            self.assertEqual(len(diarize.missing_pack_files(dest)), 2)
            for spec in diarize.PACK_MODELS:
                self._write_sized(dest / spec["filename"], spec["size_bytes"])
            self.assertTrue(diarize.pack_ready(dest))
            self.assertEqual(diarize.missing_pack_files(dest), [])

    def test_pack_ready_wrong_size_is_not_ready(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            for spec in diarize.PACK_MODELS:
                self._write_sized(dest / spec["filename"], spec["size_bytes"] - 1)
            self.assertFalse(diarize.pack_ready(dest))

    def test_pack_paths_roles(self):
        with tempfile.TemporaryDirectory() as td:
            paths = diarize.pack_paths(td)
            self.assertEqual(set(paths), {"segmentation", "embedding"})
            for p in paths.values():
                self.assertEqual(p.parent, Path(td))

    def test_pack_models_spec_shape(self):
        self.assertEqual(len(diarize.PACK_MODELS), 2)
        roles = {m["role"] for m in diarize.PACK_MODELS}
        self.assertEqual(roles, {"segmentation", "embedding"})
        for m in diarize.PACK_MODELS:
            self.assertTrue(m["url"].startswith("https://huggingface.co/"))
            self.assertGreater(m["size_bytes"], 0)
            self.assertIn(m["license"], ("MIT", "Apache-2.0"))
            self.assertTrue(m["filename"].endswith(".onnx"))


class _FakeResponse:
    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestDownloadPack(unittest.TestCase):
    def test_streams_part_then_atomic_rename_and_reports(self):
        payloads = {0: b"seg" * 100, 1: b"emb" * 100}
        calls = []

        def fake_urlopen(req, timeout=None):
            url = req.full_url
            idx = 0 if "segmentation" in url else 1
            calls.append(url)
            return _FakeResponse(payloads[idx])

        orig_specs = [dict(m) for m in diarize.PACK_MODELS]
        try:
            # Shrink expectations to the fake payload sizes/hashes.
            import hashlib
            for m, p in zip(diarize.PACK_MODELS, payloads.values()):
                m["size_bytes"] = len(p)
                m["sha256"] = hashlib.sha256(p).hexdigest()
            orig = diarize.urllib.request.urlopen
            diarize.urllib.request.urlopen = fake_urlopen
            try:
                with tempfile.TemporaryDirectory() as td:
                    seen = []
                    info = diarize.download_pack(
                        td, progress_cb=lambda f, d, t: seen.append((f, d, t)))
                    self.assertTrue(diarize.pack_ready(td))
                    self.assertEqual(info["total_bytes"],
                                     len(payloads[0]) + len(payloads[1]))
                    # No .part files left behind.
                    self.assertEqual(list(Path(td).glob("*.part")), [])
                    self.assertTrue(seen)  # progress reported
                    seg = Path(td) / diarize.SEGMENTATION_FILENAME
                    self.assertEqual(seg.read_bytes(), payloads[0])
                    # Second call skips already-correct files.
                    calls.clear()
                    diarize.download_pack(td)
                    self.assertEqual(calls, [])
            finally:
                diarize.urllib.request.urlopen = orig
        finally:
            for m, o in zip(diarize.PACK_MODELS, orig_specs):
                m.update(o)

    def test_network_failure_raises_unavailable_and_no_final_file(self):
        def boom(req, timeout=None):
            raise urllib.error.URLError("no network")

        orig = diarize.urllib.request.urlopen
        diarize.urllib.request.urlopen = boom
        try:
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(diarize.DiarizationUnavailable):
                    diarize.download_pack(td)
                self.assertFalse(diarize.pack_ready(td))
                self.assertEqual(list(Path(td).iterdir()), [])
        finally:
            diarize.urllib.request.urlopen = orig


class TestDiarizeAudioUnavailable(unittest.TestCase):
    def test_missing_model_files_raise(self):
        import numpy as np
        audio = np.zeros(16000, dtype=np.float32)
        with self.assertRaises(diarize.DiarizationUnavailable) as cm:
            diarize.diarize_audio(
                audio, segmentation_model="/nonexistent/seg.onnx",
                embedding_model="/nonexistent/emb.onnx")
        self.assertIn("missing", str(cm.exception).lower())

    def test_wrong_sample_rate(self):
        import numpy as np
        with self.assertRaises(ValueError):
            diarize.diarize_audio(np.zeros(100, dtype=np.float32), sr=44100,
                                  segmentation_model="/x.onnx",
                                  embedding_model="/y.onnx")

    def test_diarize_file_uses_decoder_and_pack_paths(self):
        fake_audio = object()
        seen = {}

        def fake_decode(path):
            seen["decoded"] = path
            return fake_audio

        fake_module = NS(decode_audio_16k=fake_decode)
        orig_diarize_audio = diarize.diarize_audio

        def fake_diarize_audio(audio, **kw):
            seen["audio"] = audio
            seen["kw"] = kw
            return [diarize.Turn(0.0, 1.0, 0)]

        had = "audio_to_srt" in sys.modules
        old = sys.modules.get("audio_to_srt")
        sys.modules["audio_to_srt"] = fake_module
        diarize.diarize_audio = fake_diarize_audio
        try:
            with tempfile.TemporaryDirectory() as td:
                turns = diarize.diarize_file("clip.mp4", td)
                self.assertEqual(turns, [diarize.Turn(0.0, 1.0, 0)])
                self.assertIs(seen["audio"], fake_audio)
                paths = diarize.pack_paths(td)
                self.assertEqual(seen["kw"]["segmentation_model"],
                                 paths["segmentation"])
                self.assertEqual(seen["kw"]["embedding_model"],
                                 paths["embedding"])
        finally:
            diarize.diarize_audio = orig_diarize_audio
            if had:
                sys.modules["audio_to_srt"] = old
            else:
                sys.modules.pop("audio_to_srt", None)


if __name__ == "__main__":
    unittest.main()
