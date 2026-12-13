"""Offline unit tests for packs.py (no network, no real models).

Run from the project root with the project venv:
    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import hashlib
import io
import json
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import packs  # noqa: E402


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------

class FakeTranslator:
    """String-batch translator: exact-match map, optional transform fn."""

    def __init__(self, mapping=None, transform=None):
        self.mapping = dict(mapping or {})
        self.transform = transform
        self.batches = []

    def translate_batch(self, texts):
        texts = list(texts)
        self.batches.append(texts)
        if self.transform is not None:
            return [self.transform(t) for t in texts]
        return [self.mapping.get(t, t) for t in texts]


class FakeFactory:
    """translator_factory(src, tgt, pack_dir) recording every construction."""

    def __init__(self, by_pair=None, transform_by_pair=None):
        self.by_pair = {k: dict(v) for k, v in (by_pair or {}).items()}
        self.transform_by_pair = dict(transform_by_pair or {})
        self.calls = []

    def __call__(self, src, tgt, pack_dir):
        self.calls.append((src, tgt, pack_dir))
        return FakeTranslator(
            self.by_pair.get((src, tgt)),
            self.transform_by_pair.get((src, tgt)),
        )


def install_dummy_pack(dest_dir, src, tgt):
    """Create a minimal installed pack dir that list/route logic accepts."""
    pack_dir = Path(dest_dir) / f"{src}_{tgt}"
    (pack_dir / "model").mkdir(parents=True, exist_ok=True)
    (pack_dir / "model" / "model.bin").write_bytes(b"fake-model")
    (pack_dir / "sentencepiece.model").write_bytes(b"fake-spm")
    (pack_dir / "metadata.json").write_text(json.dumps({
        "package_version": "1.0",
        "argos_version": "1.9.0",
        "from_code": src,
        "from_name": src,
        "to_code": tgt,
        "to_name": tgt,
        "links": [f"https://example.test/translate-{src}_{tgt}.argosmodel"],
        "code": f"translate-{src}_{tgt}",
    }), encoding="utf-8")
    return pack_dir


def make_zip_bytes(src="de", tgt="en"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.json", json.dumps({
            "package_version": "1.3",
            "argos_version": "1.9.0",
            "from_code": src, "from_name": src.upper(),
            "to_code": tgt, "to_name": tgt.upper(),
            "links": [], "code": f"translate-{src}_{tgt}",
        }))
        zf.writestr("model/model.bin", b"fake-model-bytes")
        zf.writestr("model/config.json", "{}")
        zf.writestr("sentencepiece.model", b"fake-spm-bytes")
        zf.writestr("README.md", "fake pack")
    return buf.getvalue()


class FakeResponse:
    def __init__(self, data: bytes):
        self._io = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}

    def read(self, n=-1):
        return self._io.read(n)

    def close(self):
        self._io.close()


def opener_returning(data: bytes, seen=None):
    def _opener(request_or_url, timeout=None):
        if seen is not None:
            seen.append(getattr(request_or_url, "full_url", request_or_url))
        return FakeResponse(data)
    return _opener


INDEX_ENTRIES = [
    {"package_version": "1.3", "argos_version": "1.9.0", "from_code": "de",
     "from_name": "German", "to_code": "en", "to_name": "English",
     "links": ["https://argos-net.com/v1/translate-de_en-1_3.argosmodel"],
     "code": "translate-de_en"},
    {"package_version": "1.3", "argos_version": "1.9.0", "from_code": "en",
     "from_name": "English", "to_code": "de", "to_name": "German",
     "links": ["https://argos-net.com/v1/translate-en_de-1_3.argosmodel"],
     "code": "translate-en_de"},
    {"package_version": "1.5", "argos_version": "1.5", "from_code": "fa",
     "from_name": "Persian", "to_code": "en", "to_name": "English",
     "links": ["https://argos-net.com/v1/translate-fa_en-1_5.argosmodel",
               "ipfs://QmFake"],
     "code": "translate-fa_en"},
    {"package_version": "1.0", "argos_version": "1.0", "from_code": "en",
     "from_name": "English", "to_code": "es", "to_name": "Spanish",
     "links": ["https://argos-net.com/v1/translate-en_es-1_0.argosmodel"],
     "code": "translate-en_es"},
]


class PacksTestCase(unittest.TestCase):
    def setUp(self):
        packs.clear_translator_cache()

    def tearDown(self):
        packs.clear_translator_cache()


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

class TestIndex(PacksTestCase):
    def test_parse_index_fields_absent_in_upstream(self):
        infos = packs.parse_index(INDEX_ENTRIES)
        de_en = [p for p in infos if (p.src, p.tgt) == ("de", "en")][0]
        self.assertEqual(de_en.name, "translate-de_en")
        self.assertEqual(de_en.version, "1.3")
        self.assertEqual(de_en.download_url,
                         "https://argos-net.com/v1/translate-de_en-1_3.argosmodel")
        # Current upstream index publishes no size/license/checksum.
        self.assertIsNone(de_en.size_bytes)
        self.assertIsNone(de_en.license)
        self.assertIsNone(de_en.checksum_sha256)

    def test_parse_index_uses_fields_when_present(self):
        entry = dict(INDEX_ENTRIES[0])
        entry.update({"size_bytes": 12345, "license": "CC-BY-4.0",
                      "sha256": "AB" * 32})
        info = packs.parse_index([entry])[0]
        self.assertEqual(info.size_bytes, 12345)
        self.assertEqual(info.license, "CC-BY-4.0")
        self.assertEqual(info.checksum_sha256, "ab" * 32)

    def test_find_pack_direct(self):
        info = packs.find_pack("de", "en", index=INDEX_ENTRIES)
        self.assertIsInstance(info, packs.PackInfo)
        self.assertEqual((info.src, info.tgt), ("de", "en"))

    def test_find_pack_pivot_via_english_returns_two(self):
        result = packs.find_pack("fa", "es", index=INDEX_ENTRIES)
        self.assertIsInstance(result, list)
        self.assertEqual([(p.src, p.tgt) for p in result],
                         [("fa", "en"), ("en", "es")])
        # find_packs always returns a list.
        self.assertEqual(len(packs.find_packs("fa", "es", index=INDEX_ENTRIES)), 2)
        self.assertEqual(len(packs.find_packs("de", "en", index=INDEX_ENTRIES)), 1)

    def test_find_pack_missing_raises_clear_error(self):
        with self.assertRaises(packs.PackNotFoundError) as ctx:
            packs.find_pack("de", "xx", index=INDEX_ENTRIES)
        self.assertIn("de->xx", str(ctx.exception))

    def test_find_pack_same_language_is_none(self):
        self.assertIsNone(packs.find_pack("en", "en", index=INDEX_ENTRIES))
        self.assertEqual(packs.find_packs("en", "EN", index=INDEX_ENTRIES), [])

    def test_fetch_index_with_fake_opener(self):
        seen = []
        opener = opener_returning(json.dumps(INDEX_ENTRIES).encode(), seen)
        infos = packs.fetch_index(opener=opener, timeout=7)
        self.assertEqual(len(infos), 4)
        self.assertEqual(seen, [packs.INDEX_URL])

    def test_fetch_index_file_url(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "index.json"
            path.write_text(json.dumps(INDEX_ENTRIES), encoding="utf-8")
            infos = packs.fetch_index(url=path.as_uri())
        self.assertEqual(infos[0].src, "de")


# ---------------------------------------------------------------------------
# translate_text
# ---------------------------------------------------------------------------

class TestTranslateText(PacksTestCase):
    def test_direct_pair(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            factory = FakeFactory({("de", "en"): {"Hallo Welt.": "Hello world."}})
            out = packs.translate_text("Hallo Welt.", "de", "en", td,
                                       translator_factory=factory)
            self.assertEqual(out, "Hello world.")
            self.assertEqual([(s, t) for s, t, _ in factory.calls], [("de", "en")])

    def test_pivot_pair(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            install_dummy_pack(td, "en", "es")
            factory = FakeFactory({
                ("de", "en"): {"Hallo Welt.": "Hello world."},
                ("en", "es"): {"Hello world.": "Hola mundo."},
            })
            out = packs.translate_text("Hallo Welt.", "de", "es", td,
                                       translator_factory=factory)
            self.assertEqual(out, "Hola mundo.")
            self.assertEqual([(s, t) for s, t, _ in factory.calls],
                             [("de", "en"), ("en", "es")])

    def test_missing_pair_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(packs.PackNotInstalledError) as ctx:
                packs.translate_text("Hallo.", "de", "fa", td)
        msg = str(ctx.exception)
        self.assertIn("de->fa", msg)
        self.assertIn("de_fa", msg)
        self.assertIn("de_en", msg)

    def test_identity_and_empty_passthrough(self):
        with tempfile.TemporaryDirectory() as td:
            factory = FakeFactory()
            self.assertEqual(
                packs.translate_text("Same.", "en", "en", td, translator_factory=factory),
                "Same.")
            self.assertEqual(
                packs.translate_text("", "de", "en", td, translator_factory=factory), "")
            self.assertEqual(
                packs.translate_text("   ", "de", "en", td, translator_factory=factory), "   ")
            self.assertEqual(factory.calls, [])

    def test_translator_cached_per_pair(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            factory = FakeFactory({("de", "en"): {"Hallo.": "Hello."}})
            for _ in range(2):
                packs.translate_text("Hallo.", "de", "en", td, translator_factory=factory)
            self.assertEqual(len(factory.calls), 1)

    def test_factory_bypasses_installed_check_for_direct_pair(self):
        # No dummy pack on disk: an injected factory manages loading itself.
        with tempfile.TemporaryDirectory() as td:
            factory = FakeFactory({("de", "en"): {"Hallo.": "Hello."}})
            out = packs.translate_text("Hallo.", "de", "en", td, translator_factory=factory)
            self.assertEqual(out, "Hello.")

    def test_glossary_protect_restore(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            factory = FakeFactory({("de", "en"): {
                "⟦0⟧ kommt.": "⟦0⟧ is coming.",
            }})
            out = packs.translate_text(
                "Frau Müller kommt.", "de", "en", td,
                translator_factory=factory,
                glossary={"Frau Müller": "Ms. Miller"})
            self.assertEqual(out, "Ms. Miller is coming.")

    def test_glossary_longest_term_first(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            factory = FakeFactory({("de", "en"): {
                "⟦0⟧ geht.": "⟦0⟧ leaves.",
            }})
            out = packs.translate_text(
                "Frau Müller geht.", "de", "en", td,
                translator_factory=factory,
                glossary={"Müller": "Miller", "Frau Müller": "Ms. Miller"})
            self.assertEqual(out, "Ms. Miller leaves.")

    def test_glossary_term_copied_through_unchanged_by_mt(self):
        # Fake MT drops the placeholder but copies the source term through;
        # restore must still apply the glossary translation.
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            factory = FakeFactory(transform_by_pair={
                ("de", "en"): lambda t: "Frau Müller is coming.",
            })
            out = packs.translate_text(
                "Frau Müller kommt.", "de", "en", td,
                translator_factory=factory,
                glossary={"Frau Müller": "Ms. Miller"})
            self.assertEqual(out, "Ms. Miller is coming.")

    def test_glossary_identity_translation(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            factory = FakeFactory({("de", "en"): {
                "⟦0⟧ ist schön.": "⟦0⟧ is beautiful.",
            }})
            out = packs.translate_text(
                "Berlin ist schön.", "de", "en", td,
                translator_factory=factory,
                glossary={"Berlin": "Berlin"})
            self.assertEqual(out, "Berlin is beautiful.")


# ---------------------------------------------------------------------------
# translate_cues
# ---------------------------------------------------------------------------

def cue(cid, text, lang="de", speaker="Anna", start=1.0, end=2.5, words=None):
    return SimpleNamespace(
        id=cid, start=start, end=end, text=text, speaker=speaker,
        lang=lang, words=words if words is not None else [{"word": text}])


class TestTranslateCues(PacksTestCase):
    def test_direct_preserves_fields_and_drops_words(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            factory = FakeFactory({("de", "en"): {
                "Hallo Welt.": "Hello world.",
                "Wie geht es?": "How are you?",
            }})
            src_cues = [cue(1, "Hallo Welt."), cue(2, "Wie geht es?", speaker=None)]
            out = packs.translate_cues(src_cues, "en", td, translator_factory=factory)
            self.assertEqual([c.text for c in out], ["Hello world.", "How are you?"])
            self.assertEqual([c.id for c in out], [1, 2])
            self.assertEqual([(c.start, c.end) for c in out], [(1.0, 2.5), (1.0, 2.5)])
            self.assertEqual([c.speaker for c in out], ["Anna", None])
            self.assertEqual([c.lang for c in out], ["en", "en"])
            self.assertEqual([c.words for c in out], [None, None])
            # Inputs untouched, outputs are new objects.
            self.assertEqual([c.text for c in src_cues], ["Hallo Welt.", "Wie geht es?"])
            self.assertEqual([c.lang for c in src_cues], ["de", "de"])
            self.assertIsNot(out[0], src_cues[0])
            # Grouped into a single batch call.
            self.assertEqual(len(factory.calls), 1)

    def test_pivot_via_english(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "fa", "en")
            install_dummy_pack(td, "en", "es")
            factory = FakeFactory({
                ("fa", "en"): {"سلام دنیا.": "Hello world."},
                ("en", "es"): {"Hello world.": "Hola mundo."},
            })
            out = packs.translate_cues([cue(7, "سلام دنیا.", lang="fa")], "es", td,
                                       translator_factory=factory)
            self.assertEqual(out[0].text, "Hola mundo.")
            self.assertEqual(out[0].lang, "es")
            self.assertEqual([(s, t) for s, t, _ in factory.calls],
                             [("fa", "en"), ("en", "es")])

    def test_per_cue_language_grouping(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            install_dummy_pack(td, "fr", "en")
            factory = FakeFactory({
                ("de", "en"): {"Hallo.": "Hello."},
                ("fr", "en"): {"Bonjour.": "Hello."},
            })
            cues = [cue(1, "Hallo.", lang="de"), cue(2, "Bonjour.", lang="fr")]
            out = packs.translate_cues(cues, "en", td, translator_factory=factory)
            self.assertEqual([c.text for c in out], ["Hello.", "Hello."])
            self.assertEqual(sorted((s, t) for s, t, _ in factory.calls),
                             [("de", "en"), ("fr", "en")])

    def test_explicit_src_when_cue_lang_missing(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            factory = FakeFactory({("de", "en"): {"Hallo.": "Hello."}})
            out = packs.translate_cues([cue(3, "Hallo.", lang=None)], "en", td,
                                       src="de", translator_factory=factory)
            self.assertEqual(out[0].text, "Hello.")

    def test_missing_source_language_raises(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError) as ctx:
                packs.translate_cues([cue(9, "Hallo.", lang=None)], "en", td)
        self.assertIn("9", str(ctx.exception))

    def test_empty_and_whitespace_cues_passthrough(self):
        with tempfile.TemporaryDirectory() as td:
            factory = FakeFactory()
            cues = [cue(1, ""), cue(2, "   ", speaker="Bob")]
            out = packs.translate_cues(cues, "en", td, translator_factory=factory)
            self.assertEqual([c.text for c in out], ["", "   "])
            self.assertEqual([c.lang for c in out], ["en", "en"])
            self.assertEqual([c.words for c in out], [None, None])
            self.assertEqual(factory.calls, [])

    def test_missing_pack_raises(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(packs.PackNotInstalledError):
                packs.translate_cues([cue(1, "Hallo.")], "en", td)

    def test_glossary_in_cues(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            factory = FakeFactory({("de", "en"): {
                "⟦0⟧ kommt.": "⟦0⟧ arrives.",
            }})
            out = packs.translate_cues(
                [cue(5, "Frau Müller kommt.")], "en", td,
                translator_factory=factory,
                glossary={"Frau Müller": "Ms. Miller"})
            self.assertEqual(out[0].text, "Ms. Miller arrives.")

    def test_real_cues_dataclass_if_available(self):
        try:
            from cues import Cue
        except ImportError:
            self.skipTest("cues.py not present in this checkout")
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            factory = FakeFactory({("de", "en"): {"Hallo Welt.": "Hello world."}})
            original = Cue(id=1, start=0.0, end=1.0, text="Hallo Welt.",
                           speaker="Anna", lang="de",
                           words=[(0.0, 0.5, "Hallo"), (0.5, 1.0, "Welt.")])
            out = packs.translate_cues([original], "en", td, translator_factory=factory)
            self.assertIsInstance(out[0], Cue)
            self.assertEqual(out[0].text, "Hello world.")
            self.assertEqual((out[0].id, out[0].start, out[0].end, out[0].speaker),
                             (1, 0.0, 1.0, "Anna"))
            self.assertEqual(out[0].lang, "en")
            self.assertIsNone(out[0].words)
            self.assertEqual(original.text, "Hallo Welt.")
            self.assertIsNotNone(original.words)

    def test_cue_without_words_attribute(self):
        with tempfile.TemporaryDirectory() as td:
            install_dummy_pack(td, "de", "en")
            factory = FakeFactory({("de", "en"): {"Hallo.": "Hello."}})
            bare = SimpleNamespace(id=1, start=0.0, end=1.0, text="Hallo.",
                                   speaker=None, lang="de")
            out = packs.translate_cues([bare], "en", td, translator_factory=factory)
            self.assertEqual(out[0].text, "Hello.")
            self.assertIsNone(getattr(out[0], "words", None))


# ---------------------------------------------------------------------------
# download_pack / list_installed / remove_pack
# ---------------------------------------------------------------------------

class TestDownloadPack(PacksTestCase):
    def _info(self, data, checksum="auto", src="de", tgt="en"):
        if checksum == "auto":
            checksum = hashlib.sha256(data).hexdigest()
        return packs.PackInfo(
            src=src, tgt=tgt, name=f"translate-{src}_{tgt}",
            download_url=f"https://example.test/translate-{src}_{tgt}.argosmodel",
            version="1.3", checksum_sha256=checksum)

    def test_download_checksum_pass_and_install(self):
        data = make_zip_bytes()
        info = self._info(data)
        progress = []
        with tempfile.TemporaryDirectory() as td:
            result = packs.download_pack(
                info, td, progress_cb=lambda done, total: progress.append((done, total)),
                opener=opener_returning(data))
            self.assertEqual(result, Path(td) / "de_en")
            self.assertTrue((result / "metadata.json").is_file())
            self.assertTrue((result / "model" / "model.bin").is_file())
            self.assertTrue((result / "sentencepiece.model").is_file())
            sidecar = json.loads((result / ".srtmaker-pack.json").read_text(encoding="utf-8"))
            self.assertEqual(sidecar["checksum_sha256"], info.checksum_sha256)
            self.assertEqual(sidecar["size_bytes"], len(data))
            self.assertFalse((Path(td) / "de_en.argosmodel.part").exists())
            self.assertEqual(progress[-1], (len(data), len(data)))

    def test_download_checksum_absent_records_actual(self):
        data = make_zip_bytes()
        info = self._info(data, checksum=None)
        with tempfile.TemporaryDirectory() as td:
            result = packs.download_pack(info, td, opener=opener_returning(data))
            sidecar = json.loads((result / ".srtmaker-pack.json").read_text(encoding="utf-8"))
            self.assertEqual(sidecar["checksum_sha256"],
                             hashlib.sha256(data).hexdigest())

    def test_download_checksum_failure_leaves_nothing(self):
        data = make_zip_bytes()
        info = self._info(data, checksum="0" * 64)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(packs.PackChecksumError):
                packs.download_pack(info, td, opener=opener_returning(data))
            self.assertFalse((Path(td) / "de_en").exists())
            self.assertFalse((Path(td) / "de_en.argosmodel.part").exists())

    def test_download_via_file_url(self):
        data = make_zip_bytes("en", "es")
        with tempfile.TemporaryDirectory() as td:
            archive = Path(td) / "translate-en_es.argosmodel"
            archive.write_bytes(data)
            info = packs.PackInfo(src="en", tgt="es", name="translate-en_es",
                                  download_url=archive.as_uri())
            result = packs.download_pack(info, Path(td) / "packs")
            self.assertTrue((result / "metadata.json").is_file())

    def test_download_cancelled(self):
        data = make_zip_bytes()
        info = self._info(data)
        event = threading.Event()
        event.set()
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(packs.PackDownloadCancelled):
                packs.download_pack(info, td, cancel_event=event,
                                    opener=opener_returning(data))
            self.assertFalse((Path(td) / "de_en").exists())
            self.assertFalse((Path(td) / "de_en.argosmodel.part").exists())

    def test_download_resumes_after_stall_with_range(self):
        data = make_zip_bytes()
        half = len(data) // 2
        ranges = []

        class FlakyResponse:
            def __init__(self, payload, status=200, fail_at=None, total=None):
                self._payload = payload
                self._pos = 0
                self.status = status
                self._fail_at = fail_at
                self.headers = {"Content-Length": str(len(payload))}
                if status == 206 and total is not None:
                    start = total - len(payload)
                    self.headers["Content-Range"] = f"bytes {start}-{total - 1}/{total}"

            def read(self, n=-1):
                if self._fail_at is not None and self._pos >= self._fail_at:
                    raise TimeoutError("simulated stall")
                limit = len(self._payload) if n is None or n < 0 else min(len(self._payload), self._pos + n)
                if self._fail_at is not None:
                    limit = min(limit, self._fail_at)
                chunk = self._payload[self._pos:limit]
                self._pos = limit
                return chunk

            def close(self):
                pass

        def flaky_opener(request, timeout=None):
            range_header = None
            for key, value in getattr(request, "headers", {}).items():
                if key.lower() == "range":
                    range_header = value
            ranges.append(range_header)
            if range_header is None:
                return FlakyResponse(data, fail_at=half)
            start = int(range_header.split("=", 1)[1].rstrip("-"))
            return FlakyResponse(data[start:], status=206, total=len(data))

        info = self._info(data)
        with tempfile.TemporaryDirectory() as td:
            result = packs.download_pack(info, td, opener=flaky_opener, max_retries=3)
            self.assertTrue((result / "metadata.json").is_file())
            self.assertEqual(ranges, [None, f"bytes={half}-"])

    def test_download_invalid_zip_rejected(self):
        data = b"this is not a zip archive"
        info = self._info(data)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(packs.PackError):
                packs.download_pack(info, td, opener=opener_returning(data))
            self.assertFalse((Path(td) / "de_en").exists())

    def test_download_replaces_existing(self):
        data = make_zip_bytes()
        info = self._info(data)
        with tempfile.TemporaryDirectory() as td:
            packs.download_pack(info, td, opener=opener_returning(data))
            again = packs.download_pack(info, td, opener=opener_returning(data))
            self.assertTrue((again / "metadata.json").is_file())
            with self.assertRaises(packs.PackError):
                packs.download_pack(info, td, opener=opener_returning(data),
                                    replace=False)


class TestListAndRemove(PacksTestCase):
    def test_list_installed_and_remove(self):
        data_de = make_zip_bytes("de", "en")
        data_es = make_zip_bytes("en", "es")
        with tempfile.TemporaryDirectory() as td:
            for src, tgt, data in (("de", "en", data_de), ("en", "es", data_es)):
                info = packs.PackInfo(
                    src=src, tgt=tgt, name=f"translate-{src}_{tgt}",
                    download_url="https://example.test/x.argosmodel")
                packs.download_pack(info, td, opener=opener_returning(data))
            installed = packs.list_installed(td)
            self.assertEqual([(p.src, p.tgt) for p in installed],
                             [("de", "en"), ("en", "es")])
            self.assertEqual(installed[0].checksum_sha256,
                             hashlib.sha256(data_de).hexdigest())

            self.assertTrue(packs.remove_pack("de", "en", td))
            self.assertEqual([(p.src, p.tgt) for p in packs.list_installed(td)],
                             [("en", "es")])
            self.assertFalse(packs.remove_pack("de", "en", td))

            # PackInfo + dest positional form.
            en_es = [p for p in packs.list_installed(td)][0]
            self.assertTrue(packs.remove_pack(en_es, td))
            self.assertEqual(packs.list_installed(td), [])

    def test_list_installed_metadata_only_and_missing_dir(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(packs.list_installed(Path(td) / "nope"), [])
            install_dummy_pack(td, "es", "en")
            installed = packs.list_installed(td)
            self.assertEqual([(p.src, p.tgt) for p in installed], [("es", "en")])
            self.assertTrue(packs.is_installed("es", "en", td))
            self.assertFalse(packs.is_installed("de", "en", td))

    def test_remove_clears_translator_cache(self):
        with tempfile.TemporaryDirectory() as td:
            factory = FakeFactory({("de", "en"): {"Hallo.": "Hello."}})
            install_dummy_pack(td, "de", "en")
            packs.translate_text("Hallo.", "de", "en", td, translator_factory=factory)
            self.assertEqual(len(factory.calls), 1)
            self.assertTrue(packs.remove_pack("de", "en", td))
            install_dummy_pack(td, "de", "en")
            packs.translate_text("Hallo.", "de", "en", td, translator_factory=factory)
            self.assertEqual(len(factory.calls), 2)


class TestModuleHygiene(PacksTestCase):
    def test_no_argos_or_stanza_import_and_no_cues_dependency(self):
        self.assertNotIn("argostranslate", sys.modules)
        self.assertNotIn("stanza", sys.modules)
        # packs must work whether or not cues.py exists yet.
        self.assertTrue(hasattr(packs, "translate_cues"))


if __name__ == "__main__":
    unittest.main()
