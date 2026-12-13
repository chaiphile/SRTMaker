"""Offline subtitle translation via downloadable Argos language packs.

SRTMaker translation packs (module ``packs``)
============================================

This module is the *only* network-capable translation component in
SRTMaker, and it never touches the network implicitly:

* Importing this module performs no I/O beyond definitions.
* ``fetch_index()`` and ``download_pack()`` are the only functions that
  open a URL, and only when the caller explicitly invokes them.
* ``translate_text()`` / ``translate_cues()`` work purely from packs
  already installed under ``dest_dir`` (offline after an explicit
  download), or from an injected ``translator_factory`` (used by tests).

Engine
------
Argos Translate ``.argosmodel`` files are zip archives containing
``metadata.json``, a ``model/`` directory in CTranslate2 format, and a
``sentencepiece.model`` tokenizer (some community packs use ``bpe.model``
instead).  We deliberately do **not** depend on the ``argostranslate``
package (which pulls in Stanza/PyTorch-adjacent machinery); instead the
default translator loads ``pack_dir/model`` directly with
``ctranslate2.Translator`` and tokenizes with SentencePiece when the
``sentencepiece`` package is available (Apache-2.0, see
``docs/TRANSLATION_PACKS.md``).  Sentence boundary detection is *not*
needed here: cues arriving in SRTMaker are already segmented, so each
cue's text is translated as one unit.  If the ``sentencepiece`` package
is absent we fall back to the ``tokenizers`` package (already a
transitive faster-whisper dependency) on a best-effort basis.

Whisper fallback (for the main agent, not implemented here)
-----------------------------------------------------------
Any-to-English translation can also be done with zero downloads by
running faster-whisper with ``task="translate"`` during transcription.
That path is wired in the backend, not here.  This module covers
arbitrary pairs (including English-to-X and pivoted X-to-Y via English)
that Whisper-translate cannot produce.

Installed layout
----------------
``dest_dir/<src>_<tgt>/`` contains the extracted pack plus a
``.srtmaker-pack.json`` sidecar recording the download URL, the actual
SHA-256 of the downloaded archive, and its size (the upstream index
publishes no checksum/size/license fields, so whatever we compute at
download time is what gets recorded).

Licensing
---------
SRTMaker must **not bundle** packs it cannot license-audit.  Packs are
downloaded by the user, at runtime, from the upstream Argos index; see
``docs/TRANSLATION_PACKS.md`` for the per-pair audit table.  Nothing in
this module bundles a model.
"""
from __future__ import annotations

import copy
import hashlib
import http.client
import inspect
import json
import re
import shutil
import ssl
import tempfile
import threading
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "INDEX_URL",
    "PackError",
    "PackNotFoundError",
    "PackNotInstalledError",
    "PackChecksumError",
    "PackDownloadCancelled",
    "PackInfo",
    "CTranslate2PackTranslator",
    "parse_index",
    "fetch_index",
    "find_pack",
    "find_packs",
    "download_pack",
    "list_installed",
    "is_installed",
    "remove_pack",
    "translate_text",
    "translate_cues",
    "clear_translator_cache",
]

INDEX_URL = "https://raw.githubusercontent.com/argosopentech/argospm-index/main/index.json"
_USER_AGENT = "SRTMaker-packs/1.6 (offline subtitle translation)"
_CHUNK = 1024 * 1024


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------

class PackError(RuntimeError):
    """Base error for pack index/download/install/translation failures."""


class PackNotFoundError(PackError, LookupError):
    """No pack (direct, or via an English pivot) exists in the index."""


class PackNotInstalledError(PackError, LookupError):
    """A needed pack is not installed under the destination directory."""


class PackChecksumError(PackError):
    """Downloaded archive does not match the expected SHA-256."""


class PackDownloadCancelled(PackError):
    """Download aborted via the caller's cancel event."""


# --------------------------------------------------------------------------
# Language codes
# --------------------------------------------------------------------------

# SRTMaker/Whisper codes mostly match Argos codes.  The exceptions honoured
# here are Argos-specific: traditional Chinese is ``zt`` (not ``zh-TW``) and
# Brazilian Portuguese is ``pb`` (not ``pt-BR``).  Note that SRTMaker's own
# ``language_profiles.normalize_code`` maps ``nb -> no``, which would break
# the Argos ``nb`` (Norwegian) pack, so this module normalizes on its own
# and deliberately does not reuse those aliases.
_ARGOS_ALIASES = {
    "iw": "he",
    "zh-tw": "zt",
    "zh-hk": "zt",
    "zh-mo": "zt",
    "pt-br": "pb",
    "zh_hans": "zh",
    "zh_hant": "zt",
}


def _normalize_lang(code) -> str:
    if code is None:
        return ""
    raw = str(code).strip().lower().replace("_", "-")
    if raw in _ARGOS_ALIASES:
        return _ARGOS_ALIASES[raw]
    if raw in ("zh-hans",):
        return "zh"
    if raw in ("zh-hant",):
        return "zt"
    return raw.split("-", 1)[0]


def _validate_lang(code, *, what="language code") -> str:
    norm = _normalize_lang(code)
    if not norm or not re.fullmatch(r"[a-z0-9]+", norm):
        raise ValueError(f"invalid {what}: {code!r}")
    return norm


# --------------------------------------------------------------------------
# PackInfo / index
# --------------------------------------------------------------------------

@dataclass
class PackInfo:
    """One downloadable Argos package, as advertised by the index.

    ``size_bytes``, ``license`` and ``checksum_sha256`` are ``None`` for
    entries from the current upstream index: it publishes none of them
    (verified against the live index; see ``docs/TRANSLATION_PACKS.md``).
    They are populated whenever a source provides them, and the actual
    SHA-256/size computed during ``download_pack`` are recorded in the
    installed pack's sidecar file.
    """

    src: str
    tgt: str
    name: str = ""
    size_bytes: int | None = None
    download_url: str = ""
    license: str | None = None  # noqa: A003 - field name mirrors the index
    version: str = ""
    checksum_sha256: str | None = None
    links: tuple = ()
    argos_version: str = ""
    from_name: str = ""
    to_name: str = ""

    def __post_init__(self):
        self.src = _normalize_lang(self.src)
        self.tgt = _normalize_lang(self.tgt)
        if not self.name:
            self.name = f"translate-{self.src}_{self.tgt}"
        self.links = tuple(self.links or ())
        if not self.download_url and self.links:
            self.download_url = _first_http_link(self.links)
        if self.checksum_sha256:
            self.checksum_sha256 = str(self.checksum_sha256).strip().lower()

    @property
    def pair(self) -> str:
        return f"{self.src}_{self.tgt}"

    @classmethod
    def from_index_entry(cls, entry: dict) -> "PackInfo":
        """Build a PackInfo from one raw index.json entry (dict)."""
        if not isinstance(entry, dict):
            raise PackError(f"index entry is not an object: {entry!r}")
        links = tuple(entry.get("links") or ())
        size = entry.get("size_bytes", entry.get("size"))
        try:
            size = int(size) if size is not None else None
        except (TypeError, ValueError):
            size = None
        checksum = (
            entry.get("checksum_sha256")
            or entry.get("sha256")
            or entry.get("checksum")
        )
        return cls(
            src=str(entry.get("from_code") or ""),
            tgt=str(entry.get("to_code") or ""),
            name=str(entry.get("code") or ""),
            size_bytes=size,
            download_url=_first_http_link(links),
            license=entry.get("license"),
            version=str(entry.get("package_version") or ""),
            checksum_sha256=str(checksum).lower() if checksum else None,
            links=links,
            argos_version=str(entry.get("argos_version") or ""),
            from_name=str(entry.get("from_name") or ""),
            to_name=str(entry.get("to_name") or ""),
        )

    def to_dict(self) -> dict:
        return {
            "src": self.src,
            "tgt": self.tgt,
            "name": self.name,
            "size_bytes": self.size_bytes,
            "download_url": self.download_url,
            "license": self.license,
            "version": self.version,
            "checksum_sha256": self.checksum_sha256,
            "links": list(self.links),
            "argos_version": self.argos_version,
            "from_name": self.from_name,
            "to_name": self.to_name,
        }


def _first_http_link(links) -> str:
    for link in links or ():
        if isinstance(link, str) and link.startswith(("http://", "https://")):
            return link
    return ""


def parse_index(data) -> list[PackInfo]:
    """Parse already-fetched index JSON (list, or ``{"packages": [...]}``)."""
    if isinstance(data, dict):
        data = data.get("packages") or data.get("index") or []
    if not isinstance(data, (list, tuple)):
        raise PackError(f"unexpected package index shape: {type(data).__name__}")
    out = []
    for entry in data:
        if isinstance(entry, PackInfo):
            out.append(entry)
        elif isinstance(entry, dict):
            info = PackInfo.from_index_entry(entry)
            if info.src and info.tgt:
                out.append(info)
    return out


def _coerce_index(index) -> list[PackInfo]:
    if index is None:
        return fetch_index()
    if isinstance(index, (list, tuple)):
        return parse_index(list(index))
    if isinstance(index, dict):
        return parse_index(index)
    raise PackError(f"unsupported index type: {type(index).__name__}")


def _open_url(url, timeout, opener=None, headers=None):
    """Open *url* via urllib (or an injected opener) with a timeout.

    The opener protocol is intentionally lenient so tests can substitute
    either ``urllib.request.urlopen`` itself or a small fake accepting
    ``(request, timeout=...)``, ``(url, timeout=...)`` or ``(url,)``.
    """
    req_headers = {"User-Agent": _USER_AGENT}
    req_headers.update(headers or {})
    if opener is None:
        request = urllib.request.Request(url, headers=req_headers)
        return urllib.request.urlopen(request, timeout=timeout)
    request = urllib.request.Request(url, headers=req_headers)
    try:
        return opener(request, timeout=timeout)
    except TypeError:
        pass
    try:
        return opener(url, timeout=timeout)
    except TypeError:
        return opener(url)


def _response_header(resp, name):
    headers = getattr(resp, "headers", None)
    if headers is None:
        headers = getattr(resp, "info", lambda: None)()
    if headers is None:
        return None
    try:
        value = headers.get(name)  # dict / email.message style
    except Exception:
        value = None
    if value is None:
        try:
            value = headers.get(name.lower())
        except Exception:
            value = None
    return value


def fetch_index(url: str = INDEX_URL, timeout: float = 30, opener=None) -> list[PackInfo]:
    """Fetch and parse the Argos package index.  Explicit network call.

    Returns a list of :class:`PackInfo`.  Raises :class:`PackError` on
    transport or JSON problems (the underlying error is chained).
    """
    try:
        resp = _open_url(url, timeout, opener)
        if isinstance(resp, (bytes, bytearray)):
            raw = bytes(resp)
        else:
            try:
                raw = resp.read()
            finally:
                close = getattr(resp, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        data = json.loads(raw.decode("utf-8-sig"))
    except PackError:
        raise
    except Exception as exc:  # urllib URLError, JSON errors, ...
        raise PackError(f"failed to fetch package index from {url}: {exc}") from exc
    return parse_index(data)


def find_packs(src, tgt, index=None) -> list[PackInfo]:
    """Resolve packs needed for ``src -> tgt`` as a list.

    * Direct pack exists: ``[PackInfo(src, tgt)]``
    * Otherwise, if both ``src -> en`` and ``en -> tgt`` exist:
      ``[PackInfo(src, en), PackInfo(en, tgt)]`` (pivot via English)
    * ``src == tgt``: ``[]`` (identity, no pack needed)
    * Otherwise raises :class:`PackNotFoundError`.

    ``index`` may be a list of ``PackInfo``, raw index dicts, or ``None``
    (in which case :func:`fetch_index` is called — an explicit network
    fetch; pass ``index=fetch_index()`` yourself for full control).
    """
    src_n = _validate_lang(src, what="source language code")
    tgt_n = _validate_lang(tgt, what="target language code")
    if src_n == tgt_n:
        return []
    packs = _coerce_index(index)
    by_pair = {(p.src, p.tgt): p for p in packs}
    direct = by_pair.get((src_n, tgt_n))
    if direct is not None:
        return [direct]
    if src_n != "en" and tgt_n != "en":
        hop1 = by_pair.get((src_n, "en"))
        hop2 = by_pair.get(("en", tgt_n))
        if hop1 is not None and hop2 is not None:
            return [hop1, hop2]
        missing = []
        if hop1 is None:
            missing.append(f"{src_n}->en")
        if hop2 is None:
            missing.append(f"en->{tgt_n}")
        raise PackNotFoundError(
            f"no language pack for {src_n}->{tgt_n}, and no English pivot "
            f"(missing: {', '.join(missing)}) in the Argos index"
        )
    raise PackNotFoundError(
        f"no language pack for {src_n}->{tgt_n} in the Argos index "
        f"(available pairs are mostly to/from English)"
    )


def find_pack(src, tgt, index=None):
    """Find the pack(s) for ``src -> tgt``.

    Returns a single :class:`PackInfo` for a direct pack, a list of two
    ``PackInfo`` objects (``src->en``, ``en->tgt``) when only an English
    pivot exists, and ``None`` when ``src == tgt``.  Raises
    :class:`PackNotFoundError` when neither route exists.  Prefer
    :func:`find_packs` in new code; this mirrors the original design
    wording ("exact pair else pivot via en (list of two packs)").
    """
    packs = find_packs(src, tgt, index=index)
    if not packs:
        return None
    if len(packs) == 1:
        return packs[0]
    return packs


# --------------------------------------------------------------------------
# Download / install management
# --------------------------------------------------------------------------

def _pack_dir(dest_dir, src, tgt) -> Path:
    return Path(dest_dir) / f"{_normalize_lang(src)}_{_normalize_lang(tgt)}"


def _is_installed_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if (path / ".srtmaker-pack.json").exists() or (path / "metadata.json").exists():
        return True
    if (path / "model").exists():
        return True
    try:
        return any(path.iterdir())
    except OSError:
        return False


def is_installed(src, tgt, dest_dir) -> bool:
    """True if a pack for ``src -> tgt`` is installed under ``dest_dir``."""
    if dest_dir is None:
        return False
    return _is_installed_dir(_pack_dir(dest_dir, src, tgt))


def _info_from_dir(path: Path) -> PackInfo | None:
    for sidecar_name in (".srtmaker-pack.json", "metadata.json"):
        candidate = path / sidecar_name
        if candidate.is_file():
            try:
                meta = json.loads(candidate.read_text(encoding="utf-8-sig"))
            except Exception:
                meta = None
            if isinstance(meta, dict):
                if sidecar_name == ".srtmaker-pack.json":
                    try:
                        return PackInfo(
                            src=str(meta.get("src") or ""),
                            tgt=str(meta.get("tgt") or ""),
                            name=str(meta.get("name") or ""),
                            size_bytes=meta.get("size_bytes"),
                            download_url=str(meta.get("download_url") or ""),
                            license=meta.get("license"),
                            version=str(meta.get("version") or ""),
                            checksum_sha256=meta.get("checksum_sha256"),
                            links=tuple(meta.get("links") or ()),
                            argos_version=str(meta.get("argos_version") or ""),
                            from_name=str(meta.get("from_name") or ""),
                            to_name=str(meta.get("to_name") or ""),
                        )
                    except Exception:
                        pass
                else:  # upstream metadata.json
                    info = PackInfo.from_index_entry(meta)
                    if info.src and info.tgt:
                        return info
    parts = path.name.split("_", 1)
    if len(parts) == 2 and parts[0] and parts[1]:
        return PackInfo(src=parts[0], tgt=parts[1], name=f"translate-{path.name}")
    return None


def list_installed(dest_dir) -> list[PackInfo]:
    """List packs installed under ``dest_dir`` (sorted by pair).

    Detection: ``<src>_<tgt>`` directories containing a
    ``.srtmaker-pack.json`` sidecar (written by :func:`download_pack`),
    an upstream ``metadata.json``, a ``model/`` directory, or any files.
    Returns ``[]`` when ``dest_dir`` does not exist.
    """
    dest = Path(dest_dir)
    if not dest.is_dir():
        return []
    out = []
    for child in sorted(dest.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if not _is_installed_dir(child):
            continue
        info = _info_from_dir(child)
        if info is not None and info.src and info.tgt:
            out.append(info)
    out.sort(key=lambda p: (p.src, p.tgt))
    return out


def _coerce_pack_info(info) -> PackInfo:
    if isinstance(info, PackInfo):
        return info
    if isinstance(info, dict):
        if "from_code" in info or "to_code" in info:
            return PackInfo.from_index_entry(info)
        return PackInfo(
            src=str(info.get("src") or ""),
            tgt=str(info.get("tgt") or ""),
            name=str(info.get("name") or ""),
            size_bytes=info.get("size_bytes"),
            download_url=str(info.get("download_url") or ""),
            license=info.get("license"),
            version=str(info.get("version") or ""),
            checksum_sha256=info.get("checksum_sha256"),
            links=tuple(info.get("links") or ()),
        )
    # Duck-typed object with the PackInfo attributes.
    if hasattr(info, "src") and hasattr(info, "tgt"):
        return PackInfo(
            src=str(info.src),
            tgt=str(info.tgt),
            name=str(getattr(info, "name", "") or ""),
            size_bytes=getattr(info, "size_bytes", None),
            download_url=str(getattr(info, "download_url", "") or ""),
            license=getattr(info, "license", None),
            version=str(getattr(info, "version", "") or ""),
            checksum_sha256=getattr(info, "checksum_sha256", None),
            links=tuple(getattr(info, "links", ()) or ()),
        )
    raise PackError(f"unsupported pack info: {info!r}")


def _extract_zip_safely(archive: Path, staging: Path) -> None:
    staging_resolved = staging.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (staging / member.filename).resolve()
            try:
                target.relative_to(staging_resolved)
            except ValueError as exc:
                raise PackError(
                    f"pack archive contains unsafe path: {member.filename!r}"
                ) from exc
        zf.extractall(staging)


def _normalize_extracted(staging: Path) -> Path:
    """Return the directory that holds metadata.json inside *staging*.

    Canonical Argos archives put ``metadata.json`` at the zip root.  Some
    hand-built archives wrap everything in a single top-level folder;
    unwrap that one level so the installed layout is uniform.
    """
    if (staging / "metadata.json").exists() or (staging / "model").exists():
        return staging
    children = [c for c in staging.iterdir() if c.is_dir()]
    for child in children:
        if (child / "metadata.json").exists() or (child / "model").exists():
            return child
    return staging


def download_pack(info, dest_dir, progress_cb=None, cancel_event=None, *,
                  opener=None, timeout: float = 60, replace: bool = True,
                  max_retries: int = 5) -> Path:
    """Download one pack and atomically install it into ``dest_dir``.

    Streams the archive to ``<dest_dir>/<src>_<tgt>.argosmodel.part``,
    verifies its SHA-256 when ``info.checksum_sha256`` is set (recording
    the computed SHA-256 in the sidecar either way), extracts it into a
    staging directory, then swaps it into ``<dest_dir>/<src>_<tgt>/``.
    A failed/cancelled download leaves no partial installation behind
    and removes the ``.part`` file.  This is an explicit network call;
    nothing else in this module downloads.

    ``progress_cb(downloaded_bytes, total_bytes_or_None)`` is called
    after each chunk.  ``cancel_event`` is a ``threading.Event``-like
    object; when set, :class:`PackDownloadCancelled` is raised.
    ``opener`` defaults to ``urllib.request.urlopen`` and is injectable
    for tests (``file://`` URLs work with the default opener too).
    ``timeout`` is a per-read socket timeout; the upstream file host
    sometimes stalls mid-transfer, so a dropped/timed-out read is
    resumed with an HTTP ``Range`` request up to ``max_retries`` times
    instead of losing the whole download.  If the server ignores the
    ``Range`` header the download restarts from byte zero.

    Returns the installed pack directory (:class:`pathlib.Path`).
    """
    info = _coerce_pack_info(info)
    src = _validate_lang(info.src, what="pack source language code")
    tgt = _validate_lang(info.tgt, what="pack target language code")
    url = info.download_url or _first_http_link(info.links)
    if not url:
        raise PackError(f"pack {src}_{tgt} has no http(s) download URL")
    if dest_dir is None:
        raise PackError("dest_dir is required to install a pack")
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if not dest.is_dir():
        raise PackError(f"pack destination is not a directory: {dest}")

    final_dir = dest / f"{src}_{tgt}"
    if final_dir.exists() and not replace:
        raise PackError(f"pack {src}_{tgt} is already installed at {final_dir}")

    part_path = dest / f"{src}_{tgt}.argosmodel.part"
    staging = None
    sha256 = hashlib.sha256()
    downloaded = 0
    def _check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise PackDownloadCancelled(
                f"download of {src}_{tgt} pack cancelled after {downloaded} bytes"
            )

    _RETRYABLE = (TimeoutError, ConnectionError, ssl.SSLError,
                  urllib.error.URLError, http.client.HTTPException)
    try:
        total = None
        attempts = 0
        while True:
            _check_cancel()
            headers = {"Range": f"bytes={downloaded}-"} if downloaded else {}
            try:
                resp = _open_url(url, timeout, opener, headers=headers)
            except _RETRYABLE as exc:
                if attempts >= max_retries:
                    raise PackError(
                        f"download of {src}_{tgt} pack from {url} failed after "
                        f"{attempts} resume attempts ({downloaded} bytes received): {exc}"
                    ) from exc
                attempts += 1
                continue
            if isinstance(resp, (bytes, bytearray)):
                data = bytes(resp)
                sha256 = hashlib.sha256(data)
                downloaded = len(data)
                total = len(data)
                with open(part_path, "wb") as fh:
                    fh.write(data)
                if progress_cb is not None:
                    progress_cb(downloaded, total)
                break
            resp_obj = resp
            status = getattr(resp, "status", None) or getattr(resp, "code", None)
            length = _response_header(resp, "Content-Length")
            try:
                length = int(length) if length is not None else None
            except (TypeError, ValueError):
                length = None
            if downloaded and status == 200:
                # Server ignored the Range header: restart from zero.
                downloaded = 0
                sha256 = hashlib.sha256()
                total = length
            elif status == 206:
                content_range = _response_header(resp, "Content-Range") or ""
                suffix = str(content_range).rsplit("/", 1)[-1].strip()
                try:
                    total = int(suffix) if suffix and suffix != "*" else None
                except ValueError:
                    total = None
                if total is None and length is not None:
                    total = downloaded + length
            elif not downloaded:
                total = length
            incomplete = False
            try:
                with open(part_path, "ab" if downloaded else "wb") as fh:
                    while True:
                        _check_cancel()
                        try:
                            chunk = resp_obj.read(_CHUNK)
                        except TypeError:
                            chunk = resp_obj.read()
                        except http.client.IncompleteRead as exc:
                            chunk = exc.partial or b""
                            incomplete = True
                        if not chunk:
                            break
                        if isinstance(chunk, str):
                            chunk = chunk.encode("utf-8")
                        fh.write(chunk)
                        fh.flush()
                        sha256.update(chunk)
                        downloaded += len(chunk)
                        if progress_cb is not None:
                            progress_cb(downloaded, total)
                        if incomplete:
                            break
            except _RETRYABLE as exc:
                if attempts >= max_retries:
                    raise PackError(
                        f"download of {src}_{tgt} pack from {url} failed after "
                        f"{attempts} resume attempts ({downloaded} bytes received): {exc}"
                    ) from exc
                attempts += 1
                continue
            finally:
                close = getattr(resp_obj, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            if incomplete or (total is not None and downloaded < total):
                if attempts >= max_retries:
                    raise PackError(
                        f"download of {src}_{tgt} pack from {url} is incomplete: "
                        f"{downloaded} of {total} bytes after {attempts} resume attempts"
                    )
                attempts += 1
                continue
            break
        _check_cancel()

        actual_sha = sha256.hexdigest()
        expected = (info.checksum_sha256 or "").lower() or None
        if expected and actual_sha != expected:
            raise PackChecksumError(
                f"SHA-256 mismatch for {src}_{tgt} pack: expected {expected}, "
                f"got {actual_sha} (download from {url})"
            )
        if not zipfile.is_zipfile(part_path):
            raise PackError(
                f"downloaded {src}_{tgt} pack from {url} is not a valid "
                f".argosmodel (zip) archive"
            )

        staging = Path(tempfile.mkdtemp(prefix=f".{src}_{tgt}.tmp-", dir=str(dest)))
        _extract_zip_safely(part_path, staging)
        root = _normalize_extracted(staging)

        # Record what we actually downloaded (the index publishes no
        # checksum/size, so this sidecar is the local audit record).
        sidecar = info.to_dict()
        sidecar.update({
            "src": src,
            "tgt": tgt,
            "checksum_sha256": actual_sha,
            "size_bytes": downloaded,
        })
        (root / ".srtmaker-pack.json").write_text(
            json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Atomic-ish swap: move any previous install aside, move the new
        # one in, then delete the old copy.
        backup = None
        try:
            if final_dir.exists():
                backup = Path(tempfile.mkdtemp(prefix=f".{src}_{tgt}.old-", dir=str(dest)))
                backup.rmdir()
                final_dir.rename(backup)
            root.rename(final_dir)
        except Exception:
            if backup is not None and backup.exists() and not final_dir.exists():
                backup.rename(final_dir)
                backup = None
            raise
        finally:
            if backup is not None and backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            if staging.exists() and staging != final_dir:
                # root was renamed out of staging when it was a child dir;
                # remove the (now empty or wrapper) staging shell.
                shutil.rmtree(staging, ignore_errors=True)
        part_path.unlink(missing_ok=True)
        clear_translator_cache(src, tgt)
        return final_dir
    except BaseException:
        if part_path.exists():
            part_path.unlink(missing_ok=True)
        if staging is not None and Path(staging).exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


def remove_pack(src_or_info, tgt=None, dest_dir=None) -> bool:
    """Remove an installed pack.  Returns True if something was removed.

    Primary form: ``remove_pack(src, tgt, dest_dir)``.  Also accepts
    ``remove_pack(pack_info, dest_dir=...)`` and
    ``remove_pack(pack_info, dest_dir_positional)``.
    """
    if hasattr(src_or_info, "src") and hasattr(src_or_info, "tgt"):
        info = _coerce_pack_info(src_or_info)
        src_value, tgt_value = info.src, info.tgt
        if dest_dir is None:
            if tgt is None:
                raise TypeError(
                    "remove_pack(pack_info, dest_dir) requires a destination directory"
                )
            dest_dir = tgt
    else:
        src_value, tgt_value = src_or_info, tgt
    if dest_dir is None:
        raise TypeError("remove_pack requires dest_dir (remove_pack(src, tgt, dest_dir))")
    src_n = _validate_lang(src_value)
    tgt_n = _validate_lang(tgt_value)
    target = _pack_dir(dest_dir, src_n, tgt_n)
    removed = False
    if target.is_dir():
        shutil.rmtree(target)
        removed = True
    part = Path(dest_dir) / f"{src_n}_{tgt_n}.argosmodel.part"
    if part.exists():
        part.unlink(missing_ok=True)
        removed = True
    if removed:
        clear_translator_cache(src_n, tgt_n)
    return removed


# --------------------------------------------------------------------------
# Glossary placeholder protection
# --------------------------------------------------------------------------

_PLACEHOLDER_PAIRS = [("⟦", "⟧"), ("〚", "〛"), ("⟪", "⟫"), ("‹‹", "››")]


def _protect_glossary(text: str, glossary) -> tuple[str, dict]:
    """Replace glossary source terms with placeholders, longest first.

    Returns ``(protected_text, {placeholder: (term, translation)})`` for
    the terms actually present in *text* (case-sensitive substring match;
    multi-word terms win because they are longer).
    """
    if not glossary or not text:
        return text, {}
    items = [
        (str(term), str(trans))
        for term, trans in glossary.items()
        if str(term)
    ]
    if not items:
        return text, {}
    items.sort(key=lambda kv: (-len(kv[0]), kv[0]))
    open_b, close_b = _PLACEHOLDER_PAIRS[0]
    for o, c in _PLACEHOLDER_PAIRS:
        if f"{o}0{c}" not in text:
            open_b, close_b = o, c
            break
    mapping: dict[str, tuple[str, str]] = {}
    protected = text
    idx = 0
    for term, trans in items:
        if term not in protected:
            continue
        token = f"{open_b}{idx}{close_b}"
        idx += 1
        protected = protected.replace(term, token)
        mapping[token] = (term, trans)
    return protected, mapping


def _restore_glossary(text: str, mapping: dict) -> str:
    if not mapping:
        return text
    out = text
    for token, (term, trans) in mapping.items():
        if token in out:
            out = out.replace(token, trans)
        elif term in out:
            # The MT engine dropped/altered the placeholder but copied the
            # source term through unchanged; apply the glossary entry now
            # instead of leaving the source term in the target text.
            out = out.replace(term, trans)
    return out


# --------------------------------------------------------------------------
# Translator plumbing (default CTranslate2 + injectable factories)
# --------------------------------------------------------------------------

_TRANSLATOR_CACHE: dict = {}
_TRANSLATOR_CACHE_LOCK = threading.Lock()


def clear_translator_cache(src=None, tgt=None) -> None:
    """Clear cached translator instances (all, or one pair if given)."""
    with _TRANSLATOR_CACHE_LOCK:
        if src is None and tgt is None:
            _TRANSLATOR_CACHE.clear()
            return
        src_n, tgt_n = _normalize_lang(src), _normalize_lang(tgt)
        for key in [k for k in _TRANSLATOR_CACHE if k[0] == src_n and k[1] == tgt_n]:
            del _TRANSLATOR_CACHE[key]


def _factory_key(factory):
    return "default" if factory is None else id(factory)


def _call_factory(factory, src, tgt, pack_dir):
    """Call a translator factory with as many args as it accepts.

    Documented protocol: ``factory(src, tgt, pack_dir)``.  For convenience
    2-arg ``factory(src, tgt)``, 1-arg ``factory(pack_dir)`` and 0-arg
    factories are also honoured (detected via signature inspection).
    """
    try:
        params = [p for p in inspect.signature(factory).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        has_var = any(p.kind == inspect.Parameter.VAR_POSITIONAL
                      for p in inspect.signature(factory).parameters.values())
    except (TypeError, ValueError):
        params, has_var = [], True
    if has_var or len(params) >= 3:
        return factory(src, tgt, pack_dir)
    if len(params) == 2:
        return factory(src, tgt)
    if len(params) == 1:
        return factory(pack_dir)
    if len(params) == 0:
        return factory()
    return factory(src, tgt, pack_dir)


@dataclass
class _Hop:
    src: str
    tgt: str
    pack_dir: object  # Path or None (fake-factory-only routes)


def _route_for(src, tgt, dest_dir, translator_factory) -> list[_Hop]:
    src_n = _normalize_lang(src)
    tgt_n = _normalize_lang(tgt)
    if not src_n or not tgt_n:
        raise ValueError(f"source and target languages are required, got src={src!r} tgt={tgt!r}")
    if src_n == tgt_n:
        return []
    if dest_dir is not None:
        direct = _pack_dir(dest_dir, src_n, tgt_n)
        if _is_installed_dir(direct):
            return [_Hop(src_n, tgt_n, direct)]
        if src_n != "en" and tgt_n != "en":
            hop1_dir = _pack_dir(dest_dir, src_n, "en")
            hop2_dir = _pack_dir(dest_dir, "en", tgt_n)
            if _is_installed_dir(hop1_dir) and _is_installed_dir(hop2_dir):
                return [_Hop(src_n, "en", hop1_dir), _Hop("en", tgt_n, hop2_dir)]
    if translator_factory is not None:
        # An injected factory bypasses the installed-pack check (tests and
        # embedding callers that manage model loading themselves).  The
        # production default factory never takes this branch.
        pack_dir = _pack_dir(dest_dir, src_n, tgt_n) if dest_dir is not None else None
        return [_Hop(src_n, tgt_n, pack_dir)]
    if dest_dir is None:
        raise PackNotInstalledError(
            f"no dest_dir given and no translator_factory supplied; "
            f"cannot translate {src_n}->{tgt_n} offline"
        )
    if src_n != "en" and tgt_n != "en":
        raise PackNotInstalledError(
            f"no installed language pack for {src_n}->{tgt_n} under {dest_dir} "
            f"(need either the direct {src_n}_{tgt_n} pack or both pivot packs "
            f"{src_n}_en and en_{tgt_n}; download one explicitly with "
            f"fetch_index()/find_pack()/download_pack())"
        )
    raise PackNotInstalledError(
        f"no installed language pack for {src_n}->{tgt_n} under {dest_dir} "
        f"(download it explicitly with fetch_index()/find_pack()/download_pack())"
    )


def _get_translator(hop: _Hop, translator_factory):
    key = (hop.src, hop.tgt, str(hop.pack_dir), _factory_key(translator_factory))
    with _TRANSLATOR_CACHE_LOCK:
        cached = _TRANSLATOR_CACHE.get(key)
    if cached is not None:
        return cached
    if translator_factory is None:
        if hop.pack_dir is None:
            raise PackNotInstalledError(
                f"no installed language pack for {hop.src}->{hop.tgt} (no dest_dir)"
            )
        translator = default_translator_factory(hop.src, hop.tgt, hop.pack_dir)
    else:
        translator = _call_factory(translator_factory, hop.src, hop.tgt, hop.pack_dir)
    with _TRANSLATOR_CACHE_LOCK:
        _TRANSLATOR_CACHE[key] = translator
    return translator


def default_translator_factory(src, tgt, pack_dir):
    """Default factory: load an Argos pack with CTranslate2 directly."""
    return CTranslate2PackTranslator(src, tgt, pack_dir)


def _detokenize(tokens) -> str:
    parts = []
    for tok in tokens:
        if isinstance(tok, bytes):
            tok = tok.decode("utf-8", "replace")
        parts.append(str(tok))
    joined = "".join(parts) if any("▁" in p for p in parts) else " ".join(parts)
    return joined.replace("▁", " ").strip()


def _coerce_batch_result(translator, texts: list[str]) -> list[str]:
    """Run one translate_batch and normalise to ``list[str]``.

    Accepted translator protocols (in order):
    ``translate_batch(list[str]) -> list[str]`` (our fakes and the
    :class:`CTranslate2PackTranslator` wrapper);
    ``translate_batch`` returning CTranslate2-style results with
    ``.hypotheses`` token lists; and ``translate(str) -> str`` per text.
    """
    if hasattr(translator, "translate_batch"):
        results = translator.translate_batch(list(texts))
    elif hasattr(translator, "translate"):
        results = [translator.translate(t) for t in texts]
    else:
        raise PackError(
            f"translator {translator!r} has neither translate_batch nor translate"
        )
    if isinstance(results, (str, bytes)):
        results = [results]
    results = list(results)
    if len(results) != len(texts):
        raise PackError(
            f"translator returned {len(results)} results for {len(texts)} inputs"
        )
    out = []
    for item in results:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, (bytes, bytearray)):
            out.append(bytes(item).decode("utf-8", "replace"))
        elif hasattr(item, "hypotheses"):
            hyps = item.hypotheses or []
            first = hyps[0] if hyps else []
            out.append(first if isinstance(first, str) else _detokenize(first))
        elif hasattr(item, "tokens"):
            toks = item.tokens
            if toks and isinstance(toks[0], (list, tuple)):
                toks = toks[0]
            out.append(toks if isinstance(toks, str) else _detokenize(toks))
        elif isinstance(item, (list, tuple)):
            out.append(item[0] if item and isinstance(item[0], str) and len(item) == 1
                       else _detokenize(item))
        elif isinstance(item, dict):
            val = item.get("text") or item.get("translation") or ""
            out.append(str(val))
        else:
            out.append(str(item))
    return out


class CTranslate2PackTranslator:
    """String-in/string-out translator for one installed Argos pack.

    Loads ``<pack_dir>/model`` (or ``<pack_dir>`` itself when it is a raw
    CTranslate2 directory) via ``ctranslate2.Translator`` and tokenizes
    with SentencePiece.  Exposes ``translate_batch(list[str]) -> list[str]``
    so it is interchangeable with test fakes.
    """

    def __init__(self, src, tgt, pack_dir):
        self.src = _normalize_lang(src)
        self.tgt = _normalize_lang(tgt)
        if pack_dir is None:
            raise PackNotInstalledError(
                f"no installed language pack for {self.src}->{self.tgt} (no dest_dir)"
            )
        root = Path(pack_dir)
        if root.is_file():
            raise PackError(f"pack path is a file, not an installed pack directory: {root}")
        self.pack_dir = root
        self.model_dir, self._tokenizer_path = self._locate(root)
        self._sp = None
        self._hf_tokenizer = None
        self._hf_mode = None
        self._init_tokenizer()
        try:
            import ctranslate2
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise PackError(
                "ctranslate2 is required for Argos pack translation but is not "
                "installed (it normally arrives transitively with "
                "faster-whisper; pin it directly in requirements-cpu.txt)"
            ) from exc
        self._translator = ctranslate2.Translator(str(self.model_dir), device="cpu")

    def _locate(self, root: Path):
        # Find the CTranslate2 model dir and the tokenizer file, tolerating
        # an extra wrapper directory.
        search_roots = [root] + [c for c in root.iterdir() if c.is_dir()] \
            if root.is_dir() else [root]
        model_dir = None
        sp_path = None
        for base in search_roots:
            if model_dir is None:
                if (base / "model" / "model.bin").exists():
                    model_dir = base / "model"
                elif (base / "model.bin").exists():
                    model_dir = base
            if sp_path is None:
                for cand in ("sentencepiece.model", "source.spm", "spiece.model",
                             "bpe.model"):
                    if (base / cand).exists():
                        sp_path = base / cand
                        break
            if model_dir is not None and sp_path is not None:
                break
        if model_dir is None:
            raise PackError(
                f"no CTranslate2 model (model/model.bin) found under pack {root} "
                f"for {self.src}->{self.tgt}"
            )
        return model_dir, sp_path

    def _init_tokenizer(self):
        path = self._tokenizer_path
        if path is None:
            raise PackError(
                f"no sentencepiece.model/bpe.model tokenizer found under "
                f"{self.pack_dir} for {self.src}->{self.tgt}; Argos packs "
                f"without one cannot be tokenized by this loader"
            )
        if path.name == "bpe.model":
            self._init_hf_tokenizer(path, bpe=True)
            return
        try:
            import sentencepiece as sp
        except ImportError:
            self._init_hf_tokenizer(path, bpe=False)
            return
        processor = sp.SentencePieceProcessor()
        processor.load(str(path))
        self._sp = processor

    def _init_hf_tokenizer(self, path, *, bpe: bool):
        try:
            from tokenizers import SentencePieceBPETokenizer, SentencePieceUnigramTokenizer
        except ImportError as exc:
            raise PackError(
                "Argos pack translation needs SentencePiece tokenization: "
                "install the `sentencepiece` package (Apache-2.0) "
                "(requirements-cpu.txt), or the `tokenizers` fallback"
            ) from exc
        errors = []
        candidates = []
        if bpe:
            candidates = [SentencePieceBPETokenizer]
        else:
            candidates = [SentencePieceUnigramTokenizer, SentencePieceBPETokenizer]
        for cls in candidates:
            try:
                self._hf_tokenizer = cls.from_spm(str(path))
                self._hf_mode = "bpe" if cls is SentencePieceBPETokenizer else "unigram"
                return
            except Exception as exc:  # wrong model type etc.
                errors.append(f"{cls.__name__}: {exc}")
        raise PackError(
            f"could not load SentencePiece tokenizer {path}: {'; '.join(errors)}; "
            f"install the `sentencepiece` package (Apache-2.0)"
        )

    def _encode(self, text: str) -> list[str]:
        if self._sp is not None:
            try:
                return list(self._sp.encode(text, out_type=str))
            except TypeError:
                return [str(t) for t in self._sp.encode(text)]
        encoding = self._hf_tokenizer.encode(text)
        return list(encoding.tokens)

    def _decode(self, tokens) -> str:
        if self._sp is not None:
            text = self._sp.decode(list(tokens))
            return text[1:] if text.startswith(" ") else text
        return _detokenize(tokens)

    def translate_batch(self, texts) -> list[str]:
        texts = [str(t) for t in texts]
        if not texts:
            return []
        tokenized = [self._encode(t) for t in texts]
        results = self._translator.translate_batch(tokenized, beam_size=4)
        out = []
        for item in results:
            hyps = getattr(item, "hypotheses", None)
            if hyps:
                out.append(self._decode(hyps[0]))
            elif hasattr(item, "tokens"):
                toks = item.tokens
                if toks and isinstance(toks[0], (list, tuple)):
                    toks = toks[0]
                out.append(self._decode(toks))
            else:  # pragma: no cover - defensive
                out.append(str(item))
        return out


# --------------------------------------------------------------------------
# Translation entry points
# --------------------------------------------------------------------------

def _translate_texts(texts, src, tgt, dest_dir, translator_factory, glossary) -> list[str]:
    route = _route_for(src, tgt, dest_dir, translator_factory)
    if not route:
        return list(texts)
    protected = []
    mappings = []
    for text in texts:
        p_text, mapping = _protect_glossary(text, glossary)
        protected.append(p_text)
        mappings.append(mapping)
    current = protected
    for hop in route:
        translator = _get_translator(hop, translator_factory)
        current = _coerce_batch_result(translator, current)
    return [_restore_glossary(t, m) for t, m in zip(current, mappings)]


def translate_text(text, src, tgt, dest_dir=None, translator_factory=None,
                   glossary=None) -> str:
    """Translate one string offline using installed packs.

    ``translator_factory`` (see :func:`_call_factory` for the protocol)
    defaults to loading CTranslate2 packs from ``dest_dir``; when a
    custom factory is injected the installed-pack check is bypassed for
    the direct pair.  Empty/whitespace text and ``src == tgt`` pass
    through unchanged.  ``glossary`` maps source terms to required
    target terms (placeholder-protected, longest terms first).
    """
    if text is None:
        return ""
    text = str(text)
    if not text.strip():
        return text
    src_n = _normalize_lang(src)
    tgt_n = _normalize_lang(tgt)
    if not src_n:
        raise ValueError("translate_text requires a source language (src)")
    if not tgt_n:
        raise ValueError("translate_text requires a target language (tgt)")
    if src_n == tgt_n:
        return text
    return _translate_texts([text], src_n, tgt_n, dest_dir, translator_factory, glossary)[0]


def _new_cue(cue, translated_text: str, tgt: str):
    """Copy *cue* with translated text, ``lang=tgt`` and words dropped."""
    if hasattr(cue, "_replace"):  # namedtuple
        changes = {"text": translated_text}
        fields = getattr(cue, "_fields", ())
        if "lang" in fields:
            changes["lang"] = tgt
        if "words" in fields:
            changes["words"] = None
        return cue._replace(**changes)
    new = copy.copy(cue)
    try:
        new.text = translated_text
    except Exception:
        # Frozen/slotted objects: fall back to object.__setattr__.
        object.__setattr__(new, "text", translated_text)
    try:
        object.__setattr__(new, "lang", tgt)
    except Exception:
        new.lang = tgt  # type: ignore[attr-defined]
    if hasattr(cue, "words"):
        try:
            object.__setattr__(new, "words", None)
        except Exception:
            new.words = None  # type: ignore[attr-defined]
    return new


def translate_cues(cues, tgt, dest_dir=None, src=None, glossary=None,
                   translator_factory=None) -> list:
    """Translate a list of cues to *tgt*, preserving timing/speaker.

    Each cue's source language is *src* when given, otherwise the cue's
    own ``lang`` attribute (heterogeneous/mixed cues are grouped by
    language and each group is pivoted independently).  Only ``cue.text``
    is translated.  Returns new cue objects (same type as the inputs via
    ``copy.copy`` semantics, so this works with ``cues.Cue`` dataclasses
    and with plain ``types.SimpleNamespace`` test doubles) with
    ``lang`` set to *tgt* and ``words`` dropped (``None``); the inputs
    are not modified.  Empty/whitespace cues pass through (still copied,
    with ``lang`` set to *tgt*).  Raises :class:`ValueError` if a
    non-empty cue's source language cannot be determined.
    """
    cues = list(cues) if cues is not None else []
    if not cues:
        return []
    tgt_n = _normalize_lang(tgt)
    if not tgt_n:
        raise ValueError("translate_cues requires a target language (tgt)")

    texts = []
    groups: dict[str, list[int]] = {}
    for idx, cue in enumerate(cues):
        text = getattr(cue, "text", "") or ""
        text = str(text)
        texts.append(text)
        if not text.strip():
            continue
        eff_src = _normalize_lang(src) if src else _normalize_lang(getattr(cue, "lang", None))
        if not eff_src:
            cue_id = getattr(cue, "id", idx)
            raise ValueError(
                f"cannot determine source language for cue id={cue_id!r} with "
                f"text {text[:40]!r}: pass src=... to translate_cues or set cue.lang"
            )
        groups.setdefault(eff_src, []).append(idx)

    translated = list(texts)
    for eff_src, idxs in groups.items():
        if eff_src == tgt_n:
            continue
        group_texts = [texts[i] for i in idxs]
        out_texts = _translate_texts(group_texts, eff_src, tgt_n, dest_dir,
                                     translator_factory, glossary)
        for i, out in zip(idxs, out_texts):
            translated[i] = out

    return [_new_cue(cue, translated[i], tgt_n) for i, cue in enumerate(cues)]
