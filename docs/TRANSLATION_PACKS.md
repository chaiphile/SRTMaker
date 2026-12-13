# Offline subtitle translation via downloadable language packs (`packs.py`)

Status: implemented in `packs.py` (tests: `tests/test_packs.py`, fully offline).
Audit/spike date: **2026-12-13** (live index fetched and a real pack downloaded
and translated with on that date; re-verify before each release).

## How it works

* Translation packs are Argos Translate `.argosmodel` archives (zip containing
  `metadata.json`, a CTranslate2 `model/` directory, and a
  `sentencepiece.model` tokenizer; some packs also embed a `stanza/`
  sentence-boundary model, which `packs.py` never loads).
* SRTMaker loads the CTranslate2 model **directly** — no `argostranslate`
  import (that package drags in Stanza/PyTorch-adjacent machinery, which the
  project rules out). Sentence segmentation is not needed: SRTMaker cues are
  already segmented, so each cue's text is translated as one unit.
* **Nothing downloads implicitly.** Importing `packs` does no I/O.
  `fetch_index()` and `download_pack()` are the only network calls, and only
  when the caller invokes them explicitly. Translation after an explicit
  download is fully offline.
* **SRTMaker must not bundle packs it cannot license-audit** (see the audit
  table below). The intended distribution is: the *user* downloads a pack at
  runtime, directly from the upstream Argos index, into a per-user packs
  directory. SRTMaker ships code and (for CC-BY packs) attribution text only.

Whisper fallback (separate path, wired by the backend): any→English can also
be done during transcription with faster-whisper `task="translate"`, with
zero downloads. `packs.py` covers arbitrary pairs — including English→X and
X→Y pivoted through English — that Whisper-translate cannot produce.

## Upstream index (verified 2026-12-13)

`https://raw.githubusercontent.com/argosopentech/argospm-index/main/index.json`
— fetched successfully; 100 packages. Each entry has exactly these fields:
`package_version`, `argos_version`, `from_code`, `from_name`, `to_code`,
`to_name`, `links`, `code`. **There is no `license`, `size`, or checksum field
in any entry** (verified programmatically over all 100). `links` may include
an `ipfs://` mirror, which `packs.py` skips (first `http(s)` link wins).
`PackInfo.size_bytes` / `.license` / `.checksum_sha256` therefore parse as
`None` from the live index; `download_pack()` records the actual SHA-256 and
byte size it downloaded into `<pack>/.srtmaker-pack.json` so the local install
is auditable. Sizes in the table below were measured with `HEAD` requests
(the index itself publishes none).

### Pairs among de / en / fa / es / ar in the live index

Direct directed packs (8). Every other directed pair among these five
languages (12) is served by pivoting `src→en` + `en→tgt`, both of which exist
for every language in the set.

| Pair | Pack (`code`, version) | Size (bytes, HEAD) | License evidence | Verdict |
|---|---|---|---|---|
| ar→en | `translate-ar_en` 1.0 | 81,869,670 | No license field in index or pack `metadata.json`. Owner classification (LibreTranslate community, 2026-11-21, argosopentech): *Trained by Argos Open Tech* on OPUS data with commercial use allowed (non-commercial corpora excluded); training/packaging work under CC0. Argos collaborator also stated (argos-translate#533) `.argosmodel` binaries are released under MIT/CC0. Pack README credits OPUS/OpenSubtitles/UNPC and bundled Stanza models. | Safe to offer as a **user-downloaded** pack, with attribution (Argos Open Tech / OPUS). Do not bundle without re-checking at release time. |
| en→ar | `translate-en_ar` 1.0 | 88,502,631 | As ar→en. | As ar→en. |
| en→es | `translate-en_es` 1.0 | 87,503,191 | As ar→en. Pack README credits OpenSubtitles, ParaCrawl, UNPC (OPUS) and Stanza. | As ar→en. |
| fa→en | `translate-fa_en` 1.5 | 118,419,119 | As ar→en. | As ar→en. |
| en→fa | `translate-en_fa` 1.5 | 124,013,736 | As ar→en. | As ar→en. |
| es→en | `translate-es_en` 1.9 | 285,208,831 | No license field in index. Owner classification: *Trained by OPUS-MT (CC-BY-4.0)* — a port of the Helsinki-NLP OPUS-MT model. | Safe to offer as a **user-downloaded** pack **with CC-BY-4.0 attribution** (credit OPUS-MT / Helsinki-NLP and the Argos port; preserve the pack README credits). Keep the attribution in SRTMaker's third-party notices. |
| de→en | `translate-de_en` 1.3 | 150,512,831 | No license field in index. **Verified by downloading this pack (spike below):** `metadata.json` has no license field and `README.md` is 30 bytes — only the heading `# German - English version 1.3`. Owner classification: merely *Community Contributed*, with no license statement. The pack also embeds `stanza/de/tokenize/gsd.pt` (never loaded by `packs.py`). A blanket MIT/CC0 statement exists for Argos-distributed binaries (argos-translate#533), but this pack's underlying model provenance is not stated anywhere in the pack. | **Unclear.** May be offered only as a user-downloaded pack with an explicit provenance caveat shown/disclosed; **never bundle**. Re-check upstream licensing before promoting it in the UI. |
| en→de | `translate-en_de` 1.3 | 150,508,297 | As de→en (community-contributed, no in-pack license statement). | **Unclear** — same treatment as de→en. |

Pivot examples (no direct pack): de→fa = `de_en` + `en_fa`; fa→es = `fa_en` +
`en_es`; es→ar = `es_en` + `en_ar`; ar→de = `ar_en` + `en_de`. Note that
pivoting de↔fa/es/ar therefore inherits the *unclear* de→en/en→de leg.

Attribution duty of care: the owner has stated the Argos-trained packs above
exclude non-commercial datasets (e.g. QED), but the same 2026-11-21 post notes
community Russian packs *did* use QED — a reminder that per-pack provenance
varies and must be re-checked pack by pack. None of the de/en/fa/es/ar packs
above are in that problematic set, but de↔en remains unattributed upstream.

## Dependencies the main agent must add

`packs.py` is stdlib-only at import time; the default translator needs, at
call time:

1. **`ctranslate2`** — already present transitively via faster-whisper
   (verified 4.9.2, MIT, in the project venv). Recommended: pin it directly
   in `requirements-cpu.txt` (e.g. `ctranslate2>=4,<5`) since `packs.py`
   imports it directly.
2. **`sentencepiece`** — **not currently in the venv/requirements.**
   Apache-2.0, license-clean, ships a cp312 win_amd64 wheel (verified:
   0.2.3, 1.7 MB wheel, installed into the venv for the spike and worked).
   The main agent should add `sentencepiece>=0.2,<1.0` to
   `requirements-cpu.txt`. Without it, `packs.py` falls back (best effort)
   to the `tokenizers` package's SentencePiece loaders; with neither, pack
   translation raises a clear `PackError` telling the user what to install.
   Do **not** add `argostranslate` or `stanza`.

## Live spike (2026-12-13, this machine, CPU)

The smallest pack by HEAD size among the de/en candidates was en→es
(87.5 MB), but the required sample lines were German→English, so the spike
downloaded **de→en `translate-de_en-1_3.argosmodel`** (chosen over the even
smaller ar→en because the sample lines are German film dialogue) into
`%TEMP%\opencode\packs-spike\de_en` using `packs.download_pack` itself:

* Archive: 150,512,831 bytes; SHA-256 recorded in the sidecar:
  `becc2b0011f8249fcb89be9ecb75ba0d876b1fab93c28ee6ff0420936897d637`;
  download wall time 384.8 s (~400 KB/s from argos-net/Cloudflare; the host
  stalls mid-transfer — see the Range-resume note under *API*).
* Extracted: 164,938,159 bytes total (`model/model.bin` 162,736,973;
  `sentencepiece.model` 821,672; `model/shared_vocabulary.json` 605,348;
  `stanza/de/tokenize/gsd.pt` 651,479 — ignored by `packs.py`;
  `stanza/resources.json` 121,862; `metadata.json` 133, no license field;
  `README.md` 30 bytes, heading only).
* Load (`ctranslate2.Translator(<pack>/model)` + SentencePiece): **0.76 s**.
* Translations (German film dialogue → English):
  * `Guten Abend, meine Damen und Herren.` → `Good evening, ladies and gentlemen.` (0.67 s first call incl. translator construction/cache fill)
  * `Ich habe keine Ahnung, wovon du redest.` → `I have no idea what you are talking about.` (0.12 s)
  * `Wir müssen jetzt sofort von hier verschwinden!` → `We need to get out of here immediately!` (0.10 s)
  * Batched (3 lines, warm): 0.18 s total (~0.06 s/line), CPU.
* Glossary placeholders survive real MT: raw probe
  `⟦0⟧ kommt morgen.` → `⟦0⟧ Coming tomorrow.`, so
  `Frau Müller kommt morgen.` with `{"Frau Müller": "Ms. Miller"}` →
  `Ms. Miller Coming tomorrow.` via `translate_text(..., glossary=...)`.

## API (`packs.py`)

```python
INDEX_URL  # https://raw.githubusercontent.com/argosopentech/argospm-index/main/index.json

@dataclass
class PackInfo:
    src: str; tgt: str; name: str = ""
    size_bytes: int | None = None        # None from the live index
    download_url: str = ""               # first http(s) link
    license: str | None = None           # None from the live index
    version: str = ""
    checksum_sha256: str | None = None   # None from the live index
    links: tuple = () ; argos_version: str = ""; from_name: str = ""; to_name: str = ""

fetch_index(url=INDEX_URL, timeout=30, opener=None) -> list[PackInfo]
parse_index(data) -> list[PackInfo]                       # raw JSON -> PackInfo
find_packs(src, tgt, index=None) -> list[PackInfo]        # [direct] or [src->en, en->tgt]; [] if src==tgt
find_pack(src, tgt, index=None) -> PackInfo | list | None # single (direct) / two (pivot) / None (identity)
download_pack(info, dest_dir, progress_cb=None, cancel_event=None, *,
              opener=None, timeout=60, replace=True, max_retries=5) -> Path
    # progress_cb(downloaded, total_or_None); cancel_event: threading.Event-like.
    # Streams to <src>_<tgt>.argosmodel.part, SHA-256-verifies when the info
    # carries a checksum (always records the computed SHA-256/size in
    # <dest>/<src>_<tgt>/.srtmaker-pack.json), extracts safely to staging,
    # then atomically swaps into <dest_dir>/<src>_<tgt>/. On stall/timeout it
    # resumes with Range requests (restarting if the server ignores Range).
list_installed(dest_dir) -> list[PackInfo]
is_installed(src, tgt, dest_dir) -> bool
remove_pack(src, tgt, dest_dir) -> bool          # also remove_pack(pack_info, dest_dir)
translate_text(text, src, tgt, dest_dir=None, translator_factory=None, glossary=None) -> str
translate_cues(cues, tgt, dest_dir=None, src=None, glossary=None, translator_factory=None) -> list
clear_translator_cache(src=None, tgt=None) -> None
CTranslate2PackTranslator(src, tgt, pack_dir)    # default engine; .translate_batch(list[str]) -> list[str]
# Errors: PackError, PackNotFoundError, PackNotInstalledError, PackChecksumError, PackDownloadCancelled
```

Behaviour notes:

* `find_pack(s)` with `index=None` calls `fetch_index()` itself; pass
  `index=fetch_index()` explicitly for control (GUI flows should).
* Translation routes are resolved from **installed** packs only (offline):
  direct `<src>_<tgt>` if present, else both pivot packs; otherwise
  `PackNotInstalledError` naming the missing pack(s). An injected
  `translator_factory` bypasses the installed check for the direct pair
  (test/embedding use; production code should not rely on this).
* `translator_factory` protocol: `factory(src, tgt, pack_dir)` returning an
  object with `translate_batch(list[str]) -> list[str]` (2-arg/1-arg/0-arg
  factories are also detected). CTranslate2-style results
  (`.hypotheses` token lists) and per-text `translate()` are also accepted.
  Instances are cached per `(src, tgt, pack_dir, factory)`.
* `translate_cues` works on any cue-like object (real `cues.Cue` dataclass,
  `SimpleNamespace`, namedtuple): it copies each cue, sets `text` to the
  translation, `lang` to the target, and `words` to `None`, preserving
  `id/start/end/speaker`; inputs are never mutated. Source language per cue
  is the `src` argument if given, else `cue.lang` (mixed-language cue lists
  are grouped). Empty/whitespace cues pass through. Only `cue.text` is sent
  to the translator; texts are batched per language group.
* Glossary: `dict` source-term → required target term. Terms present in the
  source text are replaced by placeholders (`⟦0⟧`, `⟦1⟧`, …; longest terms
  first so multi-word terms win) before translation and restored after the
  final hop. If the MT engine drops a placeholder but copies the source term
  through unchanged, the glossary translation is applied to that copy.
  Matching is case-sensitive substring replacement.
* Language codes are normalized Argos-style (`en-US`→`en`, `pt-BR`→`pb`,
  `zh-TW`→`zt`, `iw`→`he`); `language_profiles` aliases are deliberately not
  reused (`nb→no` there would break the Argos `nb` pack).

## Wiring into the backend (`audio_to_srt.py --translate-to`, main agent)

Exact calls (backend already produces `cues.Cue` lists):

```python
import packs
from pathlib import Path

PACKS_DIR = Path(...)  # per-user dir chosen by the main app, e.g. %LOCALAPPDATA%\SRTMaker\packs

# 1) Explicit user download flow (GUI button / --download-pack), never implicit:
index = packs.fetch_index()
infos = packs.find_packs(src, tgt, index=index)          # 1 direct or 2 pivot packs
for info in infos:
    if not packs.is_installed(info.src, info.tgt, PACKS_DIR):
        packs.download_pack(info, PACKS_DIR,
                            progress_cb=lambda done, total: ...,   # GUI progress bar
                            cancel_event=cancel_event)             # threading.Event

# 2) Offline translation after transcription (workers/cues already built):
cues = packs.translate_cues(cues, tgt, PACKS_DIR, src=src_or_None, glossary=glossary_or_None)
# Raises PackNotInstalledError (message names the missing pack(s)) if a needed
# pack was not downloaded in step 1 — surface that message to the user verbatim.
# For any->en with no packs at all, prefer the Whisper task="translate" fallback instead.
```

GUI hints: use `packs.list_installed(PACKS_DIR)` to grey out pairs whose packs
are missing; show the per-pair verdict from the table above next to de↔en
packs (unclear provenance) and the CC-BY attribution notice for es→en.
