# Optional speaker diarization (`diarize.py`)

Speaker diarization is **optional and off by default**. Nothing in the
normal transcription path imports or needs `diarize.py`; enabling it
adds `Speaker N` labels to subtitle cues. SRTMaker works fully without
sherpa-onnx and without the diarization model pack — when diarization
is requested but unavailable, log the `DiarizationUnavailable` message
and continue without speaker labels.

## How it works

1. Decode to 16 kHz mono float32 (already done in `transcribe_file`).
2. Run sherpa-onnx `OfflineSpeakerDiarization` (pyannote segmentation +
   speaker-embedding extractor + `FastClustering`) → `list[Turn]`
   (0-based speaker ids, sorted by start).
3. `assign_speakers(cues, turns)` — a pure function — partitions each
   cue at turn boundaries, splits the text at those boundaries, and
   labels each piece `Speaker {n}` (1-based). Cues never merge across
   inputs; a piece with no overlapping turn keeps `speaker=None`;
   overlapping turns are resolved by maximum overlap. Output cue ids
   are renumbered sequentially from 1.

## Model pack (license-clean, ungated, no HF account/token)

Both files were verified via the Hugging Face API on 2026-12-13
(public, `gated: false`). Sizes are the API-reported blob sizes and are
checked after download.

| Role | Local file | Source repo | Remote file | Size (bytes) | License evidence |
|---|---|---|---|---|---|
| segmentation | `pyannote_segmentation_3_0.onnx` | `csukuangfj/sherpa-onnx-pyannote-segmentation-3-0` | `model.onnx` | 5,992,913 | Repo `LICENSE` file: MIT, © 2022 CNRS. Upstream `pyannote/segmentation-3.0` is also MIT (but HF-gated; this ungated ONNX export is used instead — no account/token flow). |
| embedding | `wespeaker_en_voxceleb_campplus.onnx` | `csukuangfj/speaker-embedding-models` | `wespeaker_en_voxceleb_CAM++.onnx` | 29,281,675 | Apache-2.0 (see caveat below). |

Repo URLs:

- https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0
  (LICENSE: https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/raw/main/LICENSE)
- https://huggingface.co/csukuangfj/speaker-embedding-models

SHA-256 (HF LFS oids, also enforced by `download_pack`):
segmentation `220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079`,
embedding `00eddc01af58afef93d870df1138e41711619b4b7c1c505b48106ee003daa833`.

Total pack size: 35,274,588 bytes (~33.6 MiB).

Notes / alternatives considered:

- The gated upstream `pyannote/segmentation-3.0` (MIT, but requires an
  HF account + token acceptance) is deliberately **not** used.
- Embedding license caveat (recorded honestly): the HF export repo
  `csukuangfj/speaker-embedding-models` carries **no LICENSE/README of
  its own**. The Apache-2.0 evidence for this CAM++ model is upstream:
  the WeSpeaker toolkit (`wenet-e2e/wespeaker`, Apache-2.0 LICENSE) and
  the official HF repo `Wespeaker/wespeaker-voxceleb-campplus`
  (card: `license: apache-2.0`); additionally the identical file is
  distributed in the Apache-2.0 `k2-fsa/sherpa-onnx` GitHub releases
  (tag `speaker-recongition-models` [sic]) — byte-identical, verified
  by SHA-256 == HF LFS oid during the spike. If the maintainer judges
  this chain insufficient, the alternative is the official
  `Wespeaker/wespeaker-voxceleb-campplus` file `voxceleb_CAM++.onnx`
  (29,292,449 bytes, Apache-2.0 card) — **untested** with sherpa-onnx
  here, so it is not the shipped default. The ResNet34-LM variants are
  CC-BY-4.0 upstream and are avoided.
- Manual fallback (byte-identical models, GitHub releases of
  k2-fsa/sherpa-onnx): segmentation from tag `speaker-segmentation-models`,
  asset `sherpa-onnx-pyannote-segmentation-3-0.tar.bz2` (contains
  `model.onnx`); embedding `wespeaker_en_voxceleb_CAM++.onnx` from tag
  `speaker-recongition-models`. If the HF CDN is unreachable on a
  network, placing the two ONNX files under the exact local names above
  into the pack directory is equivalent — `pack_ready()` checks names +
  sizes, and `download_pack` additionally verifies SHA-256.

## Python API (`diarize.py`)

```python
from diarize import (
    Turn,                      # dataclass(start: float, end: float, speaker: int)  # 0-based
    assign_speakers,           # (cues, turns) -> list[Cue], pure, splits at boundaries
    diarize_audio,             # (audio_16k_mono_f32, sr=16000, segmentation_model=None,
                               #  embedding_model=None, num_speakers=-1,
                               #  cluster_threshold=0.5, ...) -> list[Turn]
    diarize_file,              # (media_path, dest_dir, ...) -> list[Turn]  (decodes via PyAV)
    download_pack,             # (dest_dir, progress_cb(filename, done, total)) -> dict
    pack_ready,                # (dest_dir) -> bool
    pack_paths,                # (dest_dir) -> {"segmentation": Path, "embedding": Path}
    DiarizationUnavailable,    # raised when sherpa-onnx/pack/network unavailable
    PACK_MODELS,               # the two-file spec (role/filename/url/size_bytes/license/source)
)
```

- `import diarize` needs only the standard library: sherpa-onnx, numpy,
  PyAV and `cues` are all imported lazily inside functions. Cues are
  duck-typed (`Cue` dataclass, `SimpleNamespace`, etc.); words may be
  faster-whisper word objects, `(start, end, text)` tuples, or dicts.
- `diarize_audio(..., segmentation_model=None, embedding_model=None)`
  defaults to the pack under `default_pack_dir()` (`$SRTMAKER_DIARIZE_PACK_DIR`
  or `./diarization_models`). Missing files or a missing sherpa-onnx
  install raise `DiarizationUnavailable` with an actionable message.
- `download_pack` streams to `<file>.part` and atomically renames only
  after the byte count matches the verified size; already-correct files
  are skipped. It raises `DiarizationUnavailable` on network failure.

## Integration (for the main agent, behind `--diarize`)

In `transcribe_file` (CLI) / the GUI worker, after cues are built and
**before serialization and before any end-time padding**
(`adjusted_end`-style padding can push a cue across a turn boundary):

```python
if diarize_enabled:  # --diarize, default off
    try:
        import diarize as _diarize
        turns = _diarize.diarize_audio(
            audio_array, sr=16000,
            segmentation_model=seg_path, embedding_model=emb_path,
            num_speakers=-1, cluster_threshold=0.5)
        cues = _diarize.assign_speakers(cues, turns)
    except _diarize.DiarizationUnavailable as e:
        print(f"WARNING: diarization skipped: {e}", file=sys.stderr)  # GUI log line
```

Details:

- Reuse the already-decoded `audio_array` (16 kHz mono float32) — do
  not decode twice. `diarize_file(media_path, dest_dir)` exists for
  standalone use and decodes via `audio_to_srt.decode_audio_16k`
  (read-only lazy import, local PyAV fallback).
- Pack location: pass an explicit writable app/data directory, e.g.
  `Path(...)/"diarization_models"`; a GUI “Download diarization pack”
  action should call `download_pack(dest, progress_cb=...)` (callback
  signature `(filename, downloaded_bytes, total_bytes)`) and only then
  enable the checkbox, gating on `pack_ready(dest)`.
- Add `sherpa-onnx` to requirements only if the spike below is accepted.
- Serializers: prefix cue text with the label (e.g. `Speaker 1: …`) or
  render `cue.speaker` as-is; keep renumbering in the serializer (ids
  from `assign_speakers` are already sequential).
- Position relative to cue building: `assign_speakers` must run on the
  finished `Cue` list (word-timed cues preferred — `cue.words` gives
  accurate text splits) and before writing. It split-copies cues, so
  the originals are untouched if diarization is skipped halfway.

## Spike results (2026-12-13, Windows x64, Python 3.12, `.venv`)

- Installed: `sherpa-onnx==2.0.4` (+ `sherpa-onnx-core==2.0.4`) into
  `.venv` (existing `onnxruntime==1.32.0` already present via
  faster-whisper). Recommendation: add `sherpa-onnx` to requirements
  **only as an optional/extra dependency** (it is ~21 MB of wheels and
  must stay non-required when diarization is off).
- Network blocker (this sandbox only): HF file downloads redirect to
  `us.aws.cdn.hf.co` (Xet bridge), which times out / resets here
  (urllib, curl and `hf_hub_download` with `HF_HUB_DISABLE_XET=1` all
  failed; `cdn-lfs.huggingface.co` does not resolve). The HF **API**
  (repo/file/license metadata) worked throughout. The spike therefore
  fetched the byte-identical GitHub-release copies (same SHA-256 as the
  HF LFS oids, verified above) into
  `%LOCALAPPDATA%\Temp\opencode\diarize-spike` and ran the real
  `diarize_audio`/`diarize_file` code paths against them.
  `download_pack` itself is unit-tested with a fake `urlopen`
  (streaming, `.part`+atomic rename, size+SHA-256 checks, skip-if-ready);
  its live HF path could not be exercised from this sandbox.
- Results (model load included in every runtime; `num_threads=1`):

  | Audio | Runtime | Detected | Turns |
  |---|---|---|---|
  | Synthetic 2-voice harmonics, 15.2 s (GT A 0.5–3.5, B 4.2–7.2, A 7.9–10.9, B 11.6–14.6) | 5.4 s | 1 speaker | 2 (0.03–7.25, 7.83–14.97, both Speaker 1) — segmentation spans speech, but pure sine/harmonic voices do not cluster as two speakers. Expected limitation of non-speech synthetic audio, not a code failure. |
  | Public `1-two-speakers-en.wav` (sherpa-onnx release asset), 16.0 s | 4.7 s (`diarize_audio`), 4.8 s (`diarize_file` incl. PyAV decode) | **2 speakers** | 4: S1 1.58–3.41, S1 4.40–6.46, S2 9.35–11.47, S2 12.16–14.64 — matches the two-speaker ground truth. |
  | Project `.m4a` sample, first 90 s only (local spike; file not copied) | 14.0 s | 1 speaker | 5 turns within 27.2–40.7 s; no speech detected in the first ~27 s. |

- Bug found & fixed by the spike: sherpa-onnx 2.x
  `OfflineSpeakerDiarizationResult` is not iterable/subscriptable;
  `sort_by_start_time()` **returns** the segment list. `diarize_audio`
  now captures that return value (with defensive fallbacks).
- Speed note: ~0.15× realtime on this machine at `num_threads=1` for
  the 90 s slice (excluding the fixed model-load cost), so diarization
  is cheap relative to Whisper transcription; the threshold/count
  defaults (`num_speakers=-1`, `cluster_threshold=0.5`) worked as-is on
  real speech.
