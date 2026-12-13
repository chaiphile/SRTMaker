# Third-party licenses

SRTMaker's own code is MIT (see `LICENSE`). The components below are
distributed with, or downloaded by, SRTMaker under their own licenses.
This file is a summary for convenience, not legal advice; the upstream
license texts govern.

## Runtime components shipped in the installer

| Component | License | Notes |
|---|---|---|
| faster-whisper | MIT | Transcription engine (CTranslate2 backend) |
| CTranslate2 | MIT | Inference runtime |
| PyAV (`av` wheel) + bundled FFmpeg | BSD-3-Clause for PyAV source; **the PyPI wheel bundles FFmpeg built with libx264/libx265, making the shipped binary effectively LGPLv2.1+/GPLv2+** | See `docs/FFMPEG_PACKAGING.md`. Corresponding source is this repository at the matching release tag. |
| numpy | BSD-3-Clause / MIT / Zlib (combined notice upstream) | Audio processing |
| onnxruntime | MIT | Silero VAD used by faster-whisper; sherpa-onnx diarization |
| sentencepiece | Apache-2.0 | Tokenizer for downloaded Argos translation packs |
| sherpa-onnx | Apache-2.0 | Optional speaker diarization (models downloaded on demand) |
| tokenizers, huggingface_hub, tqdm, PyYAML | Apache-2.0 / MIT | Model download and plumbing |
| tkinterdnd2 | MIT (wrapper) + tkDnD native extension | Drag-and-drop; optional at runtime |
| Python + Tcl/Tk | PSF License / Tcl license | GUI runtime |

## Optional CUDA add-on (not in the default CPU installer)

| Component | License | Notes |
|---|---|---|
| nvidia-cublas-cu12, nvidia-cuda-runtime-cu12 (`LicenseRef-NVIDIA-Proprietary`) | NVIDIA proprietary (CUDA Toolkit SLA) | Redistributable only under NVIDIA's terms — see `docs/NVIDIA_REDIST.md`. The default SRTMaker installer is CPU-only and contains no NVIDIA files. |

## Model weights (downloaded by the user on demand, never bundled)

| Model | License | Attribution |
|---|---|---|
| OpenAI Whisper / Systran faster-whisper conversions (`tiny` … `large-v3`) | MIT | OpenAI Whisper; Systran CTranslate2 conversions |
| Persian fine-tune `Abol0pati/whisper-large-v3-turbo-persian-ct2` | CC-BY-4.0 | Base model `givia/whisper-large-v3-turbo-persian` (fine-tune of OpenAI Whisper); CT2 conversion by Abol0pati. Credit required; the model is licensed CC BY 4.0. |
| Argos Translate packs (downloaded by the user on demand) | Per-pack (Argos CC0/MIT-class, OPUS-MT CC-BY-4.0, some unclear — see `docs/TRANSLATION_PACKS.md`) | Never bundled by SRTMaker; downloaded from upstream only at the user's explicit request |
| Diarization models (pyannote segmentation ONNX export, WeSpeaker CAM++) | MIT / Apache-2.0 | Downloaded on demand, SHA-256 pinned (`diarize.py`); ungated mirrors, no account needed. See `docs/DIARIZATION.md` |

Model weights are downloaded from Hugging Face into the user's local cache
at first use. Nothing about a model's license is changed by SRTMaker.

## Explicitly not bundled

- **NLLB-200** (CC-BY-NC-4.0, non-commercial) — excluded.
- **pyannote gated pipelines** (Hugging Face account/token-gated) — excluded.
- **PyTorch** — used only offline by the maintainer to convert weights;
  it is not a runtime dependency and is excluded from the installer.
