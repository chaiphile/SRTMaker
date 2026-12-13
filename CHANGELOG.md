# Changelog

## 1.7.0
- Subtitle editor: open generated/existing SRT/VTT/ASS, edit cues (text, timings, split/merge/shift, find & replace, undo), speaker labels, CPS warnings, "play from here" in VLC/mpv; Save As SRT/VTT/ASS/TXT/JSON.
- Optional offline translation to any target language via downloadable Argos packs (direct or English-pivot; per-pack license audit in `docs/TRANSLATION_PACKS.md`).
- Optional speaker diarization ("Label speakers") via sherpa-onnx pack (~34 MB, MIT/Apache models); best-effort, never blocks transcription.
- New output formats `ass` and `json` in GUI + CLI; `sentencepiece`, `sherpa-onnx`, direct `ctranslate2` pinned in `requirements-cpu.txt`.
- Published at github.com/chaiphile/SRTMaker; pure-MIT LICENSE text for GitHub license detection; Inno Setup directive fix.

## 1.6.0
- Windows installer build (PyInstaller onedir + Inno Setup script, portable zip, SHA256SUMS; see `packaging\`).
- Searchable spoken-language picker: all 100 Whisper languages by native name; aliases (`zh-TW`, `pt-BR`…) normalised; unknown codes warn and fall back to Auto-detect. New installs default to Auto-detect.
- Per-language cue profiles (`languages.json`): no-space joining for zh/ja/th, terminators `。！？।۔`, per-script CPS/char limits, grapheme-aware counting.
- Automatic CPU fallback when auto-selected CUDA fails to load (GUI + parallel workers).
- MIT `LICENSE`, `THIRD_PARTY_LICENSES.md`, privacy/contributing docs; clean public git history (media files untracked/ignored); settings migrate to `%LOCALAPPDATA%\SRTMaker` in installed builds.

## 1.5.0
- Movie audio mode (dynamics compression + high-pass/denoise + deterministic decoding) for loud film/TV mixes.
- "Best quality" preset using `large-v3` with auto language detection.
- `HF_HUB_DISABLE_XET=1` by default in the backend (avoids stalled Xet downloads).

## 1.4.0
- Audio enhancement modes for quiet/noisy recordings (level normalization, light denoise).
- Bounded-memory denoise (30 s blocks), sparse-speech gain measured at the 99th percentile.

## 1.3.0
- Parallel jobs for batch transcription (worker processes, one per file).
- Run-state snapshots so settings edits during a run cannot change reported outputs.

## 1.2.0
- Fixed GUI Settings layout (single grid), unified SRT/VTT/TXT backend writers.
- Device, timing mode, beam size, output format settings in GUI + backend, persisted.
- Legacy `custom_model` settings migration.

## 1.0.0
- Initial SRTMaker: offline audio/video → SRT via faster-whisper, EN/DE/FA GUI.
