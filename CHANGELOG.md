# Changelog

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
