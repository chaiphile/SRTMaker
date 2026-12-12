# Audio -> SRT (offline, German)

Offline dictation/transcription to `.srt` subtitles using **faster-whisper**
(OpenAI Whisper on CTranslate2). No cloud, no API keys. The model is
downloaded **once** (first run, needs internet), then everything runs
locally/offline.

## Quick start

Drag an audio file onto `run.bat`, or:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe audio_to_srt.py "4_5830257137535689088_12122026.m4a"
```

Creates `4_5830257137535689088_12122026.srt` next to the audio.

## GUI app — SRTMaker 1.5.0

The window itself is available in **three languages — English, Deutsch,
فارسی** — switchable live from the dropdown in the top-right corner.
Switching re-renders every label, button, preset name, status and dialog
(including Persian question marks in cue splitting for transcribed text).
Note: Tk renders Persian log lines with imperfect right-to-left shaping;
generated `.srt` files are correct UTF-8.

Settings (UI language, preset, model, language, compute, output folder,
overwrite/offline) persist automatically in `srtmaker_settings.json`
next to `srtmaker.py` and are restored on the next launch.

Double-click **`SRTMaker.bat`** (or the SRTMaker shortcut on the Desktop),
or run `.\.venv\Scripts\pythonw.exe srtmaker.py`:

- Add files with the picker, **Add folder**, or drag & drop onto the window.
  The **File** menu lists recent files (the last 10 used); **Help → About**
  shows version info. Shortcuts: `Ctrl+O` add files, `Ctrl+Enter` start,
  `Esc` stop, `Delete` (in the file list) remove selected
- Presets: **German** (default model, `de`), **Persian** (givia CT2 model,
  `fa`, `int8_float16`), **English** (`en`), **Mixed languages**
  (per-chunk detection via `--language mixed`, for recordings that switch
  between languages), **Auto-detect**, and **Best quality** (`large-v3`,
  ~3 GB one-time download, slowest — the most accurate model for hard
  audio like film dialogue under effects/music; raising beam size alone
  does not substitute for the larger model) — the line under the presets
  shows which model the selected preset uses. Model (a local model
  **folder** can be picked with Browse), language code, compute type and
  device (`auto`/`cpu`/`cuda`) stay editable for advanced use
- Timing: **Word timing** (accurate per-word cue times) or **Segment
  timing** (fast, raw Whisper segments); beam size 1–10; output format
  `srt` / `vtt` / plain-text `txt`
- Audio enhancement for hard recordings: **Normal** (untouched),
  **Quiet voice** (level boost + more sensitive voice detection for
  low-volume speech), **Noisy place** (light denoise + normalization
  for crowded/noisy rooms), or **Movie (loud scenes)** — dynamics
  compression that tames explosions/gunfire relative to dialogue, bass
  high-pass, gentle denoise, and deterministic decoding (no sampling
  fallback, no conditioning on previous text) for film/TV mixes. Note:
  no processing can fully separate several people talking over each
  other — a closer microphone helps more than any setting there
- **Parallel jobs** (1 = sequential, default): with several files queued,
  each job is a worker process with its own model copy transcribing whole
  files concurrently — faster wall-clock for batches, at multiplied
  RAM/VRAM. A single file is not sped up by jobs > 1 (one transcription
  already uses all cores), and on CPU oversubscribing workers can be
  neutral or slower; try 2 first
- Start/Stop, live log streamed from the CLI, progress bar per file,
  **Preview** shows the generated output (with search + copy-all),
  optional custom output folder, overwrite toggle
- The GUI never calls `run.bat`; it launches
  `.venv\Scripts\python.exe -u audio_to_srt.py ...` directly and decodes
  the pipe as UTF-8 (so Persian/German text displays correctly)

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `large-v3-turbo` | `tiny`/`base`/`small`/`medium`/`large-v3-turbo`/`large-v3` |
| `--language` | `de` | German fixed; `auto` detects once from the start; `mixed` detects the language **per chunk** (audio split at pauses into ≤27s pieces) for recordings that switch languages |
| `--device` | `auto` | `cpu` or `cuda` (GPU if present) |
| `--offline` | off | Use only the cached model, never network |
| `--timing` | `words` | Cue times from per-word timestamps (accurate starts, ≥80ms gap, ≥0.9s on screen). `segments` = raw Whisper segment times (often back-to-back/wrong) |
| `--overwrite` | off | Overwrite existing output |
| `--output-dir` | next to audio | Folder for output files |
| `--output-format` | `srt` | `srt`, `vtt`, or `txt` (plain transcript, one cue per line) |
| `--beam-size` | `5` | Beam search width (accuracy vs speed) |
| `--jobs` | `1` | Parallel worker processes for batches (each loads its own model copy) |
| `--audio-mode` | `none` | `quiet` = boost low-volume speech + sensitive VAD; `noisy` = light denoise + normalization for crowded places; `movie` = dynamics compression + high-pass/denoise + deterministic decoding for film/TV mixes |

German quality/speed on CPU: `small` = fast/ok, `medium` = good,
`large-v3-turbo` = best balance, `large-v3` = best but slow.

## Persian

Use the Persian fine-tune (givia model, CTranslate2 int8 conversion) — far
better for Persian than stock Whisper, and already downloaded/cached here:

```powershell
.\.venv\Scripts\python.exe audio_to_srt.py yourfile.mp4 --model Abol0pati/whisper-large-v3-turbo-persian-ct2 --language fa --compute int8_float16
```

Stock multilingual models also support `--language fa` / `--language en`,
but with noticeably worse Persian accuracy. For English just use
`--language en` with the default model.

## Supported input

`.mp3 .m4a .wav .ogg .flac .aac .opus .mp4 .mkv` — a folder argument
transcribes every supported file in it.

## Development / tests

Logic-only tests (command building, log parsers, mixed-mode chunking,
trilingual string completeness, settings round-trip) run without GPU,
model downloads or a display:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
