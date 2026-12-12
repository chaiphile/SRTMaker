# Contributing to SRTMaker

Thank you! SRTMaker is free and open-source (MIT). Windows is the
supported platform; the GUI is Tkinter (Python standard library).

## Development setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests are logic-only: no GPU, no model downloads, no display needed.
Please keep new logic testable that way (pure functions, synthetic data).

## Guidelines

- Keep the backend (`audio_to_srt.py`) usable as a standalone CLI.
- GUI strings live in the `STRINGS` dict in `srtmaker.py` (English,
  Deutsch, فارسی). **Every new string must be added to all three
  languages**, preserving `{placeholders}`; the test suite enforces
  key/placeholder parity. For a new UI language, copy the English block
  and update `UI_LANGUAGES` + `TestI18n` deliberately.
- Never commit media files, transcripts, settings, or model downloads
  (see `.gitignore`). Small synthetic test fixtures generated in code
  are fine; binary fixtures are not.
- New dependencies must be MIT/BSD/Apache-compatible for bundling —
  check `THIRD_PARTY_LICENSES.md` and add an entry when adding one.
  PyTorch is a maintainer-only conversion tool, never a runtime dep.
- Bump `VERSION` in `srtmaker.py`, the README heading, and
  `CHANGELOG.md` together.
- Commit messages: imperative, scoped, e.g. `Add X (SRTMaker 1.6.0)`.

## Reporting bugs

Include SRTMaker version, your preset/model/device settings, and the
relevant log lines. **Do not attach private audio/video** — describe
the input (format, length, language) instead.
