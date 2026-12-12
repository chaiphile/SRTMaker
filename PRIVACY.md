# Privacy

SRTMaker is offline-first by design.

- **Your audio/video and transcripts never leave your device.** There is
  no telemetry, analytics, crash-reporting server, account system, or ad
  code in SRTMaker.
- Settings (including the list of recently used file paths) are stored
  locally in `srtmaker_settings.json` — next to the program in portable
  use, or under `%LOCALAPPDATA%\SRTMaker\` for the installed build.
- The only network activity:
  1. **First-run model download** from Hugging Face (discloses your IP
     address and the model you chose to Hugging Face's CDN). Models are
     then cached locally.
  2. **Optional mirror**: you may point downloads at a community mirror
     (`HF_ENDPOINT`, e.g. `https://hf-mirror.com`) in Advanced Settings.
  3. Source installs (`SRTMaker.bat`) pip-install dependencies once.
- The **Offline only** toggle (and `--offline`) prevents all network use:
  only already-cached models are used.
- Support: use *Copy diagnostic info* / paste from the log yourself —
  SRTMaker never sends diagnostics anywhere on its own. Please never
  attach private recordings to bug reports.
