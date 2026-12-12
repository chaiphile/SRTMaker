# FFmpeg / PyAV packaging decision

PyAV's source is BSD-3-Clause, but its PyPI wheels bundle FFmpeg built
with `--enable-gpl` components (libx264/libx265). SRTMaker cannot drop
PyAV: faster-whisper requires it to decode audio/video.

Decision for the Windows installer: **ship the PyAV wheel as-is with full
GPL compliance paperwork** —

- SRTMaker's own source is published (MIT) in this repository; each
  installer release corresponds to a git tag, which serves as the
  corresponding-source offer for the combined binary.
- `THIRD_PARTY_LICENSES.md` in the installer states the effective
  LGPLv2.1+/GPLv2+ status of the bundled FFmpeg and links the sources.

Alternative considered: rebuild PyAV against LGPL-only FFmpeg (no
x264/x265). SRTMaker only *decodes*, so this would work, but it adds a
heavy custom build of FFmpeg + PyAV to every release. Revisit only if a
downstream consumer needs a permissive-only binary.

Never describe the installer binary itself as "MIT" without qualification:
SRTMaker (MIT) + third-party components under their own licenses.
