# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir build: SRTMaker.exe (windowed GUI) + SRTMakerBackend.exe
(console, audio_to_srt.py) sharing one _internal folder. CPU-only: torch,
transformers and the NVIDIA CUDA wheels are explicitly excluded — CUDA is an
optional add-on (see docs/NVIDIA_REDIST.md), PyTorch is a conversion tool only.
"""
import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve().parents[1]
VERSION = re.search(r'^VERSION = "([^"]+)"',
                    (ROOT / "srtmaker.py").read_text(encoding="utf-8"), re.M).group(1)

datas, binaries, hidden = [], [], []
tk_datas, tk_binaries, tk_hidden = collect_all("tkinterdnd2")
datas += tk_datas
binaries += tk_binaries
hidden += tk_hidden
datas += collect_data_files("faster_whisper")  # includes silero_vad_v6.onnx (VAD)
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("av")
binaries += collect_dynamic_libs("onnxruntime")
try:
    binaries += collect_dynamic_libs("sherpa_onnx")
    hidden.append("sherpa_onnx")
except Exception:
    pass  # diarization is optional; app runs without sherpa-onnx
for name in ("languages.json", "LICENSE", "THIRD_PARTY_LICENSES.md", "PRIVACY.md"):
    datas.append((str(ROOT / name), "."))
hidden += ["language_profiles", "cues", "editor", "packs", "diarize",
           "faster_whisper", "ctranslate2", "av", "onnxruntime", "sentencepiece"]

EXCLUDES = ["torch", "transformers", "nvidia", "nvidia_cublas_cu12",
            "nvidia_cuda_runtime_cu12", "matplotlib", "pandas", "IPython"]


def _analysis(entry):
    return Analysis([str(ROOT / entry)], pathex=[str(ROOT)],
                    binaries=binaries, datas=datas, hiddenimports=hidden,
                    excludes=EXCLUDES)


gui = _analysis("srtmaker.py")
backend = _analysis("audio_to_srt.py")

gui_pyz = PYZ(gui.pure, gui.zipped_data)
gui_exe = EXE(gui_pyz, gui.scripts, [], exclude_binaries=True,
              name="SRTMaker", console=False, upx=False)

backend_pyz = PYZ(backend.pure, backend.zipped_data)
backend_exe = EXE(backend_pyz, backend.scripts, [], exclude_binaries=True,
                  name="SRTMakerBackend", console=True, upx=False)

coll = COLLECT(gui_exe, backend_exe, gui.binaries, gui.datas,
               backend.binaries, backend.datas,
               strip=False, upx=False, name="SRTMaker")
