# NVIDIA CUDA redistribution decision

The `nvidia-cublas-cu12` / `nvidia-cuda-runtime-cu12` pip wheels are
proprietary (`LicenseRef-NVIDIA-Proprietary`). NVIDIA's CUDA Toolkit SLA
permits redistributing listed redistributable libraries (cuBLAS, cudart)
in binary form as part of your own application, subject to conditions:
only listed files, only inside a private (non-shared) application
directory, with NVIDIA copyright/EULA text included, no implied
endorsement, and customer terms at least as protective as NVIDIA's.

Decision: **the default installer is CPU-only and contains no NVIDIA
files** (route A). Rationale:

- Most target machines have no NVIDIA GPU; the wheels add ~925 MB.
- It keeps the main installer legally clean and small — right for
  low-bandwidth users.
- CPU int8 inference is fully functional.

CUDA support is an optional, separately downloaded add-on for the
Windows build. Before shipping it, verify the exact DLLs in the pinned
wheel versions against NVIDIA's redistributable list for that CUDA
version, ship the EULA text in the add-on, and install into the app's
own private folder only (PyInstaller onedir layout; never onefile).
GPU-less and macOS/Linux builds never install the wheels
(`requirements.txt` carries a `sys_platform == 'win32'` marker).
