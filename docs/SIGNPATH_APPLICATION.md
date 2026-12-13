# SignPath Foundation application — SRTMaker (ready to paste)

Prepared for submission at <https://about.signpath.io/public-signing>
(SignPath Foundation — free Authenticode signing for open-source projects).

**Status:** the public repository already exists (see §1). No SignPath or
GitHub account was created and no credentials were entered while preparing
this packet — the account creation, sign-in, and submission in §2 must be
done personally by the maintainer.

> **Known blocker (found on first publication, 2026-12-12):** the
> tag-triggered "Build installer" run for `v1.6.0`
> (<https://github.com/chaiphile/SRTMaker/actions/runs/49041616199>)
> **failed** after PyInstaller + portable zip succeeded, at the Inno
> Setup step: Inno Setup 6.7.1 on `windows-latest` rejects
> `ArchitectureInstallIn64BitMode` (`packaging/windows/SRTMaker.iss`
> line 23) as an unrecognized `[Setup]` directive. Fix that line to the
> current Inno Setup 6.7 directive names, verify `ISCC.exe` compiles
> cleanly, and get a green "Build installer" run (setup exe + portable
> zip + `SHA256SUMS.txt` artifacts, and a GitHub Release on tag push)
> **before** submitting this application — SignPath signs CI artifacts,
> and there is currently no CI-built setup exe to sign. The test-only
> `CI` workflow passed on both `main` and `v1.6.0`.

---

## 1. Application fields (copy-paste)

**Project name**

```
SRTMaker
```

**Short description**

```
SRTMaker is a free, offline Windows desktop app that transcribes audio and
video files into .srt/.vtt/txt subtitles locally, using faster-whisper
(OpenAI Whisper on CTranslate2). No cloud, no API keys, no telemetry.
```

**Project details / why code signing is requested**

```
SRTMaker is a Python (Tkinter GUI + CLI backend) desktop application for
Windows x64. Users drag audio/video files (.mp3 .m4a .wav .ogg .flac .aac
.opus .mp4 .mkv) onto the app and get subtitle files next to the media,
entirely offline after a one-time model download from Hugging Face (model
weights are never bundled). Unsigned installers trigger Windows
SmartScreen / "unknown publisher" warnings that frighten non-technical
users — exactly the audience for a subtitle tool — so we request
Foundation signing for the CI-built installer.

Maintainer: SRTMaker contributors (GitHub @chaiphile)
Maintainer contact email: <FILL IN BEFORE SUBMITTING — a monitored email
you control; SignPath reviewers will use it>
```

**Public repository**

```
https://github.com/chaiphile/SRTMaker
```

Public repo, default branch `main`, latest release tag `v1.6.0`
(commit `fd07775`). The published tree is the clean public history only —
no media/subtitle files are tracked in git.

**License (OSI-approved)**

```
MIT License — https://github.com/chaiphile/SRTMaker/blob/main/LICENSE
```

Note for the reviewer: the `LICENSE` file is the standard MIT text plus a
short closing note clarifying third-party licensing (GitHub therefore
classifies the repo license as "Other" in its API — the MIT text itself is
at the link above).

SRTMaker's own code is MIT. Bundled/downloaded third-party components keep
their own licenses (see `THIRD_PARTY_LICENSES.md` in the repo; e.g. the
PyAV/FFmpeg effective LGPLv2.1+/GPLv2+ status is documented in
`docs/FFMPEG_PACKAGING.md`). The default CPU installer contains no NVIDIA
proprietary files.

**Build automation (fully automated CI — no manual/local builds to sign)**

```
GitHub Actions workflow `.github/workflows/build.yml` ("Build installer")
on `windows-latest`, triggered on `workflow_dispatch` and on pushes of
`v*` tags:

1. `actions/checkout@v4`, `actions/setup-python@v5` (Python 3.12)
2. Create `.venv`; install `requirements-cpu.txt` + `requirements-build.txt`
3. Install Inno Setup (`choco install innosetup`)
4. Run `packaging\build_installer.ps1 -SkipDeps`, which:
   - runs the unit tests (`python -m unittest discover -s tests`),
   - freezes the app with PyInstaller in onedir mode
     (`packaging/pyinstaller/srtmaker.spec` → `SRTMaker.exe` +
     `SRTMakerBackend.exe`),
   - smoke-tests the frozen backend (`--help`),
   - builds the portable zip,
   - compiles the Inno Setup installer (`packaging/windows/SRTMaker.iss`),
   - writes `dist/SHA256SUMS.txt`.
5. Uploads `dist/*` as a workflow artifact; on `v*` tags it also publishes
   a GitHub Release with the setup exe, portable zip, and SHA256SUMS.txt.

A separate CI workflow (`.github/workflows/ci.yml`) runs the unit tests on
every push and pull request.
```

**Artifacts produced by CI**

```
dist/SRTMaker-<version>-windows-x64-setup.exe   (Inno Setup installer)
dist/SRTMaker-<version>-windows-x64-portable.zip (portable build)
dist/SHA256SUMS.txt
```

**What will be signed**

```
Initially: only the Inno Setup installer produced by CI,
`SRTMaker-<version>-windows-x64-setup.exe`.

Optionally, after approval: also the two PyInstaller executables inside
the onedir/portable build, `SRTMaker.exe` and `SRTMakerBackend.exe`.

Only artifacts built by the GitHub Actions workflow above will be
submitted for signing (via the SignPath GitHub Action / API from CI, with
the token kept in a repository secret). No drivers, no locally built or
hand-uploaded binaries, and no signing key is ever held by the project.
Signing must be wired into the workflow before `SHA256SUMS.txt` is
generated and before the Release is published, so the published hashes
cover the signed files.
```

**Privacy / security notes for the reviewer**

```
Offline-first: transcription runs locally; the only network use is the
one-time model download from Hugging Face on first run (documented in
PRIVACY.md). No telemetry, no accounts, no ads. Source, build script,
Inno Setup script, and third-party license summary are all in the repo.
```

---

## 2. Manual submission steps (maintainer only)

1. Open <https://about.signpath.io/public-signing> and follow its
   "apply / get started" link to SignPath.
2. Sign in (or create your SignPath account) **with your GitHub account**
   (`chaiphile`, the account that owns the public repo). Do this yourself
   in your own browser — nobody else should enter your credentials.
3. Create a SignPath **organization** (if prompted) and a **project**
   named `SRTMaker`, choosing the free Foundation / open-source option
   when asked about the plan type. Connect/authorise the GitHub
   repository `chaiphile/SRTMaker` if the wizard offers that.
4. Fill in the Foundation application form by pasting the fields from §1
   above. Replace the `<FILL IN BEFORE SUBMITTING …>` email placeholder
   with a real, monitored contact email first. Double-check the repo URL
   is the public one: <https://github.com/chaiphile/SRTMaker>.
5. Submit the application. A human reviews Foundation applications —
   expect a wait of days to a few weeks (there is no guaranteed SLA);
   watch the contact email (and SignPath/GitHub notifications) and reply
   promptly if the reviewer asks for anything.
6. Before submitting, sanity-check the CI you are pointing them at:
   open <https://github.com/chaiphile/SRTMaker/actions> and confirm a
   "Build installer" run succeeded and produced the setup exe, portable
   zip, and `SHA256SUMS.txt` artifacts. (As of the first publication this
   was **failing** on the Inno Setup directive described in the status
   note at the top — fix that first and re-run; do not submit pointing
   reviewers at a red build.)
7. After approval:
   - create the signing policy for the `SRTMaker-*-windows-x64-setup.exe`
     artifact (and, if wanted, `SRTMaker.exe` / `SRTMakerBackend.exe`),
   - add the SignPath signing step to `.github/workflows/build.yml`
     **before** the SHA256SUMS/release steps, storing the SignPath token
     as a GitHub Actions secret (never commit it),
   - cut a new test tag, then verify the published installer with
     `Get-AuthenticodeSignature` in PowerShell and a clean-Windows
     SmartScreen check before announcing it.

**Fallback:** if SignPath Foundation approval is refused or takes too
long, the fallback is Azure Trusted Signing (~$10/month) for the same
CI-produced `*-setup.exe`.
