<#
.SYNOPSIS
  Build the SRTMaker Windows installer (CPU-only onedir via PyInstaller,
  portable zip, and Inno Setup setup.exe when ISCC is available).
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File packaging\build_installer.ps1
#>
param([switch]$SkipDeps)
$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "venv python not found: $Py (create .venv first)" }

$Version = .\.venv\Scripts\python.exe -c "import srtmaker; print(srtmaker.VERSION)"
Write-Host "==> SRTMaker $Version (Windows x64, CPU onedir)"

if (-not $SkipDeps) {
  Write-Host "==> Installing runtime + build dependencies into .venv"
  & $Py -m pip install -q -r requirements-cpu.txt -r requirements-build.txt
  if ($LASTEXITCODE -ne 0) { throw "pip install failed" }
}

Write-Host "==> Unit tests"
& $Py -m unittest discover -s tests
if ($LASTEXITCODE -ne 0) { throw "tests failed" }

Write-Host "==> PyInstaller onedir (CPU)"
& $Py -m PyInstaller --noconfirm --clean packaging\pyinstaller\srtmaker.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
$DistDir = Join-Path $Root "dist\SRTMaker"
if (-not (Test-Path (Join-Path $DistDir "SRTMaker.exe"))) { throw "SRTMaker.exe missing" }
if (-not (Test-Path (Join-Path $DistDir "SRTMakerBackend.exe"))) { throw "SRTMakerBackend.exe missing" }
if (Test-Path (Join-Path $DistDir "_internal\torch")) { throw "torch leaked into bundle!" }

Write-Host "==> Smoke test: frozen backend --help"
& (Join-Path $DistDir "SRTMakerBackend.exe") --help | Out-Null
if ($LASTEXITCODE -ne 0) { throw "backend smoke test failed" }

$Zip = Join-Path $Root "dist\SRTMaker-$Version-windows-x64-portable.zip"
Write-Host "==> Portable zip -> $Zip"
Compress-Archive -Path (Join-Path $DistDir "*") -DestinationPath $Zip -CompressionLevel Optimal -Force

$Iscc = @(
  "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
  "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
  "C:\Program Files\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Iscc) { $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue; if ($cmd) { $Iscc = $cmd.Source } }
if ($Iscc) {
  Write-Host "==> Inno Setup -> setup.exe ($Iscc)"
  & $Iscc "/DAppVersion=$Version" "packaging\windows\SRTMaker.iss"
  if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
} else {
  Write-Warning "ISCC.exe (Inno Setup) not found - skipping setup.exe; portable zip only. Install Inno Setup 6 or: winget install JRSoftware.InnoSetup"
}

Write-Host "==> SHA256SUMS.txt"
$Sums = Join-Path $Root "dist\SHA256SUMS.txt"
Get-ChildItem (Join-Path $Root "dist") -File | Where-Object Name -ne "SHA256SUMS.txt" |
  ForEach-Object { $h = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(); "$h  $($_.Name)" } |
  Set-Content -Encoding ascii $Sums
Get-ChildItem (Join-Path $Root "dist") -File | ForEach-Object {
  "{0,-55} {1,8:N1} MB" -f $_.Name, ($_.Length / 1MB)
}
Write-Host "Done. Artifacts in dist\"
