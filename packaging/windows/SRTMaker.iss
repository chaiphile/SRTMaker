; Inno Setup installer for SRTMaker (Windows x64, per-user, no admin needed).
; Build the PyInstaller onedir folder first (packaging\build_installer.ps1),
; then compile: ISCC.exe /DAppVersion=1.6.0 SRTMaker.iss
#ifndef AppVersion
  #define AppVersion "1.6.0"
#endif

[Setup]
AppId={{8E52F6A4-3C2D-4B73-9A1F-5C6D7E8F9012}
AppName=SRTMaker
AppVersion={#AppVersion}
AppPublisher=SRTMaker contributors
DefaultDirName={localappdata}\Programs\SRTMaker
DefaultGroupName=SRTMaker
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
LicenseFile=..\..\LICENSE
OutputDir=..\..\dist
OutputBaseFilename=SRTMaker-{#AppVersion}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayName=SRTMaker

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "de"; MessagesFile: "compiler:Languages\German.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\..\dist\SRTMaker\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\SRTMaker"; Filename: "{app}\SRTMaker.exe"
Name: "{group}\Uninstall SRTMaker"; Filename: "{uninstallexe}"
Name: "{autodesktop}\SRTMaker"; Filename: "{app}\SRTMaker.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\SRTMaker.exe"; Description: "Launch SRTMaker"; Flags: nowait postinstall skipifsilent
