; Inno Setup Script — builds Erteash-Stem-Extractor-Windows-Offline-Setup.exe (Zero-Models Offline Bundle)
#define MyAppName "Erteash Stem Extractor"
#define MyAppVersion "2.1.0"
#define MyAppPublisher "Erteash Studio"
#define MyAppExeName "Launch-Erteash-Stem-Extractor.vbs"
#ifndef StagingDir
#define StagingDir "..\..\dist\windows_offline_staging"
#endif

[Setup]
AppId={{8E92D9A1-4F7E-4D1B-B6B0-914A7A0B3E11}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\ErteashStemExtractor
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
OutputDir=..\..\dist
OutputBaseFilename=Erteash-Stem-Extractor-Windows-Offline-Setup
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "bootstrap.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "Launch-Erteash-Stem-Extractor.vbs"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StagingDir}\app\*"; DestDir: "{app}\app"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\runtime\*"; DestDir: "{app}\runtime"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\bin\*"; DestDir: "{app}\bin"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StagingDir}\offline\*"; DestDir: "{app}\offline"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "wscript.exe"; Parameters: """{app}\{#MyAppExeName}"""; WorkingDir: "{app}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "wscript.exe"; Parameters: """{app}\{#MyAppExeName}"""; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "wscript.exe"; Parameters: """{app}\{#MyAppExeName}"""; Description: "Launch {#MyAppName} now"; Flags: nowait postinstall skipifsilent
