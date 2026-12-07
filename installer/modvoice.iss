; Inno Setup 6: instalador do KALASH ModVoice (gera installer\Output\ModVoice-Setup.exe)
#define AppVer "0.2.0"

[Setup]
AppId={{6B0E4C1E-7C2B-4E5D-9A51-4D0A4B1D6C01}
AppName=KALASH ModVoice
AppVersion={#AppVer}
AppPublisher=KALASH
DefaultDirName={autopf}\KALASH ModVoice
DefaultGroupName=KALASH ModVoice
OutputBaseFilename=ModVoice-Setup-{#AppVer}
Compression=lzma2/ultra64
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
DiskSpanning=no
WizardStyle=modern

[Languages]
Name: "pt"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"

[Tasks]
Name: "vbcable"; Description: "Instalar microfone virtual VB-CABLE (VB-Audio, donationware: vb-cable.com)"; GroupDescription: "Microfone virtual:"
Name: "desktopicon"; Description: "Criar atalho na área de trabalho"; GroupDescription: "Atalhos:"

[Files]
Source: "..\dist\ModVoice\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "redist\vbcable\*"; DestDir: "{tmp}\vbcable"; Flags: recursesubdirs deleteafterinstall; Tasks: vbcable
Source: "..\docs\CREDITOS.md"; DestDir: "{app}"

[Icons]
Name: "{group}\KALASH ModVoice"; Filename: "{app}\ModVoice.exe"
Name: "{autodesktop}\KALASH ModVoice"; Filename: "{app}\ModVoice.exe"; Tasks: desktopicon

[Run]
; Instalação silenciosa do driver (permitida pela VB-Audio no modelo donationware com crédito)
Filename: "{tmp}\vbcable\VBCABLE_Setup_x64.exe"; Parameters: "-i -h"; StatusMsg: "Instalando VB-CABLE..."; Flags: waituntilterminated; Tasks: vbcable
Filename: "{app}\ModVoice.exe"; Description: "Abrir o ModVoice"; Flags: nowait postinstall skipifsilent
