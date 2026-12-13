; AI Presenter installer (Inno Setup 6). Built by installer/build.ps1 (docs/PACKAGING.md).
; Small: the app's code, uv and the virtual camera. Python is set up during install; the big AI
; parts (~4 GB) download on the first start (launcher.pyw), so updates stay small too.
; Per-user install: no admin rights needed (the virtual camera asks once, from the app).

#ifndef AppVersion
  #define AppVersion "0.2.0"
#endif
#ifndef StageDir
  #define StageDir "stage"
#endif

[Setup]
AppId={{87B14316-7AC7-4F8D-BC59-DC01CB596CB4}
AppName=AI Presenter
AppVersion={#AppVersion}
AppPublisher=AI Presenter
DefaultDirName={localappdata}\Programs\AI Presenter
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=output
OutputBaseFilename=AI-Presenter-Setup-{#AppVersion}
SetupIconFile={#StageDir}\app\assets\app.ico
UninstallDisplayIcon={app}\app\assets\app.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
CloseApplications=yes

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userdesktop}\AI Presenter"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\launcher.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\app\assets\app.ico"
Name: "{userprograms}\AI Presenter"; Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\launcher.pyw"""; WorkingDir: "{app}"; IconFilename: "{app}\app\assets\app.ico"
Name: "{userprograms}\AI Presenter user guide"; Filename: "{app}\docs\USER_GUIDE.md"

[Run]
Filename: "{app}\prepare.cmd"; StatusMsg: "Setting up Python (about 1 minute)…"; Flags: runhidden waituntilterminated
Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\launcher.pyw"""; WorkingDir: "{app}"; Description: "Start AI Presenter now (downloads the AI parts the first time)"; Flags: postinstall nowait skipifsilent

[UninstallRun]
; remove the virtual camera if this copy registered it (asks for admin rights only then)
Filename: "{app}\.venv\Scripts\pythonw.exe"; Parameters: """{app}\uninstall_vcam.py"""; WorkingDir: "{app}"; Flags: runhidden waituntilterminated; RunOnceId: "RemoveVirtualCamera"

[UninstallDelete]
; everything the installer or the first start created inside the program folder
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\uv-cache"
Type: files; Name: "{app}\prepare.log"
Type: files; Name: "{app}\install-error.log"
; Your characters, voices and settings in %LOCALAPPDATA%\AIPresenter are kept.

[Code]
// The desktop icon needs the environment prepare.cmd makes: say so plainly if it failed,
// instead of leaving an icon that does nothing.
procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and not FileExists(ExpandConstant('{app}\.venv\Scripts\pythonw.exe')) then
    MsgBox('AI Presenter could not finish setting up Python. Please check your internet ' +
      'connection and run the installer again. Details: ' + ExpandConstant('{app}\prepare.log'),
      mbError, MB_OK);
end;
