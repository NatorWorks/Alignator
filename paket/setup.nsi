; Setup.exe für Windows 10/11, 32 und 64 Bit (wählt selbst). Installiert ohne Administratorrechte.
Unicode true
!include "MUI2.nsh"
!include "x64.nsh"
!include "FileFunc.nsh"
!define KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\Alignator"
Name "Alignator"
OutFile "${OUT}"
InstallDir "$LOCALAPPDATA\Programs\Alignator"
RequestExecutionLevel user
SetCompressor /SOLID lzma
VIProductVersion "${VERSION4}"
VIAddVersionKey /LANG=1031 "ProductName" "Alignator"
VIAddVersionKey /LANG=1031 "FileDescription" "Alignator Setup"
VIAddVersionKey /LANG=1031 "CompanyName" "Sascha Pape"
VIAddVersionKey /LANG=1031 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=1031 "LegalCopyright" "© 2026 Sascha Pape"
!define MUI_ICON "${SRC64}/alignator.ico"
!define MUI_UNICON "${SRC64}/alignator.ico"
!define MUI_FINISHPAGE_RUN "$INSTDIR\python\pythonw.exe"
!define MUI_FINISHPAGE_RUN_PARAMETERS "-I -m alignator"
!define MUI_FINISHPAGE_RUN_TEXT "Alignator starten"
!define MUI_FINISHPAGE_TEXT "Verknüpfungen liegen auf dem Desktop und im Startmenü.$\r$\n$\r$\nFür die Taskleiste: Alignator starten, das Symbol unten mit der rechten Maustaste anklicken und „An Taskleiste anheften“ wählen."
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "German"

Section
  ; Vorgänger "Sternstapler" entfernen, falls vorhanden
  ${If} ${FileExists} "$LOCALAPPDATA\Programs\Sternstapler\Deinstallieren.exe"
    ExecWait '"$LOCALAPPDATA\Programs\Sternstapler\Deinstallieren.exe" /S'
  ${EndIf}
  ; alte Programmdateien entfernen, damit bei Updates nichts Veraltetes übrig bleibt
  ; Erst umbenennen: Läuft Alignator noch, scheitert das, und die alte Fassung bleibt unbeschädigt
  RMDir /r "$INSTDIR\python.alt"
  StrCpy $3 0
  ${While} ${FileExists} "$INSTDIR\python\pythonw.exe"
    ClearErrors
    Rename "$INSTDIR\python" "$INSTDIR\python.alt"
    ${If} ${Errors}
      IntOp $3 $3 + 1
      ${If} $3 > 15
        MessageBox MB_ICONSTOP "Bitte Alignator zuerst beenden und das Setup erneut starten." /SD IDOK
        Abort
      ${EndIf}
      Sleep 1000
    ${EndIf}
  ${EndWhile}
  RMDir /r "$INSTDIR\python.alt"
  SetOutPath "$INSTDIR"
  ${If} ${RunningX64}
    File /r "${SRC64}/*"
  ${Else}
    File /r "${SRC32}/*"
  ${EndIf}
  WriteUninstaller "$INSTDIR\Deinstallieren.exe"
  ; Eigener Name für das Symbol der Verknüpfungen: Windows hat sich zum alten Pfad manchmal ein leeres Bild gemerkt
  CopyFiles /SILENT "$INSTDIR\alignator.ico" "$INSTDIR\alignator-symbol.ico"
  CreateShortcut "$DESKTOP\Alignator.lnk" "$INSTDIR\python\pythonw.exe" "-I -m alignator" "$INSTDIR\alignator-symbol.ico"
  CreateShortcut "$SMPROGRAMS\Alignator.lnk" "$INSTDIR\python\pythonw.exe" "-I -m alignator" "$INSTDIR\alignator-symbol.ico"
  WriteRegStr HKCU "${KEY}" "DisplayName" "Alignator"
  WriteRegStr HKCU "${KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${KEY}" "Publisher" "Sascha Pape"
  WriteRegStr HKCU "${KEY}" "DisplayIcon" "$INSTDIR\alignator-symbol.ico"
  WriteRegStr HKCU "${KEY}" "UninstallString" '"$INSTDIR\Deinstallieren.exe"'
  WriteRegStr HKCU "${KEY}" "QuietUninstallString" '"$INSTDIR\Deinstallieren.exe" /S'
  WriteRegStr HKCU "${KEY}" "InstallLocation" "$INSTDIR"
  ${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
  WriteRegDWORD HKCU "${KEY}" "EstimatedSize" $0
  WriteRegDWORD HKCU "${KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${KEY}" "NoRepair" 1
  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0x1000, p 0, p 0)'   ; Symbole neu laden
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\Alignator.lnk"
  Delete "$SMPROGRAMS\Alignator.lnk"
  ${If} ${FileExists} "$INSTDIR\python\pythonw.exe"
    RMDir /r "$INSTDIR\python"
  ${EndIf}
  Delete "$INSTDIR\alignator.ico"
  Delete "$INSTDIR\alignator-symbol.ico"
  Delete "$INSTDIR\LIESMICH.txt"
  Delete "$INSTDIR\AENDERUNGEN.txt"
  Delete "$INSTDIR\LICENSE.txt"
  Delete "$INSTDIR\QUELLEN.txt"
  RMDir /r "$INSTDIR\lizenzen"
  Delete "$INSTDIR\Deinstallieren.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${KEY}"
  MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "Auch deine Einstellungen, das Gelernte und geladene KI-Dateien löschen?$\r$\n$\r$\nFotos und gestapelte Bilder bleiben in jedem Fall erhalten." /SD IDNO IDNO behalten
    RMDir /r "$APPDATA\alignator"
    RMDir /r "$LOCALAPPDATA\alignator-modelle"
  behalten:
SectionEnd
