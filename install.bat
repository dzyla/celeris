@echo off
rem Copyright (c) 2026 Dawid Zyla. Part of Celeris.
rem SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
rem Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
rem terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

rem Windows: double-click this file to install Celeris. It runs install.ps1 (next to it) with PowerShell.
rem Options for the installer go after the name in a terminal, for example:  install.bat --help
setlocal DisableDelayedExpansion
if not exist "%~dp0install.ps1" (
    echo Unpack the zip first: right-click it, choose Extract All, then double-click install.bat in the unpacked folder.
    pause
    exit /b 1
)
rem UTF-8 output, so the installer's check marks and boxes show correctly; the window's code page is put back at the end.
rem The code page is the last word of chcp's answer ("Active code page: 850." in some languages: ~n drops the dot).
set "CELERIS_CODE_PAGE="
for /f "tokens=*" %%a in ('chcp') do for %%b in (%%a) do set "CELERIS_CODE_PAGE=%%~nb"
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
rem The installer opens a window of its own (install.bat --text stays here). It makes this file when its result was read there.
if not defined CELERIS_INSTALL_WINDOW set CELERIS_INSTALL_WINDOW=1
set "CELERIS_INSTALL_SHOWN=%TEMP%\celeris-install-%RANDOM%%RANDOM%.shown"
rem Started by a double-click (cmd /c ...): this terminal is the installer's alone and may be put down to the taskbar.
rem Delayed expansion reads the command line safely whatever characters the folder name holds.
set "CELERIS_INSTALL_ALONE="
setlocal EnableDelayedExpansion
set "CELERIS_CMDLINE=!cmdcmdline!"
set "CELERIS_CMDLINE_C=0"
if /i not "!CELERIS_CMDLINE:/c=!"=="!CELERIS_CMDLINE!" set "CELERIS_CMDLINE_C=1"
endlocal & set "CELERIS_INSTALL_ALONE=%CELERIS_CMDLINE_C%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set CELERIS_INSTALL_CODE=%ERRORLEVEL%
if defined CELERIS_CODE_PAGE chcp %CELERIS_CODE_PAGE% >nul
rem Started by a double-click: wait, so the window stays open until the result has been read (unless it was
rem read in the installer's own window).
setlocal EnableDelayedExpansion
if exist "!CELERIS_INSTALL_SHOWN!" (
    del "!CELERIS_INSTALL_SHOWN!"
    exit /b %CELERIS_INSTALL_CODE%
)
if "%CELERIS_INSTALL_ALONE%"=="1" pause
exit /b %CELERIS_INSTALL_CODE%
