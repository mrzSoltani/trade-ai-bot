@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"

if /I "%~1"=="app" (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\stop-all.ps1" -KeepMongoDB
) else if /I "%~1"=="preview" (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\stop-all.ps1" -WhatIf
) else (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\stop-all.ps1"
)

exit /b %errorlevel%
