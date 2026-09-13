@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"

if /I "%~1"=="status" (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\start-all.ps1" -Status
) else if /I "%~1"=="full" (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\start-all.ps1" -FullResearch
) else if /I "%~1"=="core" (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\start-all.ps1" -SkipAutomation
) else (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\start-all.ps1"
)

exit /b %errorlevel%
