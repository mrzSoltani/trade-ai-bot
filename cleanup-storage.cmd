@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
set "NODE=%ProgramFiles%\nodejs\node.exe"
if not exist "%NODE%" set "NODE=node"

if /I "%~1"=="apply" (
  "%NODE%" "%ROOT%node_modules\tsx\dist\cli.mjs" "%ROOT%scripts\storage-maintenance.ts" --apply
) else (
  "%NODE%" "%ROOT%node_modules\tsx\dist\cli.mjs" "%ROOT%scripts\storage-maintenance.ts"
)

exit /b %errorlevel%
