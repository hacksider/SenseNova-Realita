@echo off
setlocal EnableExtensions DisableDelayedExpansion
call "%~dp0run.bat" --voice %*
set "RESULT=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %RESULT%
