@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "BOOT=%V16_BOOTSTRAP_PYTHON%"
if defined BOOT goto run
if exist "%CD%\env4\Scripts\python.exe" set "BOOT=%CD%\env4\Scripts\python.exe"
if defined BOOT goto run
py -3.11 "%CD%\reproducibility\environment_v16.py" setup %*
exit /b %errorlevel%
:run
"%BOOT%" "%CD%\reproducibility\environment_v16.py" setup %*
exit /b %errorlevel%
