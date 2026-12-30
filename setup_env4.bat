@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "UPDATE_LOCK="
if "%~1"=="--help" goto usage
if "%~1"=="--update-lock" set "UPDATE_LOCK=1"
if not "%~1"=="" if not defined UPDATE_LOCK goto badargs
if not "%~2"=="" goto badargs
if not defined UPDATE_LOCK if not exist "requirements-lock-windows.txt" (
  echo ERROR: requirements-lock-windows.txt missing. Use --update-lock to resolve new versions.
  exit /b 1
)
set "PY=%CD%\env4\Scripts\python.exe"
if exist "%PY%" goto verify
py -3.11 -c "import sys; assert sys.version_info[:2] == (3,11)" || goto missing
py -3.11 -m venv env4 || goto fail
:verify
"%PY%" -c "import sys; assert sys.version_info[:2] == (3,11)" || goto fail
"%PY%" -m pip install --upgrade pip setuptools wheel || goto fail
if defined UPDATE_LOCK (
  "%PY%" -m pip install --upgrade -r requirements.txt || goto fail
) else (
  "%PY%" -m pip install -r requirements-lock-windows.txt || goto fail
)
"%PY%" -m pip check || goto fail
"%PY%" step0b_verify_env4.py || goto fail
if defined UPDATE_LOCK (
  "%PY%" -m pip freeze > requirements-lock-windows.txt.tmp || goto fail
  move /y requirements-lock-windows.txt.tmp requirements-lock-windows.txt >nul || goto fail
)
echo Environment ready. Activate with: env4\Scripts\activate.bat
exit /b 0
:usage
echo Usage: setup_env4.bat [--update-lock]
echo Default: install the saved Windows lock without replacing it.
echo --update-lock: resolve current direct requirements and replace the lock after verification.
exit /b 0
:badargs
echo Usage: setup_env4.bat [--update-lock]
exit /b 2
:missing
echo Python 3.11 is required. Install from python.org or run winget install -e --id Python.Python.3.11
exit /b 1
:fail
echo Setup failed. See the error above. Existing env4 and the previous lock were not deleted.
exit /b 1
