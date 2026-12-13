@echo off
rem Run by the installer: a private Python 3.11 + an empty environment for AI Presenter.
rem The big AI parts are downloaded by launcher.pyw on the first start (with a progress window).
setlocal
set "HERE=%~dp0"
set "UV_PYTHON_INSTALL_DIR=%HERE%python"
set "UV_CACHE_DIR=%HERE%uv-cache"
set "UV_PYTHON_PREFERENCE=only-managed"
set "UV_NO_CONFIG=1"
"%HERE%uv.exe" venv --python 3.11 --allow-existing "%HERE%.venv" > "%HERE%prepare.log" 2>&1
if not errorlevel 1 exit /b 0
rem Inno Setup runs this with Windows' RedirectionGuard on: the "cpython-3.11-..." junction uv
rem makes can't be followed ("untrusted mount point", os error 448, 2026-12-12). The Python is
rem downloaded by then: make the environment from its real folder instead.
set "PY="
for /d %%D in ("%HERE%python\cpython-3.11.*-windows-x86_64-none") do set "PY=%%D\python.exe"
if not defined PY exit /b 1
echo Retrying with "%PY%" >> "%HERE%prepare.log"
"%HERE%uv.exe" venv --python "%PY%" --allow-existing "%HERE%.venv" >> "%HERE%prepare.log" 2>&1
exit /b %ERRORLEVEL%
