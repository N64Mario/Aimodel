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
exit /b %ERRORLEVEL%
