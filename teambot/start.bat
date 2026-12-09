@echo off
rem Starts TeamBot and restarts it if it ever crashes. Close this window to stop the bot.
title TeamBot
cd /d "%~dp0"
if not exist config.json (
  echo config.json is missing. Copy config.example.json to config.json and fill it in. See README.md.
  pause
  exit /b 1
)
:loop
node teambot.js --config config.json
if %errorlevel%==2 (
  echo.
  echo TeamBot stopped because of a setup problem ^(see the message above^).
  pause
  exit /b 2
)
echo TeamBot stopped. Restarting in 10 seconds... ^(close this window to stop it^)
timeout /t 10 /nobreak >nul
goto loop
