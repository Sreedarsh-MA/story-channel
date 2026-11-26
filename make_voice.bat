@echo off
setlocal
if "%VOICE_PYTHON%"=="" set VOICE_PYTHON=%APPDATA%\VoiceStudio\runtime\project\.venv\Scripts\python.exe
if not exist "%VOICE_PYTHON%" (
  echo Voice Studio runtime not found.
  echo Set VOICE_PYTHON to the python.exe in its venv and run again.
  exit /b 1
)
"%VOICE_PYTHON%" "%~dp0make_voice.py" %*
