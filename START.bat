@echo off
setlocal
cd /d "%~dp0"
title VERDIA AI
set "OLLAMA_NO_CLOUD=1"
if exist "venv\.ready" goto :models

echo First run: installing. This needs internet and downloads several GB.
set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
py -3.12 -c "pass" >nul 2>nul && set "PY=py -3.12" && goto :venv
if exist "%PY%" set PY="%PY%" && goto :venv
winget install -e --id Python.Python.3.12 --scope user || goto :nopython
if not exist "%PY%" goto :nopython
set PY="%PY%"
:venv
%PY% -m venv venv || goto :fail
venv\Scripts\python.exe -m pip install --upgrade pip || goto :fail
venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail
echo ready> venv\.ready

:models
if exist "models\all-MiniLM-L6-v2\modules.json" goto :ollama
venv\Scripts\python.exe download_models.py || goto :fail

:ollama
set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if exist "%OLLAMA%" goto :serve
set "OLLAMA=ollama"
where ollama >nul 2>nul && goto :serve
winget install -e --id Ollama.Ollama || goto :noollama
set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not exist "%OLLAMA%" goto :noollama

:serve
setx OLLAMA_NO_CLOUD 1 >nul
"%OLLAMA%" list >nul 2>nul && goto :pull
start "Ollama server" /min "%OLLAMA%" serve
timeout /t 8 /nobreak >nul
:pull
"%OLLAMA%" list | findstr /b /c:"llama3.2" >nul && goto :run
"%OLLAMA%" pull llama3.2 || goto :fail

:run
echo Starting VERDIA AI. Keep this window open. Your browser will open shortly.
venv\Scripts\python.exe -m streamlit run app.py
pause
exit /b 0

:nopython
echo Could not install Python. Install Python 3.12 from https://www.python.org/downloads/ then run START.bat again.
goto :end
:noollama
echo Could not install Ollama. Install it from https://ollama.com/download then run START.bat again.
goto :end
:fail
echo Something failed. Copy the messages above and see Troubleshooting in README.md
:end
pause
exit /b 1
