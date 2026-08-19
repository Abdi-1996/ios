@echo off
setlocal
cd /d "%~dp0"

if not exist .env (
  echo Create .env first: copy .env.example .env
  pause
  exit /b 1
)

if not exist .venv\Scripts\python.exe (
  py -3.12 -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --env-file .env
