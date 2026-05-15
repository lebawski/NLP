@echo off
title NLP Project Launcher
echo =====================================================
echo   NLP Airline Reviews -- Phase 3 Full Stack
echo =====================================================
echo.
echo [1/2] Starting FastAPI backend on http://127.0.0.1:8000 ...
start "NLP Backend" cmd /k "cd /d "%~dp0backend" && python -m uvicorn app.main:app --reload --port 8000"
echo [2/2] Starting React frontend on http://localhost:5173 ...
start "NLP Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"
echo.
echo   Backend  : http://127.0.0.1:8000
echo   API docs : http://127.0.0.1:8000/docs
echo   Frontend : http://localhost:5173
echo.
timeout /t 5 /nobreak ^> nul
start http://localhost:5173
