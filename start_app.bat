@echo off
rem Start the app (research prototype, not a medical diagnosis).
cd /d "%~dp0"
if exist C:\ov\Scripts\activate.bat (call C:\ov\Scripts\activate.bat) else (call .venv\Scripts\activate.bat)
streamlit run app\app.py
pause
