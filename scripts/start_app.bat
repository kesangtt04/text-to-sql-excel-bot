@echo off
chcp 65001 >nul 2>&1
echo ====================================
echo  Text-to-SQL FastAPI App
echo ====================================
echo.
echo Server se chay tai: http://127.0.0.1:8000
echo Mo trinh duyet truy cap: http://127.0.0.1:8000
echo.
echo De dung server: nhan Ctrl+C hoac dong cua so nay.
echo.
echo NOTE: Khong dong cua so nay khi muon tiep tuc chay!
echo.
.venv\Scripts\activate
uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
