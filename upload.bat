
@echo off
setlocal

cd /d F:\video_ocr

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set TIMESTAMP=%%i

echo.
echo ===== ADD =====
git add -A

echo.
echo ===== STATUS =====
git status

echo.
echo ===== CHECK STAGED =====
git diff --cached --quiet

if errorlevel 1 (
    echo.
    echo ===== COMMIT =====
    git commit -m "%TIMESTAMP%"
    if errorlevel 1 goto ERROR
) else (
    echo.
    echo No new changes to commit.
)

echo.
echo ===== PUSH =====
git push
if errorlevel 1 goto ERROR

echo.
echo ===== DONE =====
pause
exit /b 0

:ERROR
echo.
echo ===== ERROR =====
pause
exit /b 1
