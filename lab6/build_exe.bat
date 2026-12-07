@echo off
chcp 65001 >nul
cd /d %~dp0\src
pip install -r ..\requirements.txt
pyinstaller --noconfirm main.spec
echo Готово: src\dist\main.exe
dist\main.exe --smoke-test
pause
