@echo off
chcp 65001 >nul
cd /d %~dp0\src
pip install -r ..\requirements.txt
pip install pyinstaller
pyinstaller --noconfirm main.spec
python main.py --smoke-test
pause
