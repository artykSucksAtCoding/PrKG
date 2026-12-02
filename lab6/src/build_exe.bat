@echo off
echo Building EXE for Lab 6...
pyinstaller --noconfirm --onefile --windowed main.spec
echo Done!
pause
