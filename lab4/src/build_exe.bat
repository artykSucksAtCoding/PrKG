@echo off
echo Building EXE for Lab 4...
pyinstaller --noconfirm --onefile --windowed main.spec
echo Done!
pause
