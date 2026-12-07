# -*- mode: python ; coding: utf-8 -*-
# Сборка (Windows): pyinstaller --noconfirm main.spec  ->  dist/main.exe
a = Analysis(['main.py'], pathex=['.'], binaries=[], datas=[('../data/example.txt', 'data')], hiddenimports=[],
             hookspath=[], runtime_hooks=[], excludes=['matplotlib', 'reportlab', 'pytest', 'numba'], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name='main', debug=False, strip=False, upx=False, console=False)
