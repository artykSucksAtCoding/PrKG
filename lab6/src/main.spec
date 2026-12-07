# -*- mode: python ; coding: utf-8 -*-
# Сборка (Windows): pyinstaller --noconfirm main.spec  ->  dist/main.exe
from PyInstaller.utils.hooks import collect_submodules

hidden = collect_submodules('numba') + ['PIL._imaging', 'numpy']

a = Analysis(['main.py'], pathex=['.'], binaries=[], datas=[], hiddenimports=hidden,
             hookspath=[], runtime_hooks=[], excludes=['matplotlib', 'reportlab', 'pytest'], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, a.binaries, a.datas, [], name='main', debug=False, strip=False, upx=False,
          console=False)
