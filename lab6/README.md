# ЛР 6 — процедурная деталь по Seed и буква «П» (вариант 7, Seed = 7)

Запуск (PyCharm, .venv):
    pip install -r requirements.txt
    cd src && python main.py            # GUI (PyQt6)
    python main.py --smoke-test         # проверка без GUI, код возврата 0
    cd .. && python -m pytest tests     # тесты
Сборка exe (Windows): build_exe.bat  ->  src/dist/main.exe

Модули (src/): mathlib (матрицы 4x4, Родриг, LookAt, перспектива), triangulation (Ear Clipping с мостом к дыре),
generator (деталь по Seed), letter (буква «П»), mesh (индексная геометрия, Эйлер, объём, площадь),
camera (орбита и ортовиды), rasterizer (Back-Face Culling, Z-буфер, Flat Shading по Ламберту),
overlay (линии Брезенхема, пунктир, оси), scene, worker (рендер 4 viewport), parser, gui, main.
