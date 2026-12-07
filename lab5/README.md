# ЛР 5 — отсечение отрезков и многоугольников (вариант 7)

Вариант 7: часть 1 — Сазерленд–Коэн (явная прямая), часть 2 — отсечение выпуклого многоугольника.
Дополнительно: Лианг–Барски, Уайлер–Атертон (вогнутые многоугольники), AABB на битовых масках, Quadtree.

    pip install -r requirements.txt
    cd src && python main.py           # GUI (PyQt6)
    python main.py --smoke-test        # проверка без GUI
    cd .. && python -m pytest tests    # тесты
Сборка exe (Windows): build_exe.bat -> src/dist/main.exe

Формат входа (data/example.txt): n; n строк "x1 y1 x2 y2"; строка окна "Xmin Ymin Xmax Ymax"; блоки "polygon m" + m строк "x y".
Управление: ЛКМ по окну — перетаскивание окна, ЛКМ вне окна — сдвиг сцены, колесо — масштаб.
