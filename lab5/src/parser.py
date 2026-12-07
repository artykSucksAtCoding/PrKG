"""Разбор входного файла: n; n строк "x1 y1 x2 y2"; строка окна "Xmin Ymin Xmax Ymax";
далее необязательные блоки "polygon m" + m строк "x y"."""


def parse_text(text):
    toks = [ln.split("#")[0].split() for ln in text.splitlines()]
    lines = [t for t in toks if t]
    if not lines:
        raise ValueError("Пустой файл")
    try:
        n = int(lines[0][0])
        segs = []
        for i in range(1, n + 1):
            if len(lines[i]) != 4:
                raise ValueError("Строка %d: нужно 4 числа" % (i + 1))
            segs.append(tuple(float(v.replace(",", ".")) for v in lines[i]))
        w = tuple(float(v.replace(",", ".")) for v in lines[n + 1])
        if len(w) != 4:
            raise ValueError("Окно: нужно 4 числа Xmin Ymin Xmax Ymax")
    except (IndexError, ValueError) as e:
        raise ValueError("Ошибка формата входного файла: %s" % e)
    if w[0] >= w[2] or w[1] >= w[3]:
        raise ValueError("Окно задано неверно: должно быть Xmin < Xmax и Ymin < Ymax")
    polys, i = [], n + 2
    while i < len(lines):
        if lines[i][0].lower() != "polygon":
            raise ValueError("Ожидалось ключевое слово polygon")
        m = int(lines[i][1])
        polys.append([tuple(float(v) for v in lines[i + 1 + k]) for k in range(m)])
        i += m + 1
    return segs, w, polys


def parse_file(path):
    with open(path, encoding="utf-8") as f:
        return parse_text(f.read())
