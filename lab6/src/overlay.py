"""Наложения: свои алгоритмы линий (Брезенхем + пунктир), оси, сетка, подписи."""
import math
import numpy as np
from PIL import Image, ImageDraw
import mathlib as ml


def _clip_line(x0, y0, x1, y1, w, h):
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0), (dx, w - 1 - x0), (-dy, y0), (dy, h - 1 - y0)):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                t0 = max(t0, r)
            else:
                if r < t0:
                    return None
                t1 = min(t1, r)
    return x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy


def draw_line(img, x0, y0, x1, y1, color, dash=0):
    """Брезенхем; dash > 0 — пунктир (dash пикселей линия, dash пробел)."""
    h, w = img.shape[:2]
    c = _clip_line(x0, y0, x1, y1, w, h)
    if c is None:
        return
    x0, y0, x1, y1 = (int(round(v)) for v in c)
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    k = 0
    while True:
        if dash <= 0 or (k // dash) % 2 == 0:
            img[y0, x0] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
        k += 1


def project(pv, pts3, size):
    """Мировые точки -> экранные (sx, sy, w). Деление на w выполняется явно."""
    w_, h_ = size
    p = np.asarray(pts3, float).reshape(-1, 3)
    hom = np.hstack([p, np.ones((len(p), 1))])
    c = ml.transform_points(pv, hom)
    out = []
    for x, y, z, w in c:
        if w <= 1e-9:
            out.append(None)
            continue
        out.append(((x / w + 1) * 0.5 * w_, (1 - y / w) * 0.5 * h_, w))
    return out


def _nice_step(span):
    raw = span / 6.0
    p = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * p:
            return m * p
    return 10 * p


def draw_text(img, items):
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    for (x, y, s, col) in items:
        d.text((x, y), s, fill=tuple(col))
    img[:] = np.asarray(pil)


def draw_axes(img, pv, size, length, ticks=False, step=None):
    """Оси X (красная), Y (зелёная), Z (синяя) с подписями; опционально деления с числами."""
    cols = {"X": (230, 60, 60), "Y": (60, 190, 60), "Z": (70, 110, 240)}
    dirs = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}
    texts = []
    step = step or _nice_step(length)
    for name, d in dirs.items():
        a = project(pv, [[-length * d[0], -length * d[1], -length * d[2]]], size)[0]
        b = project(pv, [[length * d[0], length * d[1], length * d[2]]], size)[0]
        if a is None or b is None:
            continue
        if math.hypot(a[0] - b[0], a[1] - b[1]) < 3:
            continue
        draw_line(img, a[0], a[1], b[0], b[1], cols[name])
        texts.append((b[0] + 3, b[1] - 6, name, cols[name]))
        if ticks:
            k = step
            while k <= length:
                for sgn in (1, -1):
                    pt = project(pv, [[sgn * k * d[0], sgn * k * d[1], sgn * k * d[2]]], size)[0]
                    if pt is None:
                        continue
                    draw_line(img, pt[0] - 3, pt[1], pt[0] + 3, pt[1], cols[name])
                    draw_line(img, pt[0], pt[1] - 3, pt[0], pt[1] + 3, cols[name])
                    texts.append((pt[0] + 4, pt[1] + 2, "%g" % (sgn * k), cols[name]))
                k += step
    draw_text(img, texts)


def draw_dashed_axis(img, pv, size, p1, p2, color=(220, 50, 220)):
    a = project(pv, [p1], size)[0]
    b = project(pv, [p2], size)[0]
    if a is None or b is None:
        return
    d = np.asarray(p2, float) - np.asarray(p1, float)
    ext = 4.0
    a = project(pv, [np.asarray(p1, float) - ext * d], size)[0] or a
    b = project(pv, [np.asarray(p2, float) + ext * d], size)[0] or b
    draw_line(img, a[0], a[1], b[0], b[1], color, dash=6)
