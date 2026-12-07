"""Вычисления без GUI: отсечение набора, статистика операций, генерация данных, бенчмарки."""
import time
import numpy as np
import clipping as cl
import spatial as sp


def clip_segments(segs, w, method="cohen"):
    f = cl.cohen_sutherland if method == "cohen" else cl.liang_barsky
    return [r for r in (f(s, w) for s in segs) if r is not None]


def count_ops(segs, w):
    a, b = cl.new_ops(), cl.new_ops()
    for s in segs:
        cl.cohen_sutherland(s, w, a)
        cl.liang_barsky(s, w, b)
    return a, b


def clip_polygons(polys, w, algorithm="auto"):
    clip = cl.rect_polygon(w)
    out = []
    for p in polys:
        if algorithm == "weiler" or (algorithm == "auto" and not is_convex(p)):
            out.extend(cl.weiler_atherton(p, clip))
        else:
            r = cl.sutherland_hodgman(cl.ensure_ccw(p), clip)
            if len(r) >= 3:
                out.append(r)
    return out


def is_convex(poly):
    n, sign = len(poly), 0
    for i in range(n):
        a, b, c = poly[i], poly[(i + 1) % n], poly[(i + 2) % n]
        z = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(z) < cl.EPS:
            continue
        if sign == 0:
            sign = 1 if z > 0 else -1
        elif (z > 0) != (sign > 0):
            return False
    return True


def make_dataset(n, size=10000.0, max_len=60.0, seed=0):
    rg = np.random.default_rng(seed)
    a = rg.uniform(0, size, (n, 2))
    b = np.clip(a + rg.uniform(-max_len, max_len, (n, 2)), 0, size)
    return np.hstack([a, b]).astype(np.float64)


def bench_frame(S, tree, windows):
    """Среднее время кадра (с) для трёх способов: полный перебор, AABB+ЛБ, Quadtree."""
    res = {}
    t = time.perf_counter()
    for w in windows:
        sp.liang_barsky_vec(S, w)
    res["brute"] = (time.perf_counter() - t) / len(windows)
    t = time.perf_counter()
    for w in windows:
        m = sp.aabb_mask(S, w)
        sp.liang_barsky_vec(S[m], w)
    res["aabb"] = (time.perf_counter() - t) / len(windows)
    t = time.perf_counter()
    for w in windows:
        tree.clip(w)
    res["quadtree"] = (time.perf_counter() - t) / len(windows)
    return res
