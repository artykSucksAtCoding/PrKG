"""Триангуляция многоугольника с дырами методом отрезания ушей (Ear Clipping) с мостом."""
EPS = 1e-9


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _same(p, q):
    return abs(p[0] - q[0]) < EPS and abs(p[1] - q[1]) < EPS


def _in_tri(p, a, b, c):
    return (_cross(a, b, p) >= -EPS and _cross(b, c, p) >= -EPS and _cross(c, a, p) >= -EPS)


def _seg_cross(p, q, r, s):
    """Собственное пересечение отрезков pq и rs."""
    d1, d2 = _cross(p, q, r), _cross(p, q, s)
    d3, d4 = _cross(r, s, p), _cross(r, s, q)
    return ((d1 > EPS and d2 < -EPS) or (d1 < -EPS and d2 > EPS)) and \
           ((d3 > EPS and d4 < -EPS) or (d3 < -EPS and d4 > EPS))


def _on_segment(p, q, x):
    if abs(_cross(p, q, x)) > 1e-7:
        return False
    return (min(p[0], q[0]) - EPS <= x[0] <= max(p[0], q[0]) + EPS and
            min(p[1], q[1]) - EPS <= x[1] <= max(p[1], q[1]) + EPS)


def point_in_polygon(pt, ring):
    inside = False
    n = len(ring)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        if (a[1] > pt[1]) != (b[1] > pt[1]):
            x = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x > pt[0]:
                inside = not inside
    return inside


def _bridge(pts, poly, hole):
    """Соединяет внешний контур poly (CCW) и дыру hole (CW) мостом."""
    hi = max(range(len(hole)), key=lambda k: pts[hole[k]][0])
    hv = pts[hole[hi]]
    ring_o = [pts[i] for i in poly]
    ring_h = [pts[i] for i in hole]
    order = sorted(range(len(poly)), key=lambda k: (pts[poly[k]][0] - hv[0]) ** 2 + (pts[poly[k]][1] - hv[1]) ** 2)
    for oi in order:
        ov = pts[poly[oi]]
        mid = ((ov[0] + hv[0]) / 2, (ov[1] + hv[1]) / 2)
        if not point_in_polygon(mid, ring_o) or point_in_polygon(mid, ring_h):
            continue
        bad = False
        for ring in (ring_o, ring_h):
            n = len(ring)
            for k in range(n):
                a, b = ring[k], ring[(k + 1) % n]
                if _seg_cross(ov, hv, a, b):
                    bad = True
                    break
                for x in (a,):
                    if not _same(x, ov) and not _same(x, hv) and _on_segment(ov, hv, x):
                        bad = True
                        break
                if bad:
                    break
            if bad:
                break
        if not bad:
            return poly[:oi + 1] + hole[hi:] + hole[:hi] + [hole[hi], poly[oi]] + poly[oi + 1:]
    raise RuntimeError("Не удалось построить мост к дыре")


def ear_clip(pts, poly):
    poly = list(poly)
    tris = []
    guard = 0
    while len(poly) > 3 and guard < 100000:
        guard += 1
        n = len(poly)
        found = False
        for i in range(n):
            ip, ic, inx = poly[i - 1], poly[i], poly[(i + 1) % n]
            a, b, c = pts[ip], pts[ic], pts[inx]
            if _cross(a, b, c) <= EPS:
                continue
            ok = True
            for j in poly:
                if j in (ip, ic, inx):
                    continue
                p = pts[j]
                if _same(p, a) or _same(p, b) or _same(p, c):
                    continue
                if _in_tri(p, a, b, c):
                    ok = False
                    break
            if ok:
                tris.append((ip, ic, inx))
                poly.pop(i)
                found = True
                break
        if not found:
            raise RuntimeError("Ear clipping: ухо не найдено (самопересечение?)")
    if len(poly) == 3 and _cross(pts[poly[0]], pts[poly[1]], pts[poly[2]]) > EPS:
        tris.append(tuple(poly))
    return tris


def triangulate_with_holes(pts, outer, holes):
    """outer — индексы CCW; holes — списки индексов CCW (внутри разворачиваются в CW).
    Возвращает треугольники (i, j, k) с обходом CCW в плоскости Oxy."""
    poly = list(outer)
    for h in holes:
        poly = _bridge(pts, poly, list(reversed(h)))
    return ear_clip(pts, poly)
