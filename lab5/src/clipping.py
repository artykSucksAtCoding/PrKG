"""Алгоритмы отсечения: Сазерленд–Коэн (явная прямая), Лианг–Барски, Сазерленд–Ходжман, Уайлер–Атертон.
Все геометрические сравнения выполняются с допуском EPS = 1e-7."""
import math

EPS = 1e-7
LEFT, RIGHT, BOTTOM, TOP = 1, 2, 4, 8


def new_ops():
    return {"mul": 0, "div": 0}


def outcode(x, y, w):
    xmin, ymin, xmax, ymax = w
    c = 0
    if x < xmin - EPS:
        c |= LEFT
    elif x > xmax + EPS:
        c |= RIGHT
    if y < ymin - EPS:
        c |= BOTTOM
    elif y > ymax + EPS:
        c |= TOP
    return c


def cohen_sutherland(seg, w, ops=None):
    """Отсечение отрезка. Пересечения ищутся из явного уравнения прямой,
    содержащей отрезок: y = y0 + k (X - x0), x = x0 + m (Y - y0). Возвращает (x1,y1,x2,y2) или None."""
    x0, y0, x1b, y1b = seg
    x1, y1, x2, y2 = x0, y0, x1b, y1b
    dx, dy = x2 - x1, y2 - y1
    xmin, ymin, xmax, ymax = w
    k = m = None
    for _ in range(10):
        c1, c2 = outcode(x1, y1, w), outcode(x2, y2, w)
        if not (c1 | c2):
            return (x1, y1, x2, y2)
        if c1 & c2:
            return None
        c = c1 or c2
        if c & (LEFT | RIGHT):
            if abs(dx) < EPS:
                return None
            if k is None:
                k = dy / dx
                if ops is not None:
                    ops["div"] += 1
            X = xmin if c & LEFT else xmax
            x, y = X, y0 + k * (X - x0)
        else:
            if abs(dy) < EPS:
                return None
            if m is None:
                m = dx / dy
                if ops is not None:
                    ops["div"] += 1
            Y = ymin if c & BOTTOM else ymax
            x, y = x0 + m * (Y - y0), Y
        if ops is not None:
            ops["mul"] += 1
        if c == c1:
            x1, y1 = x, y
        else:
            x2, y2 = x, y
    return None


def liang_barsky(seg, w, ops=None):
    """Параметрическое отсечение P(t) = P1 + t (P2 - P1), t in [0, 1]."""
    x1, y1, x2, y2 = seg
    xmin, ymin, xmax, ymax = w
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - xmin), (dx, xmax - x1), (-dy, y1 - ymin), (dy, ymax - y1)):
        if abs(p) < EPS:
            if q < -EPS:
                return None
            continue
        r = q / p
        if ops is not None:
            ops["div"] += 1
        if p < 0:
            if r > t1 + EPS:
                return None
            t0 = max(t0, r)
        else:
            if r < t0 - EPS:
                return None
            t1 = min(t1, r)
    if t0 > t1 + EPS:
        return None
    if ops is not None:
        ops["mul"] += (2 if t0 > EPS else 0) + (2 if t1 < 1 - EPS else 0)
    return (x1 + t0 * dx, y1 + t0 * dy, x1 + t1 * dx, y1 + t1 * dy)


# ---------------- многоугольники ----------------
def rect_polygon(w):
    xmin, ymin, xmax, ymax = w
    return [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]


def area(poly):
    s = 0.0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        s += a[0] * b[1] - b[0] * a[1]
    return s / 2.0


def ensure_ccw(poly):
    return list(poly) if area(poly) >= 0 else list(reversed(poly))


def _dist(a, b, p):
    """Знаковое расстояние от p до прямой ab (положительно слева)."""
    l = math.hypot(b[0] - a[0], b[1] - a[1])
    return ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) / l


def sutherland_hodgman(subject, clip):
    """Отсечение многоугольника выпуклым многоугольником (clip — CCW)."""
    out = list(subject)
    n = len(clip)
    for i in range(n):
        a, b = clip[i], clip[(i + 1) % n]
        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            ine, ins = _dist(a, b, e) >= -EPS, _dist(a, b, s) >= -EPS
            if ine:
                if not ins:
                    out.append(_line_x(s, e, a, b))
                out.append(e)
            elif ins:
                out.append(_line_x(s, e, a, b))
            s = e
    return out


def _line_x(p, q, a, b):
    ds, de = _dist(a, b, p), _dist(a, b, q)
    t = ds / (ds - de)
    return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))


def _inside_convex(p, clip, eps=EPS):
    n = len(clip)
    return all(_dist(clip[i], clip[(i + 1) % n], p) >= -eps for i in range(n))


def _nudge(subject, clip):
    """Вершины субъекта, лежащие на границе отсекателя, сдвигаются на 3*EPS внутрь (устранение вырождений)."""
    n = len(clip)
    res = []
    for p in subject:
        q = p
        for i in range(n):
            a, b = clip[i], clip[(i + 1) % n]
            d = _dist(a, b, q)
            if abs(d) < EPS:
                l = math.hypot(b[0] - a[0], b[1] - a[1])
                nx, ny = -(b[1] - a[1]) / l, (b[0] - a[0]) / l
                q = (q[0] + 3 * EPS * nx, q[1] + 3 * EPS * ny)
        res.append(q)
    return res


def weiler_atherton(subject, clip):
    """Отсечение произвольного (в том числе вогнутого) простого многоугольника выпуклым отсекателем.
    Результат — список многоугольников (один субъект может распасться на несколько частей)."""
    clip = ensure_ccw(clip)
    subject = ensure_ccw(_nudge(subject, clip))
    ns, nc = len(subject), len(clip)
    inter = []   # (id, edge_s, t, edge_c, u, pt, entering)
    for i in range(ns):
        p, q = subject[i], subject[(i + 1) % ns]
        found = []
        for j in range(nc):
            a, b = clip[j], clip[(j + 1) % nc]
            rx, ry = q[0] - p[0], q[1] - p[1]
            sx, sy = b[0] - a[0], b[1] - a[1]
            den = rx * sy - ry * sx
            if abs(den) < 1e-14:
                continue
            t = ((a[0] - p[0]) * sy - (a[1] - p[1]) * sx) / den
            u = ((a[0] - p[0]) * ry - (a[1] - p[1]) * rx) / den
            if 1e-12 < t < 1 - 1e-12 and 0.0 <= u < 1.0:
                pt = (p[0] + t * rx, p[1] + t * ry)
                if all(math.hypot(pt[0] - f[4][0], pt[1] - f[4][1]) > 1e-9 for f in found):
                    found.append((i, t, j, u, pt))
        for (ii, t, j, u, pt) in found:
            dl = 1e-6
            before = (p[0] + (t - dl) * rx, p[1] + (t - dl) * ry)
            after = (p[0] + (t + dl) * rx, p[1] + (t + dl) * ry)
            ib, ia = _inside_convex(before, clip), _inside_convex(after, clip)
            if ib == ia:
                continue
            inter.append((len(inter), i, t, j, u, pt, ia))
    if not inter:
        if all(_inside_convex(p, clip) for p in subject):
            return [subject]
        from_clip = all(_point_in_poly(c, subject) for c in clip)
        return [clip] if from_clip else []
    sub_ring, clip_ring = [], []
    for i in range(ns):
        sub_ring.append(("v", subject[i]))
        for it in sorted([x for x in inter if x[1] == i], key=lambda x: x[2]):
            sub_ring.append(("i", it[0]))
    for j in range(nc):
        clip_ring.append(("v", clip[j]))
        for it in sorted([x for x in inter if x[3] == j], key=lambda x: x[4]):
            clip_ring.append(("i", it[0]))
    pos_s = {n[1]: k for k, n in enumerate(sub_ring) if n[0] == "i"}
    pos_c = {n[1]: k for k, n in enumerate(clip_ring) if n[0] == "i"}
    pts = {x[0]: x[5] for x in inter}
    entering = [x[0] for x in inter if x[6]]
    used, result = set(), []
    for start in entering:
        if start in used:
            continue
        poly, cur, guard = [], start, 0
        while guard < 1000:
            guard += 1
            used.add(cur)
            poly.append(pts[cur])
            k = (pos_s[cur] + 1) % len(sub_ring)
            while sub_ring[k][0] == "v":
                poly.append(sub_ring[k][1])
                k = (k + 1) % len(sub_ring)
            leave = sub_ring[k][1]
            poly.append(pts[leave])
            k = (pos_c[leave] + 1) % len(clip_ring)
            while clip_ring[k][0] == "v":
                poly.append(clip_ring[k][1])
                k = (k + 1) % len(clip_ring)
            nxt = clip_ring[k][1]
            if nxt == start:
                break
            cur = nxt
        result.append(poly)
    return result


def _point_in_poly(pt, ring):
    inside = False
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        if (a[1] > pt[1]) != (b[1] > pt[1]):
            if a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) > pt[0]:
                inside = not inside
    return inside
