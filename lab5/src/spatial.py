"""Пакетная обработка: AABB-предфильтр на битовых масках, векторный Лианг–Барски, Quadtree."""
import numpy as np

EPS = 1e-7


def outcodes(x, y, w):
    xmin, ymin, xmax, ymax = w
    return ((x < xmin - EPS).astype(np.uint8) | ((x > xmax + EPS).astype(np.uint8) << 1)
            | ((y < ymin - EPS).astype(np.uint8) << 2) | ((y > ymax + EPS).astype(np.uint8) << 3))


def aabb_mask(S, w):
    """True для отрезков, которые нельзя отбросить по битовым маскам (code1 & code2 == 0)."""
    return (outcodes(S[:, 0], S[:, 1], w) & outcodes(S[:, 2], S[:, 3], w)) == 0


def liang_barsky_vec(S, w):
    """Векторный Лианг–Барски. Возвращает (маска видимых, массив (k,4) отсечённых отрезков)."""
    xmin, ymin, xmax, ymax = w
    S = S.astype(np.float64, copy=False)
    x1, y1, x2, y2 = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    dx, dy = x2 - x1, y2 - y1
    t0 = np.zeros(len(S))
    t1 = np.ones(len(S))
    ok = np.ones(len(S), bool)
    for p, q in ((-dx, x1 - xmin), (dx, xmax - x1), (-dy, y1 - ymin), (dy, ymax - y1)):
        par = np.abs(p) < EPS
        ok &= ~(par & (q < -EPS))
        r = q / np.where(par, 1.0, p)
        t0 = np.where(p < -EPS, np.maximum(t0, r), t0)
        t1 = np.where(p > EPS, np.minimum(t1, r), t1)
    ok &= t0 <= t1 + EPS
    out = np.stack([x1 + t0 * dx, y1 + t0 * dy, x1 + t1 * dx, y1 + t1 * dy], axis=1)[ok]
    return ok, out


class _Node:
    __slots__ = ("box", "items", "children", "all")


class QuadTree:
    """Квадродерево: отрезок хранится в самом глубоком узле, целиком содержащем его габарит."""

    def __init__(self, S, box, capacity=64, max_depth=8):
        self.S = S
        self.box = box
        self.capacity = capacity
        self.max_depth = max_depth
        self.min_x = np.minimum(S[:, 0], S[:, 2])
        self.max_x = np.maximum(S[:, 0], S[:, 2])
        self.min_y = np.minimum(S[:, 1], S[:, 3])
        self.max_y = np.maximum(S[:, 1], S[:, 3])
        self.n_nodes = 0
        self.root = self._build(np.arange(len(S), dtype=np.int32), box, 0)

    def _build(self, idx, box, depth):
        node = _Node()
        node.box = box
        node.children = []
        self.n_nodes += 1
        x0, y0, x1, y1 = box
        if len(idx) <= self.capacity or depth >= self.max_depth:
            node.items, node.all = idx, idx
            return node
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        ax, bx = self.max_x[idx], self.min_x[idx]
        ay, by = self.max_y[idx], self.min_y[idx]
        left, right, down, up = ax <= mx, bx >= mx, ay <= my, by >= my
        quads = [(left & down, (x0, y0, mx, my)), (right & down, (mx, y0, x1, my)),
                 (left & up, (x0, my, mx, y1)), (right & up, (mx, my, x1, y1))]
        taken = np.zeros(len(idx), bool)
        parts = []
        for m, b in quads:
            taken |= m
            if m.any():
                node.children.append(self._build(idx[m], b, depth + 1))
        node.items = idx[~taken]
        parts = [node.items] + [c.all for c in node.children]
        node.all = np.concatenate(parts)
        return node

    def query(self, w):
        """Возвращает (индексы полностью внутри окна, индексы-кандидаты для отсечения)."""
        wx0, wy0, wx1, wy1 = w
        full, cand = [], []
        stack = [self.root]
        while stack:
            n = stack.pop()
            x0, y0, x1, y1 = n.box
            if x1 < wx0 or x0 > wx1 or y1 < wy0 or y0 > wy1:
                continue
            if x0 >= wx0 and x1 <= wx1 and y0 >= wy0 and y1 <= wy1:
                full.append(n.all)
                continue
            if len(n.items):
                cand.append(n.items)
            stack.extend(n.children)
        e = np.empty(0, np.int32)
        return (np.concatenate(full) if full else e), (np.concatenate(cand) if cand else e)

    def clip(self, w):
        """Полное отсечение окном: весь узел внутри окна принимается без вычислений."""
        full, cand = self.query(w)
        ok, out = liang_barsky_vec(self.S[cand], w)
        return self.S[full], out
