"""Процедурная генерация детали по Seed (зубчатый фланец с отверстием и винтовой закруткой)."""
import math
import random
from dataclasses import dataclass
import numpy as np
from mesh import Mesh
from triangulation import triangulate_with_holes


@dataclass
class PartParams:
    seed: int
    N: int
    M: int
    r_out: float
    r_in: float
    r_hole: float
    dx: float
    dy: float
    H: float
    alpha: float
    k_taper: float


def star_contour(N, r_out, r_in):
    """2N вершин звёздчатого контура, обход CCW."""
    pts = []
    for k in range(2 * N):
        ang = math.pi * k / N
        r = r_out if k % 2 == 0 else r_in
        pts.append((r * math.cos(ang), r * math.sin(ang)))
    return pts


def regular_polygon(M, r, cx=0.0, cy=0.0, phase=0.0):
    return [(cx + r * math.cos(phase + 2 * math.pi * k / M),
             cy + r * math.sin(phase + 2 * math.pi * k / M)) for k in range(M)]


def _dist_point_segment(p, a, b):
    abx, aby = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / (abx * abx + aby * aby)
    t = max(0.0, min(1.0, t))
    qx, qy = a[0] + t * abx, a[1] + t * aby
    return math.hypot(p[0] - qx, p[1] - qy)


def make_params(seed):
    rnd = random.Random(seed)
    N = rnd.choice([5, 6, 7, 8])
    M = rnd.choice([3, 4, 5, 6])
    r_out = 100.0
    r_in = rnd.uniform(55, 75)
    star = star_contour(N, r_out, r_in)
    d_min = min(_dist_point_segment((0, 0), star[i], star[(i + 1) % len(star)]) for i in range(len(star)))
    r_hole = rnd.uniform(0.35, 0.58) * r_in
    margin = 3.0
    max_off = max(0.0, d_min - r_hole - margin)
    off = rnd.uniform(0.4, 1.0) * max_off
    phi = rnd.uniform(0, 2 * math.pi)
    H = rnd.uniform(40, 80)
    alpha = rnd.uniform(15, 45)
    k = rnd.uniform(0.75, 0.95)
    return PartParams(seed, N, M, r_out, r_in, r_hole, off * math.cos(phi), off * math.sin(phi), H, alpha, k)


def build_extrusion(name, outer, holes, H, k_taper, alpha_deg, layers=1, genus=0):
    """Выдавливание контура с дырами от Z=0 до Z=H со сужением и закруткой (layers слоёв по Z).
    Вершины без дублей, обход CCW снаружи, стенки дыр — обратный порядок."""
    rings = [outer] + list(holes)
    verts = []
    offsets = []
    for l in range(layers + 1):
        t = l / layers
        s = 1.0 + (k_taper - 1.0) * t
        a = math.radians(alpha_deg * t)
        ca, sa = math.cos(a), math.sin(a)
        for ri, ring in enumerate(rings):
            if l == 0:
                offsets.append(len(verts) if ri == 0 else offsets[-1] + len(rings[ri - 1]))
            for (x, y) in ring:
                x2, y2 = s * x, s * y
                verts.append([ca * x2 - sa * y2, sa * x2 + ca * y2, H * t, 1.0])
    per_layer = sum(len(r) for r in rings)
    ring_off = []
    acc = 0
    for r in rings:
        ring_off.append(acc)
        acc += len(r)

    def idx(l, r, i):
        return l * per_layer + ring_off[r] + (i % len(rings[r]))

    tris = []
    for l in range(layers):
        for r, ring in enumerate(rings):
            for i in range(len(ring)):
                a, b = idx(l, r, i), idx(l, r, i + 1)
                c, d = idx(l + 1, r, i + 1), idx(l + 1, r, i)
                if r == 0:
                    tris += [(a, b, c), (a, c, d)]
                else:
                    tris += [(a, c, b), (a, d, c)]
    pts0 = [(v[0], v[1]) for v in verts[:per_layer]]
    outer_idx = [idx(0, 0, i) for i in range(len(outer))]
    hole_idx = [[idx(0, r, i) for i in range(len(rings[r]))] for r in range(1, len(rings))]
    cap = triangulate_with_holes(pts0, outer_idx, hole_idx)
    for (a, b, c) in cap:
        tris.append((a, c, b))
        tris.append((a + layers * per_layer, b + layers * per_layer, c + layers * per_layer))
    return Mesh(name, verts, tris, genus)


def generate_part(seed, layers=1):
    p = make_params(seed)
    outer = star_contour(p.N, p.r_out, p.r_in)
    hole = regular_polygon(p.M, p.r_hole, p.dx, p.dy)
    return build_extrusion("Деталь (Seed=%d)" % seed, outer, [hole], p.H, p.k_taper, p.alpha, layers, genus=1), p
