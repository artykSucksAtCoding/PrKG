import math
import random
import numpy as np
import pytest
import clipping as cl
import spatial as sp
import parser as pr
import worker as wk

W = (0.0, 0.0, 100.0, 100.0)


def same(a, b, tol=1e-6):
    return (a is None and b is None) or (a is not None and b is not None and max(abs(x - y) for x, y in zip(a, b)) < tol)


CASES = {
    "на границе окна": (0, 50, 100, 50),
    "точка в вершине": (100, 100, 100, 100),
    "параллельно границе снаружи": (-5, -5, -5, 50),
    "через вершину": (-10, -10, 110, 110),
    "вдоль нижней границы": (10, 0, 90, 0),
    "снаружи": (-50, 10, -10, 90),
    "внутри": (10, 10, 90, 90),
    "вертикальный через окно": (50, -40, 50, 140),
    "касание угла": (-10, 10, 10, -10),
}


@pytest.mark.parametrize("name", list(CASES))
def test_degenerate_segments(name):
    s = tuple(map(float, CASES[name]))
    assert same(cl.cohen_sutherland(s, W), cl.liang_barsky(s, W))


def test_expected_values():
    assert cl.cohen_sutherland((-10, -10, 110, 110), W) == pytest.approx((0, 0, 100, 100))
    assert cl.cohen_sutherland((0, 50, 100, 50), W) == pytest.approx((0, 50, 100, 50))
    assert cl.cohen_sutherland((100, 100, 100, 100), W) == pytest.approx((100, 100, 100, 100))
    assert cl.cohen_sutherland((-5, -5, -5, 50), W) is None
    assert cl.cohen_sutherland((-10, 10, 10, -10), W) is not None


def test_random_agreement_and_vector_version():
    rnd = random.Random(1)
    S = np.array([[rnd.uniform(-100, 200) for _ in range(4)] for _ in range(3000)])
    ok, out = sp.liang_barsky_vec(S, W)
    k = 0
    for i, s in enumerate(S):
        a, b = cl.cohen_sutherland(tuple(s), W), cl.liang_barsky(tuple(s), W)
        assert same(a, b, 1e-6)
        assert (a is not None) == bool(ok[i])
        if a is not None:
            assert same(a, tuple(out[k]), 1e-6)
            k += 1


def test_aabb_never_rejects_visible():
    S = wk.make_dataset(20000, 300.0, 150.0, 2) - 100.0
    m = sp.aabb_mask(S, W)
    ok, _ = sp.liang_barsky_vec(S, W)
    assert not (ok & ~m).any()


def test_op_counts_positive():
    S = wk.make_dataset(2000, 300.0, 150.0, 5) - 100.0
    a, b = wk.count_ops([tuple(s) for s in S], W)
    assert a["div"] > 0 and b["div"] > 0


def test_sutherland_hodgman_triangle():
    r = cl.sutherland_hodgman([(-20, 30), (60, -30), (130, 120)], cl.rect_polygon(W))
    assert len(r) == 7
    ref = _mc_area([(-20, 30), (60, -30), (130, 120)], W, 400000, 2)
    assert abs(cl.area(r) - ref) < 0.01 * ref


def _mc_area(poly, w, n=200000, seed=1):
    rg = np.random.default_rng(seed)
    pts = rg.uniform([w[0], w[1]], [w[2], w[3]], (n, 2))
    ring = np.array(poly)
    x, y = pts[:, 0], pts[:, 1]
    ins = np.zeros(n, bool)
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        c = (a[1] > y) != (b[1] > y)
        with np.errstate(all="ignore"):
            xi = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
        ins ^= c & (xi > x)
    return ins.mean() * (w[2] - w[0]) * (w[3] - w[1])


def test_weiler_atherton_random_concave():
    rnd = random.Random(5)
    for _ in range(60):
        n = rnd.randint(6, 14)
        cx, cy = rnd.uniform(30, 70), rnd.uniform(30, 70)
        poly = [(cx + rnd.uniform(15, 90) * math.cos(2 * math.pi * k / n), cy + rnd.uniform(15, 90) * math.sin(2 * math.pi * k / n)) for k in range(n)]
        res = cl.weiler_atherton(poly, cl.rect_polygon(W))
        a = sum(abs(cl.area(r)) for r in res)
        assert abs(a - _mc_area(poly, W)) < 0.02 * max(_mc_area(poly, W), 100)


def test_weiler_atherton_splits_into_parts():
    u = [(10, -40), (90, -40), (90, 90), (70, 90), (70, -10), (30, -10), (30, 90), (10, 90)]
    parts = cl.weiler_atherton(u, cl.rect_polygon(W))
    assert len(parts) == 2
    assert abs(sum(abs(cl.area(p)) for p in parts) - 3600) < 1


def test_weiler_atherton_degenerate_vertices_on_boundary():
    sq = [(0, 20), (50, 20), (50, 60), (0, 60)]
    r = cl.weiler_atherton(sq, cl.rect_polygon(W))
    assert abs(sum(cl.area(p) for p in r) - 2000) < 1
    star = [(50, -50), (60, 50), (150, 50), (70, 80), (100, 150), (50, 100), (0, 150), (30, 80), (-50, 50), (40, 50)]
    r2 = cl.weiler_atherton(star, cl.rect_polygon(W))
    assert len(r2) >= 1


def test_quadtree_matches_bruteforce():
    S = wk.make_dataset(30000, 1000.0, 40.0, 4)
    tree = sp.QuadTree(S, (0, 0, 1000, 1000), 32, 8)
    rg = np.random.default_rng(0)
    for _ in range(10):
        x, y = rg.uniform(0, 800, 2)
        w = (x, y, x + 150, y + 120)
        full, out = tree.clip(w)
        ok, ref = sp.liang_barsky_vec(S, w)
        assert len(full) + len(out) == ok.sum()
        a = np.sort(np.round(np.vstack([full, out]), 5), axis=0)
        b = np.sort(np.round(ref, 5), axis=0)
        assert np.allclose(a, b, atol=1e-4)


def test_parser():
    segs, w, polys = pr.parse_text(open("data/example.txt", encoding="utf-8").read() if False else "1\n0 0 5 5\n0 0 10 10\npolygon 3\n0 0\n1 0\n0 1\n")
    assert len(segs) == 1 and w == (0, 0, 10, 10) and len(polys) == 1
    with pytest.raises(ValueError):
        pr.parse_text("1\n0 0 5\n0 0 10 10\n")
    with pytest.raises(ValueError):
        pr.parse_text("0\n10 10 0 0\n")
