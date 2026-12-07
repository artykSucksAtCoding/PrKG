"""Точка входа. Без аргументов — GUI. --smoke-test — проверка без GUI (код возврата 0)."""
import os
import sys


def smoke_test():
    import numpy as np
    import clipping as cl
    import spatial as sp
    import worker as wk
    w = (0.0, 0.0, 100.0, 100.0)
    S = wk.make_dataset(20000, 300.0, 80.0, seed=1) - 100.0
    ok = True
    for s in S[:3000]:
        a, b = cl.cohen_sutherland(tuple(s), w), cl.liang_barsky(tuple(s), w)
        ok &= (a is None) == (b is None) and (a is None or max(abs(x - y) for x, y in zip(a, b)) < 1e-6)
    tri = [(-20, 30), (60, -30), (130, 120)]
    r = cl.sutherland_hodgman(tri, cl.rect_polygon(w))
    ok &= len(r) >= 3
    u = [(10, -40), (90, -40), (90, 90), (70, 90), (70, -10), (30, -10), (30, 90), (10, 90)]
    parts = cl.weiler_atherton(u, cl.rect_polygon(w))
    ok &= len(parts) == 2
    print("smoke:", "OK" if ok else "FAIL", "polygon parts:", len(parts))
    return 0 if ok else 1


def main():
    if "--smoke-test" in sys.argv:
        sys.exit(smoke_test())
    from gui import run
    run()


if __name__ == "__main__":
    main()
