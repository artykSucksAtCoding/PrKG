"""Программный растеризатор: Back-Face Culling, Z-буфер, Flat Shading по Ламберту."""
import math
import numpy as np
import mathlib as ml
from overlay import draw_line


def _clip_polygon(poly, planes):
    for dist in planes:
        out = []
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            da, db = dist(a), dist(b)
            if da >= 0:
                out.append(a)
            if (da >= 0) != (db >= 0):
                t = da / (da - db)
                out.append(a + t * (b - a))
        poly = out
        if not poly:
            break
    return poly


_PLANES = (lambda v: v[2] + v[3], lambda v: v[3] - v[2], lambda v: v[3] - 1e-6)


try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:  # numba необязательна: есть векторизованный запасной вариант на numpy
    HAVE_NUMBA = False


if HAVE_NUMBA:
    def _raster_py(img, zb, x0, y0, z0, x1, y1, z1, x2, y2, z2, r, g, b):
        H, W = zb.shape
        minx = max(int(math.floor(min(x0, x1, x2))), 0)
        maxx = min(int(math.ceil(max(x0, x1, x2))), W - 1)
        miny = max(int(math.floor(min(y0, y1, y2))), 0)
        maxy = min(int(math.ceil(max(y0, y1, y2))), H - 1)
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-12:
            return
        for j in range(miny, maxy + 1):
            py = j + 0.5
            for i in range(minx, maxx + 1):
                px = i + 0.5
                w0 = ((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)) / area
                w1 = ((x0 - x2) * (py - y2) - (y0 - y2) * (px - x2)) / area
                w2 = 1.0 - w0 - w1
                if w0 < -1e-9 or w1 < -1e-9 or w2 < -1e-9:
                    continue
                z = w0 * z0 + w1 * z1 + w2 * z2
                if z < zb[j, i] and z >= -1.0 and z <= 1.0:
                    zb[j, i] = z
                    img[j, i, 0] = r
                    img[j, i, 1] = g
                    img[j, i, 2] = b

    try:
        _raster_nb = njit(cache=True)(_raster_py)
    except Exception:          # например, в замороженном exe нельзя писать кэш
        _raster_nb = njit(_raster_py)


def _raster_tri(img, zb, p0, p1, p2, color):
    if HAVE_NUMBA:
        _raster_nb(img, zb, p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2],
                   int(color[0]), int(color[1]), int(color[2]))
        return
    H, W = zb.shape
    minx = max(int(math.floor(min(p0[0], p1[0], p2[0]))), 0)
    maxx = min(int(math.ceil(max(p0[0], p1[0], p2[0]))), W - 1)
    miny = max(int(math.floor(min(p0[1], p1[1], p2[1]))), 0)
    maxy = min(int(math.ceil(max(p0[1], p1[1], p2[1]))), H - 1)
    if minx > maxx or miny > maxy:
        return
    area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
    if abs(area) < 1e-12:
        return
    X, Y = np.meshgrid(np.arange(minx, maxx + 1) + 0.5, np.arange(miny, maxy + 1) + 0.5)
    w0 = ((p2[0] - p1[0]) * (Y - p1[1]) - (p2[1] - p1[1]) * (X - p1[0])) / area
    w1 = ((p0[0] - p2[0]) * (Y - p2[1]) - (p0[1] - p2[1]) * (X - p2[0])) / area
    w2 = 1.0 - w0 - w1
    z = w0 * p0[2] + w1 * p1[2] + w2 * p2[2]
    sub = zb[miny:maxy + 1, minx:maxx + 1]
    mask = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9) & (z < sub) & (z >= -1.0) & (z <= 1.0)
    if mask.any():
        sub[mask] = z[mask]
        img[miny:maxy + 1, minx:maxx + 1][mask] = color


def render(objects, view, proj, size, eye, view_dir, perspective, light_pos, point_light,
           mode="solid", bg=(24, 26, 32), ambient=0.18):
    """objects: список dict(mesh, model, color). Возвращает (img HxWx3 uint8, zbuffer, число видимых граней)."""
    Wd, Hd = size
    img = np.empty((Hd, Wd, 3), np.uint8)
    img[:] = bg
    zb = np.full((Hd, Wd), np.inf, np.float32)
    pv = ml.mat_mul(proj, view)
    eye = np.asarray(eye, float)
    view_dir = np.asarray(view_dir, float)
    lp = np.asarray(light_pos, float)
    drawn = 0
    for obj in objects:
        mesh, model = obj["mesh"], obj["model"]
        col = np.array(obj["color"], float)
        wv = ml.transform_points(model, mesh.vertices)
        w3 = wv[:, :3]
        tris = mesh.triangles
        if ml.det3(model) < 0:
            tris = tris[:, [0, 2, 1]]
        a, b, c = w3[tris[:, 0]], w3[tris[:, 1]], w3[tris[:, 2]]
        n = ml.cross_rows(b - a, c - a)
        ln = np.sqrt((n * n).sum(axis=1))
        ok = ln > 1e-12
        nh = n / np.where(ok, ln, 1.0)[:, None]
        cen = (a + b + c) / 3.0
        vcam = (eye - cen) if perspective else np.broadcast_to(-view_dir, cen.shape)
        vis = ok & ((n * vcam).sum(axis=1) > 0)
        if point_light:
            L = lp - cen
            L = L / np.maximum(np.sqrt((L * L).sum(axis=1)), 1e-12)[:, None]
        else:
            L = np.broadcast_to(lp / max(np.linalg.norm(lp), 1e-12), cen.shape)
        lam = np.maximum(0.0, (nh * L).sum(axis=1))
        shade = ambient + (1 - ambient) * lam
        clip = ml.transform_points(pv, wv)
        for ti in np.nonzero(vis)[0]:
            ids = tris[ti]
            tri_c = [clip[ids[0]], clip[ids[1]], clip[ids[2]]]
            if all(v[3] > 1e-6 and v[2] + v[3] >= 0 and v[3] - v[2] >= 0 for v in tri_c):
                poly = tri_c
            else:
                poly = _clip_polygon(tri_c, _PLANES)
            if len(poly) < 3:
                continue
            sp = []
            for v in poly:
                w = v[3]
                sp.append((((v[0] / w) + 1) * 0.5 * Wd, (1 - v[1] / w) * 0.5 * Hd, v[2] / w))
            drawn += 1
            if mode == "wire":
                for i in range(len(sp)):
                    q0, q1 = sp[i], sp[(i + 1) % len(sp)]
                    draw_line(img, q0[0], q0[1], q1[0], q1[1], tuple(int(x) for x in col))
                continue
            rgb = tuple(np.clip(col * shade[ti], 0, 255).astype(np.uint8))
            for k in range(1, len(sp) - 1):
                _raster_tri(img, zb, sp[0], sp[k], sp[k + 1], rgb)
    return img, zb, drawn
