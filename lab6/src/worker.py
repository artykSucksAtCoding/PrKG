"""Рендер-конвейер сцены (без зависимостей от GUI): 4 viewport -> numpy-изображения."""
import time
import numpy as np
import mathlib as ml
import camera as cam
import overlay as ov
import rasterizer as rz


LABELS = {"front": "Front (Oxy)", "top": "Top (Oxz)", "side": "Side (Oyz)"}


def render_main(scene, size):
    c = scene.camera
    aspect = size[0] / size[1]
    view, proj = c.view(), c.proj(aspect)
    objs = scene.objects()
    fwd = c.target - c.eye()
    img, _, n = rz.render(objs, view, proj, size, c.eye(), fwd, True, scene.light, scene.point_light, scene.render_mode)
    pv = ml.mat_mul(proj, view)
    center, r = scene.bounds()
    ov.draw_axes(img, pv, size, r * 1.4)
    ov.draw_dashed_axis(img, pv, size, scene.p1, scene.p2)
    return img, n


def render_ortho(scene, kind, size):
    center, r = scene.bounds()
    view, proj, d, half_h = cam.ortho_camera(kind, center, r, size[0] / size[1])
    img, _, n = rz.render(scene.objects(), view, proj, size, center + 3 * r * d, -d, False,
                          scene.light, scene.point_light, scene.render_mode)
    pv = ml.mat_mul(proj, view)
    ov.draw_axes(img, pv, size, r * 1.3, ticks=True)
    ov.draw_dashed_axis(img, pv, size, scene.p1, scene.p2)
    ov.draw_text(img, [(5, 4, LABELS[kind], (230, 230, 230))])
    return img, n


def render_all(scene, main_size=(640, 480), small_size=(320, 240)):
    """Возвращает dict kind->img и время кадра (с)."""
    t0 = time.perf_counter()
    out = {}
    out["main"], _ = render_main(scene, main_size)
    for k in ("front", "top", "side"):
        out[k], _ = render_ortho(scene, k, small_size)
    return out, time.perf_counter() - t0
