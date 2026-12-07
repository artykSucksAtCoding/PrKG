import math
import numpy as np
import pytest
import mathlib as ml
from generator import generate_part, make_params, star_contour, regular_polygon
from letter import generate_letter
from mesh import Mesh
from triangulation import point_in_polygon
from scene import Scene
import camera as cam
import rasterizer as rz
import worker as wk

SEEDS = list(range(0, 61))


@pytest.mark.parametrize("layers", [1, 3])
def test_part_topology(layers):
    for s in SEEDS:
        m, p = generate_part(s, layers)
        assert m.euler() == 0, (s, m.V, m.E, m.F)
        assert m.is_manifold(), s
        assert not m.has_duplicate_vertices(), s
        assert m.volume() > 0, s
        assert p.N in (5, 6, 7, 8) and p.M in (3, 4, 5, 6)
        assert 55 <= p.r_in <= 75 and p.r_hole < 0.6 * p.r_in
        assert 40 <= p.H <= 80 and 15 <= p.alpha <= 45 and 0.75 <= p.k_taper <= 0.95


def test_letter_topology():
    m = generate_letter()
    assert (m.V, m.E, m.F) == (16, 42, 28)
    assert m.euler() == 2 and m.is_manifold() and m.volume() > 0
    assert abs(m.volume() - 250000.0) < 1e-6


def test_hole_inside_contour():
    for s in range(0, 200):
        p = make_params(s)
        star = star_contour(p.N, p.r_out, p.r_in)
        hole = regular_polygon(p.M, p.r_hole, p.dx, p.dy)
        assert all(point_in_polygon(h, star) for h in hole), s


def test_rodrigues_orthogonal_and_axis_fixed():
    p1, p2 = np.array([1.0, 2.0, 3.0]), np.array([-4.0, 5.0, 0.5])
    r = ml.rotation_axis(p2 - p1, 37.0)
    r3 = r[:3, :3]
    assert np.allclose(r3 @ r3.T, np.eye(3), atol=1e-12)
    assert abs(ml.det3(r) - 1.0) < 1e-12
    m = ml.rotation_about_line(p1, p2, 73.0)
    for t in (0.0, 0.3, 1.0, -2.0):
        pt = p1 + t * (p2 - p1)
        assert np.allclose(ml.mat_vec(m, np.append(pt, 1.0))[:3], pt, atol=1e-9)


def test_noncommutativity():
    a = ml.rot_z(30.0)
    b = ml.translation(10.0, 0.0, 0.0)
    assert not np.allclose(ml.mat_mul(a, b), ml.mat_mul(b, a))


def test_mat_mul_matches_numpy():
    a, b = ml.rot_x(20), ml.chain(ml.translation(1, 2, 3), ml.scaling(2, 3, 4))
    assert np.allclose(ml.mat_mul(a, b), a @ b)


def test_look_at_orthonormal():
    v = ml.look_at((3, 4, 5), (0, 0, 0), (0, 1, 0))
    r = v[:3, :3]
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.allclose(ml.mat_vec(v, [3, 4, 5, 1]), [0, 0, 0, 1], atol=1e-12)


def test_perspective_ndc():
    p = ml.perspective(60, 1.5, 1.0, 100.0)
    for z_eye, z_ndc in ((-1.0, -1.0), (-100.0, 1.0)):
        c = ml.mat_vec(p, [0, 0, z_eye, 1])
        assert abs(c[2] / c[3] - z_ndc) < 1e-9


def _tri_mesh(z):
    v = [[-1, -1, z, 1], [1, -1, z, 1], [0, 1, z, 1]]
    return Mesh("t", v, [(0, 1, 2)], 0)


def test_zbuffer_order_independent():
    near, far = _tri_mesh(1.0), _tri_mesh(-1.0)
    view = ml.look_at((0, 0, 5), (0, 0, 0), (0, 1, 0))
    proj = ml.perspective(50, 1.0, 0.5, 50.0)
    args = dict(view=view, proj=proj, size=(64, 64), eye=(0, 0, 5), view_dir=(0, 0, -1), perspective=True,
                light_pos=(0, 0, 10), point_light=False)
    o1 = dict(mesh=near, model=ml.identity(), color=(255, 0, 0))
    o2 = dict(mesh=far, model=ml.identity(), color=(0, 255, 0))
    a, _, _ = rz.render([o1, o2], **args)
    b, _, _ = rz.render([o2, o1], **args)
    assert np.array_equal(a, b)
    assert a[32, 32, 0] > a[32, 32, 1]


def test_backface_culling():
    m = _tri_mesh(0.0)
    view = ml.look_at((0, 0, 5), (0, 0, 0), (0, 1, 0))
    proj = ml.perspective(50, 1.0, 0.5, 50.0)
    base = dict(view=view, proj=proj, size=(64, 64), eye=(0, 0, 5), view_dir=(0, 0, -1), perspective=True,
                light_pos=(0, 0, 10), point_light=False)
    _, _, n_front = rz.render([dict(mesh=m, model=ml.identity(), color=(255, 255, 255))], **base)
    _, _, n_back = rz.render([dict(mesh=m, model=ml.rot_y(180), color=(255, 255, 255))], **base)
    assert n_front == 1 and n_back == 0


def test_mirror_not_inside_out():
    s = Scene(7)
    s.mode = "part"
    img1, _ = wk.render_ortho(s, "front", (300, 300))
    s.add_op("mirror", ml.scaling(-1, 1, 1))
    img2, _ = wk.render_ortho(s, "front", (300, 300))
    bg = np.array([24, 26, 32])
    m1 = (np.abs(img1.astype(int) - bg).sum(axis=2) > 10).sum()
    m2 = (np.abs(img2.astype(int) - bg).sum(axis=2) > 10).sum()
    assert abs(int(m1) - int(m2)) < 0.03 * m1
    assert abs(img1.mean() - img2.mean()) < 2.0


def test_hole_is_see_through():
    s = Scene(7)
    s.mode = "part"
    p = s.params
    size = (400, 400)
    center, r = s.bounds()
    view, proj, d, half_h = cam.ortho_camera("front", center, r, 1.0)
    img, zb, _ = rz.render(s.objects(), view, proj, size, center + 3 * r * d, -d, False, s.light, False)
    pix_per_unit = size[1] / (2 * half_h)
    cx = size[0] / 2 + (p.dx - center[0]) * pix_per_unit
    cy = size[1] / 2 - (p.dy - center[1]) * pix_per_unit
    ys, xs = np.mgrid[0:size[1], 0:size[0]]
    inside = (xs - cx) ** 2 + (ys - cy) ** 2 < (0.9 * p.r_hole * pix_per_unit) ** 2
    assert np.isinf(zb[inside]).any()          # сквозь отверстие виден фон
    assert np.isfinite(zb[inside]).any()       # а часть отверстия закрыта задними стенками (закрутка)


def test_scene_info_and_reset():
    s = Scene(7)
    s.add_op("t", ml.translation(5, 0, 0))
    info = s.info()
    assert len(info) == 2 and all(i["ok"] for i in info)
    s.reset()
    assert np.allclose(s.user_matrix(), np.eye(4))


def test_render_does_not_crash_many_seeds():
    s = Scene(0)
    for seed in (0, 1, 2, 3, 99, 200):
        s.regenerate(seed)
        s.camera.orbit(37, 10)
        out, _ = wk.render_all(s, (160, 120), (80, 60))
        assert out["main"].shape == (120, 160, 3)
