"""Ручная матричная алгебра 4x4, векторы и проекции (без готовых математических классов)."""
import math
import numpy as np


def identity():
    m = np.zeros((4, 4))
    for i in range(4):
        m[i, i] = 1.0
    return m


def mat_mul(a, b):
    r = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            s = 0.0
            for k in range(4):
                s += a[i, k] * b[k, j]
            r[i, j] = s
    return r


def chain(*ms):
    """Произведение M1 * M2 * ... * Mn (применяется справа налево)."""
    r = identity()
    for m in ms:
        r = mat_mul(r, m)
    return r


def mat_vec(m, v):
    return np.array([sum(m[i, k] * v[k] for k in range(4)) for i in range(4)])


def transform_points(m, pts):
    """pts: (N,4) однородные координаты -> (N,4)."""
    out = np.empty_like(pts, dtype=float)
    for i in range(4):
        out[:, i] = (m[i, 0] * pts[:, 0] + m[i, 1] * pts[:, 1]
                     + m[i, 2] * pts[:, 2] + m[i, 3] * pts[:, 3])
    return out


def translation(dx, dy, dz):
    m = identity()
    m[0, 3], m[1, 3], m[2, 3] = dx, dy, dz
    return m


def scaling(sx, sy, sz):
    m = identity()
    m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
    return m


def rot_x(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = identity()
    m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    return m


def rot_y(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = identity()
    m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    m = identity()
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross3(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


def cross_rows(a, b):
    """Векторное произведение для массивов (N,3)."""
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
                     a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                     a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)


def norm3(a):
    return math.sqrt(dot3(a, a))


def normalize3(a):
    n = norm3(a)
    if n < 1e-12:
        raise ValueError("Нулевой вектор")
    return np.array([a[0] / n, a[1] / n, a[2] / n])


def det3(m):
    a = m
    return (a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
            - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
            + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0]))


def rotation_axis(u, theta_deg):
    """Матрица Родрига для единичной оси u: R = I*cos + (1-cos)*u*u^T + sin*[u]x."""
    u = normalize3(np.asarray(u, float))
    c, s = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    t = 1.0 - c
    x, y, z = u
    m = identity()
    m[0, 0], m[0, 1], m[0, 2] = t * x * x + c, t * x * y - s * z, t * x * z + s * y
    m[1, 0], m[1, 1], m[1, 2] = t * x * y + s * z, t * y * y + c, t * y * z - s * x
    m[2, 0], m[2, 1], m[2, 2] = t * x * z - s * y, t * y * z + s * x, t * z * z + c
    return m


def rotation_about_line(p1, p2, theta_deg):
    """Поворот вокруг оси P1P2: T(P1) * R(u, theta) * T(-P1)."""
    p1 = np.asarray(p1, float)
    p2 = np.asarray(p2, float)
    u = normalize3(p2 - p1)
    return chain(translation(*p1), rotation_axis(u, theta_deg), translation(*(-p1)))


def look_at(eye, target, up):
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    f = normalize3(target - eye)
    r = normalize3(cross3(f, up))
    u = cross3(r, f)
    m = identity()
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[0, 3], m[1, 3], m[2, 3] = -dot3(r, eye), -dot3(u, eye), dot3(f, eye)
    return m


def perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def orthographic(l, r, b, t, n, f):
    m = identity()
    m[0, 0], m[0, 3] = 2.0 / (r - l), -(r + l) / (r - l)
    m[1, 1], m[1, 3] = 2.0 / (t - b), -(t + b) / (t - b)
    m[2, 2], m[2, 3] = -2.0 / (f - n), -(f + n) / (f - n)
    return m
