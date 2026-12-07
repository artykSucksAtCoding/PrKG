"""Камеры: орбитальная перспективная и ортографические виды (спереди, сверху, сбоку)."""
import math
import numpy as np
import mathlib as ml


class OrbitCamera:
    def __init__(self, target=(0.0, 0.0, 30.0), radius=420.0, azimuth=30.0, elevation=20.0, fov=50.0):
        self.target = np.array(target, float)
        self.radius = radius
        self.azimuth = azimuth
        self.elevation = elevation
        self.fov = fov
        self.near = 1.0
        self.far = 5000.0

    def eye(self):
        az, el = math.radians(self.azimuth), math.radians(self.elevation)
        return self.target + self.radius * np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])

    def orbit(self, d_az, d_el):
        self.azimuth = (self.azimuth + d_az) % 360.0
        self.elevation = max(-89.0, min(89.0, self.elevation + d_el))

    def zoom(self, factor):
        self.radius = max(20.0, min(4000.0, self.radius * factor))

    def view(self):
        return ml.look_at(self.eye(), self.target, (0, 1, 0))

    def proj(self, aspect):
        return ml.perspective(self.fov, aspect, self.near, self.far)


ORTHO_VIEWS = {
    "front": ((0, 0, 1), (0, 1, 0), "Спереди (Oxy)"),
    "top": ((0, 1, 0), (0, 0, -1), "Сверху (Oxz)"),
    "side": ((1, 0, 0), (0, 1, 0), "Сбоку (Oyz)"),
}


def ortho_camera(kind, center, radius, aspect):
    """Возвращает (V, P) с автоцентрированием и масштабированием под окно."""
    d, up, _ = ORTHO_VIEWS[kind]
    center = np.asarray(center, float)
    dist = 3.0 * radius
    eye = center + dist * np.array(d, float)
    v = ml.look_at(eye, center, up)
    half_h = radius * 1.25
    half_w = half_h * aspect
    if half_w < radius * 1.25:
        half_w = radius * 1.25
        half_h = half_w / aspect
    p = ml.orthographic(-half_w, half_w, -half_h, half_h, 0.1, 6.0 * radius + 10.0)
    return v, p, np.array(d, float), half_h
