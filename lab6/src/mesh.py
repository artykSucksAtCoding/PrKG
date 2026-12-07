"""Индексная геометрия: Vertices (однородные [x,y,z,1]) + Triangles/Edges (индексы)."""
import numpy as np
import mathlib as ml


class Mesh:
    def __init__(self, name, vertices, triangles, genus):
        self.name = name
        self.vertices = np.asarray(vertices, float).reshape(-1, 4)
        self.triangles = np.asarray(triangles, int).reshape(-1, 3)
        self.genus = genus
        self._edges = None

    @property
    def edges(self):
        if self._edges is None:
            s = set()
            for a, b, c in self.triangles:
                for u, v in ((a, b), (b, c), (c, a)):
                    s.add((min(u, v), max(u, v)))
            self._edges = sorted(s)
        return self._edges

    @property
    def V(self):
        return len(self.vertices)

    @property
    def E(self):
        return len(self.edges)

    @property
    def F(self):
        return len(self.triangles)

    def euler(self):
        return self.V - self.E + self.F

    def euler_expected(self):
        return 2 - 2 * self.genus

    def euler_ok(self):
        return self.euler() == self.euler_expected()

    def is_manifold(self):
        cnt = {}
        for a, b, c in self.triangles:
            for u, v in ((a, b), (b, c), (c, a)):
                k = (min(u, v), max(u, v))
                cnt[k] = cnt.get(k, 0) + 1
        return all(n == 2 for n in cnt.values())

    def has_duplicate_vertices(self, eps=1e-9):
        keys = {tuple(np.round(v[:3] / eps).astype(np.int64)) for v in self.vertices}
        return len(keys) != self.V

    def world(self, model=None):
        m = ml.identity() if model is None else model
        return ml.transform_points(m, self.vertices)[:, :3]

    def _tri_vecs(self, model=None):
        w = self.world(model)
        t = self.triangles
        return w[t[:, 0]], w[t[:, 1]], w[t[:, 2]]

    def area(self, model=None):
        a, b, c = self._tri_vecs(model)
        n = ml.cross_rows(b - a, c - a)
        return float(0.5 * np.sqrt((n * n).sum(axis=1)).sum())

    def volume(self, model=None):
        """Объём по теореме Гаусса; > 0 при внешних нормалях (CCW снаружи)."""
        a, b, c = self._tri_vecs(model)
        n = ml.cross_rows(b, c)
        return float((a * n).sum() / 6.0)

    def centroid(self, model=None):
        w = self.world(model)
        return w.sum(axis=0) / len(w)
