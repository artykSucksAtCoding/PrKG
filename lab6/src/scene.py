"""Состояние сцены: объекты, цепочка преобразований, камера, свет."""
import numpy as np
import mathlib as ml
from camera import OrbitCamera
from generator import generate_part
from letter import generate_letter

MODES = ("part", "letter", "both")
OFFSETS = {"part": (-80.0, 0.0, 0.0), "letter": (95.0, 0.0, 0.0)}
COLORS = {"part": (90, 160, 255), "letter": (255, 170, 70)}


class Scene:
    def __init__(self, seed=7, layers=1):
        self.seed = seed
        self.layers = layers
        self.mode = "both"
        self.ops = []                      # список (название, матрица 4x4)
        self.p1 = np.array([-60.0, 40.0, 0.0])
        self.p2 = np.array([60.0, -20.0, 80.0])
        self.camera = OrbitCamera()
        self.light = np.array([200.0, 300.0, 400.0])
        self.point_light = False
        self.render_mode = "solid"
        self.part = None
        self.params = None
        self.letter = None
        self.regenerate()

    def regenerate(self, seed=None, layers=None):
        if seed is not None:
            self.seed = int(seed)
        if layers is not None:
            self.layers = int(layers)
        self.part, self.params = generate_part(self.seed, self.layers)
        self.letter = generate_letter(40.0, self.layers)

    def snapshot(self):
        """Независимая копия состояния для фонового рендера (меши общие, они не изменяются)."""
        import copy
        s = copy.copy(self)
        s.ops = list(self.ops)
        s.camera = copy.deepcopy(self.camera)
        s.p1, s.p2, s.light = self.p1.copy(), self.p2.copy(), self.light.copy()
        return s

    def add_op(self, name, matrix):
        self.ops.append((name, np.array(matrix, float)))

    def reset(self):
        self.ops.clear()

    def user_matrix(self):
        m = ml.identity()
        for _, op in self.ops:
            m = ml.mat_mul(op, m)          # последующая операция применяется после предыдущих
        return m

    def objects(self):
        mu = self.user_matrix()
        res = []
        single = self.mode != "both"
        for key, mesh in (("part", self.part), ("letter", self.letter)):
            if self.mode not in ("both", key):
                continue
            off = (0.0, 0.0, 0.0) if single else OFFSETS[key]
            model = ml.mat_mul(mu, ml.translation(*off))
            res.append(dict(key=key, mesh=mesh, model=model, color=COLORS[key]))
        return res

    def bounds(self):
        pts = np.vstack([o["mesh"].world(o["model"]) for o in self.objects()])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        c = (lo + hi) / 2.0
        r = float(np.sqrt(((pts - c) ** 2).sum(axis=1)).max())
        return c, max(r, 1.0)

    def info(self):
        out = []
        for o in self.objects():
            m = o["mesh"]
            c = m.centroid(o["model"])
            out.append(dict(name=m.name, V=m.V, E=m.E, F=m.F, euler=m.euler(), expected=m.euler_expected(),
                            ok=m.euler_ok() and m.is_manifold(), centroid=tuple(float(x) for x in c),
                            area=m.area(o["model"])))
        return out
