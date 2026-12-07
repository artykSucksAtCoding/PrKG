"""PyQt6: визуализация отсечения. ЛКМ по окну — перетаскивание окна, ЛКМ вне окна — сдвиг сцены, колесо — масштаб."""
import time
import numpy as np
from PyQt6.QtCore import Qt, QPointF, QRectF
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
                             QMessageBox, QPushButton, QVBoxLayout, QWidget)
import clipping as cl
import parser as pr
import spatial as sp
import worker as wk

DEMO = """5
-20 30 120 60
10 10 90 90
-30 -30 130 130
50 -40 50 140
120 20 140 80
0 0 100 100
polygon 3
-20 30
60 -30
130 120
polygon 8
10 -40
90 -40
90 90
70 90
70 -10
30 -10
30 90
10 90
"""


class Canvas(QWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.setMinimumSize(760, 620)
        self.scale, self.ox, self.oy = 4.0, 150.0, 480.0
        self.drag = None

    def w2s(self, x, y):
        return QPointF(self.ox + x * self.scale, self.oy - y * self.scale)

    def s2w(self, p):
        return (p.x() - self.ox) / self.scale, (self.oy - p.y()) / self.scale

    def mousePressEvent(self, e):
        wx, wy = self.s2w(e.position())
        xmin, ymin, xmax, ymax = self.owner.window
        inside = xmin <= wx <= xmax and ymin <= wy <= ymax
        self.drag = ("win" if inside else "pan", e.position(), self.owner.window)
        if not inside:
            self.drag = ("pan", e.position(), (self.ox, self.oy))

    def mouseMoveEvent(self, e):
        if not self.drag:
            return
        kind, p0, orig = self.drag
        d = e.position() - p0
        if kind == "win":
            dx, dy = d.x() / self.scale, -d.y() / self.scale
            self.owner.window = (orig[0] + dx, orig[1] + dy, orig[2] + dx, orig[3] + dy)
        else:
            self.ox, self.oy = orig[0] + d.x(), orig[1] + d.y()
        self.owner.recompute()

    def mouseReleaseEvent(self, e):
        self.drag = None

    def wheelEvent(self, e):
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        p = e.position()
        wx, wy = self.s2w(p)
        self.scale = max(0.05, min(500.0, self.scale * f))
        self.ox, self.oy = p.x() - wx * self.scale, p.y() + wy * self.scale
        self.update()

    def _nice(self):
        raw = 60 / self.scale
        for m in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000):
            if m >= raw:
                return m
        return 10000

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(250, 250, 250))
        step = self._nice()
        W, H = self.width(), self.height()
        x0, y1 = self.s2w(QPointF(0, 0))
        x1, y0 = self.s2w(QPointF(W, H))
        p.setPen(QPen(QColor(225, 225, 225), 1))
        gx = int(x0 // step) * step
        while gx <= x1:
            p.drawLine(self.w2s(gx, y0), self.w2s(gx, y1))
            gx += step
        gy = int(y0 // step) * step
        while gy <= y1:
            p.drawLine(self.w2s(x0, gy), self.w2s(x1, gy))
            gy += step
        p.setPen(QPen(QColor(40, 40, 40), 1.5))
        p.drawLine(self.w2s(x0, 0), self.w2s(x1, 0))
        p.drawLine(self.w2s(0, y0), self.w2s(0, y1))
        p.setPen(QColor(60, 60, 60))
        gx = int(x0 // step) * step
        while gx <= x1:
            p.drawText(self.w2s(gx, 0) + QPointF(2, 12), "%g" % gx)
            gx += step
        gy = int(y0 // step) * step
        while gy <= y1:
            if gy != 0:
                p.drawText(self.w2s(0, gy) + QPointF(4, -2), "%g" % gy)
            gy += step
        o = self.owner
        xmin, ymin, xmax, ymax = o.window
        a, b = self.w2s(xmin, ymax), self.w2s(xmax, ymin)
        p.setPen(QPen(QColor(0, 150, 60), 2))
        p.drawRect(QRectF(a, b))
        p.setPen(QPen(QColor(150, 150, 150), 1))
        for s in o.segs[:20000]:
            p.drawLine(self.w2s(s[0], s[1]), self.w2s(s[2], s[3]))
        p.setPen(QPen(QColor(220, 30, 30), 2.5))
        for s in o.visible[:20000]:
            p.drawLine(self.w2s(s[0], s[1]), self.w2s(s[2], s[3]))
        for poly in o.polys:
            p.setPen(QPen(QColor(70, 70, 200), 1, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(QPolygonF([self.w2s(*v) for v in poly]))
        p.setPen(QPen(QColor(200, 30, 30), 2))
        p.setBrush(QColor(230, 60, 60, 110))
        for poly in o.clipped:
            p.drawPolygon(QPolygonF([self.w2s(*v) for v in poly]))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ЛР 5. Отсечение отрезков и многоугольников (вариант 7)")
        self.segs, self.window, self.polys = pr.parse_text(DEMO)
        self.visible, self.clipped = [], []
        self.big = None
        self.tree = None
        self.canvas = Canvas(self)
        self.alg = QComboBox()
        self.alg.addItems(["Сазерленд–Коэн", "Лианг–Барски"])
        self.alg.currentIndexChanged.connect(self.recompute)
        self.palg = QComboBox()
        self.palg.addItems(["Авто (выпуклый — Сазерленд–Ходжман)", "Уайлер–Атертон"])
        self.palg.currentIndexChanged.connect(self.recompute)
        self.use_tree = QCheckBox("Quadtree")
        self.use_tree.stateChanged.connect(self.recompute)
        b1, b2 = QPushButton("Открыть файл…"), QPushButton("500 000 отрезков")
        b1.clicked.connect(self.open_file)
        b2.clicked.connect(self.make_big)
        self.stat = QLabel("")
        self.stat.setWordWrap(True)
        side = QVBoxLayout()
        for w in (b1, b2, QLabel("Отрезки"), self.alg, QLabel("Многоугольники"), self.palg, self.use_tree, self.stat):
            side.addWidget(w)
        side.addStretch(1)
        sw = QWidget()
        sw.setLayout(side)
        sw.setFixedWidth(260)
        root = QHBoxLayout()
        root.addWidget(self.canvas, 1)
        root.addWidget(sw)
        c = QWidget()
        c.setLayout(root)
        self.setCentralWidget(c)
        self.recompute()

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Входной файл", "", "Текст (*.txt)")
        if not path:
            return
        try:
            self.segs, self.window, self.polys = pr.parse_file(path)
            self.big = self.tree = None
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Ошибка", str(e))
            return
        self.recompute()

    def make_big(self):
        self.big = wk.make_dataset(500000)
        self.tree = sp.QuadTree(self.big, (0, 0, 10000, 10000))
        self.segs, self.polys = [], []
        self.window = (3000.0, 3000.0, 4500.0, 4100.0)
        self.canvas.scale, self.canvas.ox, self.canvas.oy = 0.06, 20.0, 600.0
        self.recompute()

    def recompute(self, *_):
        t = time.perf_counter()
        w = self.window
        if self.big is not None:
            if self.use_tree.isChecked():
                full, out = self.tree.clip(w)
                vis = np.vstack([full, out])
            else:
                m = sp.aabb_mask(self.big, w)
                vis = sp.liang_barsky_vec(self.big[m], w)[1]
            self.visible = vis
            self.clipped = []
            self.segs = []
            n = len(self.big)
        else:
            m = "cohen" if self.alg.currentIndex() == 0 else "liang"
            self.visible = wk.clip_segments(self.segs, w, m)
            self.clipped = wk.clip_polygons(self.polys, w, "auto" if self.palg.currentIndex() == 0 else "weiler")
            n = len(self.segs)
        dt = time.perf_counter() - t
        self.stat.setText("Отрезков: %d, видимых: %d\nМногоугольников после отсечения: %d\nВремя: %.2f мс (%.0f FPS)"
                          % (n, len(self.visible), len(self.clipped), dt * 1000, 1 / max(dt, 1e-9)))
        self.canvas.update()


def run():
    import sys
    app = QApplication(sys.argv)
    w = MainWindow()
    w.resize(1100, 680)
    w.show()
    sys.exit(app.exec())
