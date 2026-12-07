"""Интерфейс PyQt6: 4 viewport, управление преобразованиями, таблица 4x4, информационная панель."""
import numpy as np
from PyQt6.QtCore import Qt, QObject, QRunnable, QThreadPool, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                             QLineEdit, QMainWindow, QMessageBox, QPushButton, QSpinBox, QTableWidget,
                             QTableWidgetItem, QVBoxLayout, QWidget, QScrollArea)
import mathlib as ml
import parser as pr
import worker as wk
from scene import Scene

MAIN_SIZE = (640, 480)
SMALL_SIZE = (320, 240)


def to_pixmap(img):
    h, w, _ = img.shape
    qi = QImage(np.ascontiguousarray(img).data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qi)


class _Signals(QObject):
    done = pyqtSignal(object, float)


class _Job(QRunnable):
    def __init__(self, scene, signals):
        super().__init__()
        self.scene, self.signals = scene, signals

    def run(self):
        imgs, t = wk.render_all(self.scene, MAIN_SIZE, SMALL_SIZE)
        self.signals.done.emit(imgs, t)


class ViewLabel(QLabel):
    """Viewport; главное окно принимает мышь: ЛКМ — орбита, колесо — зум."""
    def __init__(self, size, interactive=False, owner=None):
        super().__init__()
        self.setFixedSize(*size)
        self.interactive, self.owner, self._last = interactive, owner, None

    def mousePressEvent(self, e):
        if self.interactive and e.button() == Qt.MouseButton.LeftButton:
            self._last = e.position()

    def mouseMoveEvent(self, e):
        if self.interactive and self._last is not None:
            d = e.position() - self._last
            self._last = e.position()
            self.owner.scene.camera.orbit(-d.x() * 0.5, d.y() * 0.5)
            self.owner.request_render()

    def mouseReleaseEvent(self, e):
        self._last = None

    def wheelEvent(self, e):
        if self.interactive:
            self.owner.scene.camera.zoom(0.9 if e.angleDelta().y() > 0 else 1.1)
            self.owner.request_render()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ЛР 6. Процедурная деталь и буква «П»")
        self.scene = Scene(7)
        self.pool = QThreadPool.globalInstance()
        self.signals = _Signals()
        self.signals.done.connect(self._on_done)
        self._busy = self._dirty = False

        self.views = {"main": ViewLabel(MAIN_SIZE, True, self)}
        for k in ("front", "top", "side"):
            self.views[k] = ViewLabel(SMALL_SIZE)
        grid = QGridLayout()
        grid.addWidget(self.views["main"], 0, 0, 2, 1)
        grid.addWidget(self.views["front"], 0, 1)
        grid.addWidget(self.views["top"], 1, 1)
        grid.addWidget(self.views["side"], 2, 1)
        left = QWidget()
        left.setLayout(grid)

        panel = QVBoxLayout()
        panel.addWidget(self._gen_box())
        panel.addWidget(self._transform_box())
        panel.addWidget(self._axis_box())
        panel.addWidget(self._matrix_box())
        panel.addWidget(self._light_box())
        panel.addWidget(self._info_box())
        panel.addStretch(1)
        right = QWidget()
        right.setLayout(panel)
        scroll = QScrollArea()
        scroll.setWidget(right)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)

        root = QHBoxLayout()
        root.addWidget(left)
        root.addWidget(scroll, 1)
        w = QWidget()
        w.setLayout(root)
        self.setCentralWidget(w)
        self.refresh_panels()
        self.request_render()

    # ---------- панели ----------
    def _gen_box(self):
        b = QGroupBox("Генерация")
        l = QGridLayout(b)
        self.seed_edit = QLineEdit("7")
        self.layers_spin = QSpinBox()
        self.layers_spin.setRange(1, 40)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Деталь", "Буква П", "Оба"])
        self.mode_combo.setCurrentIndex(2)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        btn = QPushButton("Сгенерировать")
        btn.clicked.connect(self._generate)
        l.addWidget(QLabel("Seed"), 0, 0)
        l.addWidget(self.seed_edit, 0, 1)
        l.addWidget(QLabel("Слоёв по Z"), 1, 0)
        l.addWidget(self.layers_spin, 1, 1)
        l.addWidget(QLabel("Объект"), 2, 0)
        l.addWidget(self.mode_combo, 2, 1)
        l.addWidget(btn, 3, 0, 1, 2)
        return b

    def _transform_box(self):
        b = QGroupBox("Преобразования")
        l = QGridLayout(b)
        self.t_edit, self.s_edit = QLineEdit("10 0 0"), QLineEdit("-1 1 1")
        self.ang_edit = QLineEdit("30")
        for r, (name, ed, cb) in enumerate((("Перенос dx dy dz", self.t_edit, self._do_translate),
                                            ("Масштаб sx sy sz", self.s_edit, self._do_scale))):
            btn = QPushButton("Применить")
            btn.clicked.connect(cb)
            l.addWidget(QLabel(name), r, 0)
            l.addWidget(ed, r, 1)
            l.addWidget(btn, r, 2)
        l.addWidget(QLabel("Угол, °"), 2, 0)
        l.addWidget(self.ang_edit, 2, 1)
        for i, ax in enumerate("XYZ"):
            btn = QPushButton("Поворот Ox"[:-1] + ax.lower())
            btn.clicked.connect(lambda _, a=ax: self._do_rot(a))
            l.addWidget(btn, 3, i)
        reset = QPushButton("Сброс преобразований")
        reset.clicked.connect(self._reset)
        l.addWidget(reset, 4, 0, 1, 3)
        return b

    def _axis_box(self):
        b = QGroupBox("Вращение вокруг оси P1P2")
        l = QGridLayout(b)
        self.p1_edit = QLineEdit("-60 40 0")
        self.p2_edit = QLineEdit("60 -20 80")
        self.theta_edit = QLineEdit("25")
        for e in (self.p1_edit, self.p2_edit):
            e.editingFinished.connect(self._axis_changed)
        btn = QPushButton("Повернуть на θ")
        btn.clicked.connect(self._do_axis_rot)
        l.addWidget(QLabel("P1"), 0, 0)
        l.addWidget(self.p1_edit, 0, 1)
        l.addWidget(QLabel("P2"), 1, 0)
        l.addWidget(self.p2_edit, 1, 1)
        l.addWidget(QLabel("θ, °"), 2, 0)
        l.addWidget(self.theta_edit, 2, 1)
        l.addWidget(btn, 3, 0, 1, 2)
        return b

    def _matrix_box(self):
        b = QGroupBox("Матрица модели M (4×4)")
        l = QVBoxLayout(b)
        self.table = QTableWidget(4, 4)
        self.table.setFixedHeight(130)
        self.table.horizontalHeader().setVisible(False)
        self.table.verticalHeader().setVisible(False)
        self.ops_label = QLabel("Цепочка: (пусто)")
        self.ops_label.setWordWrap(True)
        l.addWidget(self.table)
        l.addWidget(self.ops_label)
        return b

    def _light_box(self):
        b = QGroupBox("Свет и режим")
        l = QGridLayout(b)
        self.light_edit = QLineEdit("200 300 400")
        self.light_edit.editingFinished.connect(self._light_changed)
        self.point_chk = QCheckBox("Точечный источник")
        self.point_chk.stateChanged.connect(self._light_changed)
        self.render_combo = QComboBox()
        self.render_combo.addItems(["Заливка (Z-буфер)", "Каркас"])
        self.render_combo.currentIndexChanged.connect(self._light_changed)
        l.addWidget(QLabel("Положение света X Y Z"), 0, 0)
        l.addWidget(self.light_edit, 0, 1)
        l.addWidget(self.point_chk, 1, 0, 1, 2)
        l.addWidget(self.render_combo, 2, 0, 1, 2)
        return b

    def _info_box(self):
        b = QGroupBox("Информационная панель")
        l = QVBoxLayout(b)
        self.info_label = QLabel()
        self.info_label.setWordWrap(True)
        self.fps_label = QLabel("")
        l.addWidget(self.info_label)
        l.addWidget(self.fps_label)
        return b

    # ---------- действия ----------
    def _safe(self, fn):
        try:
            fn()
        except ValueError as e:
            QMessageBox.warning(self, "Ошибка ввода", str(e))

    def _generate(self):
        def go():
            self.scene.regenerate(pr.parse_seed(self.seed_edit.text()), self.layers_spin.value())
            self._changed()
        self._safe(go)

    def _mode_changed(self):
        self.scene.mode = ("part", "letter", "both")[self.mode_combo.currentIndex()]
        self._changed()

    def _do_translate(self):
        def go():
            d = pr.parse_vec3(self.t_edit.text(), "Перенос")
            self.scene.add_op("T(%g,%g,%g)" % tuple(d), ml.translation(*d))
            self._changed()
        self._safe(go)

    def _do_scale(self):
        def go():
            s = pr.parse_vec3(self.s_edit.text(), "Масштаб")
            self.scene.add_op("S(%g,%g,%g)" % tuple(s), ml.scaling(*s))
            self._changed()
        self._safe(go)

    def _do_rot(self, axis):
        def go():
            a = pr.parse_float(self.ang_edit.text(), "Угол")
            m = {"X": ml.rot_x, "Y": ml.rot_y, "Z": ml.rot_z}[axis](a)
            self.scene.add_op("R%s(%g°)" % (axis.lower(), a), m)
            self._changed()
        self._safe(go)

    def _axis_changed(self):
        def go():
            self.scene.p1 = np.array(pr.parse_vec3(self.p1_edit.text(), "P1"))
            self.scene.p2 = np.array(pr.parse_vec3(self.p2_edit.text(), "P2"))
            self.request_render()
        self._safe(go)

    def _do_axis_rot(self):
        def go():
            p1 = pr.parse_vec3(self.p1_edit.text(), "P1")
            p2 = pr.parse_vec3(self.p2_edit.text(), "P2")
            th = pr.parse_float(self.theta_edit.text(), "θ")
            self.scene.p1, self.scene.p2 = np.array(p1), np.array(p2)
            self.scene.add_op("R(P1P2,%g°)" % th, ml.rotation_about_line(p1, p2, th))
            self._changed()
        self._safe(go)

    def _reset(self):
        self.scene.reset()
        self._changed()

    def _light_changed(self, *_):
        def go():
            self.scene.light = np.array(pr.parse_vec3(self.light_edit.text(), "Свет"))
            self.scene.point_light = self.point_chk.isChecked()
            self.scene.render_mode = "solid" if self.render_combo.currentIndex() == 0 else "wire"
            self.request_render()
        self._safe(go)

    def _changed(self):
        self.refresh_panels()
        self.request_render()

    def refresh_panels(self):
        m = self.scene.user_matrix()
        for i in range(4):
            for j in range(4):
                it = QTableWidgetItem("%.4f" % m[i, j])
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, it)
        self.table.resizeColumnsToContents()
        names = [n for n, _ in self.scene.ops]
        self.ops_label.setText("Цепочка: " + (" → ".join(names) if names else "(пусто)"))
        lines = []
        for i in self.scene.info():
            c = i["centroid"]
            lines.append("<b>%s</b><br>V=%d, E=%d, F=%d; V−E+F=%d (ожидается %d) — %s<br>"
                         "Центр масс: (%.2f; %.2f; %.2f)<br>Площадь поверхности: %.1f" %
                         (i["name"], i["V"], i["E"], i["F"], i["euler"], i["expected"],
                          "OK" if i["ok"] else "ОШИБКА", c[0], c[1], c[2], i["area"]))
        p = self.scene.params
        lines.append("Параметры детали: N=%d, M=%d, Rin=%.1f, rhole=%.1f, Δ=(%.1f; %.1f), H=%.1f, α=%.1f°, k=%.3f" %
                     (p.N, p.M, p.r_in, p.r_hole, p.dx, p.dy, p.H, p.alpha, p.k_taper))
        self.info_label.setText("<br><br>".join(lines))

    # ---------- рендер в фоне (последний запрос побеждает) ----------
    def request_render(self):
        if self._busy:
            self._dirty = True
            return
        self._busy, self._dirty = True, False
        self.pool.start(_Job(self.scene.snapshot(), self.signals))

    def _on_done(self, imgs, t):
        for k, img in imgs.items():
            self.views[k].setPixmap(to_pixmap(img))
        self.fps_label.setText("Кадр: %.0f мс (%.1f FPS, 4 окна)" % (t * 1000, 1.0 / max(t, 1e-9)))
        self._busy = False
        if self._dirty:
            self.request_render()


def run():
    import sys
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
