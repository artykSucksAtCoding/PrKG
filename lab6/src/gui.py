import sys
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QGroupBox, QFormLayout, QSpinBox, QTableWidget,
                             QTableWidgetItem)
from PyQt6.QtCore import Qt, QPoint
from PyQt6.QtGui import QPainter, QColor, QPen, QPolygon

import renderer

class Viewport(QWidget):
    def __init__(self, mode="Perspective"):
        super().__init__()
        self.mode = mode # Perspective, Top, Front, Side
        self.mesh = None
        self.model_mat = np.eye(4, dtype=np.float32)
        self.view_mat = np.eye(4, dtype=np.float32)
        self.proj_mat = np.eye(4, dtype=np.float32)
        self.setMinimumSize(300, 300)
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(240, 240, 240))
        
        if self.mesh is None: return
        
        # Combined matrix
        MVP = renderer.mat_mul(self.proj_mat, renderer.mat_mul(self.view_mat, self.model_mat))
        
        # Draw edges
        painter.setPen(QPen(QColor(0, 0, 0), 1))
        w, h = self.width(), self.height()
        
        screen_verts = []
        for v in self.mesh.vertices:
            v_clip = renderer.mat_mul(MVP, v)
            # Perspective divide
            if abs(v_clip[3]) > 1e-6:
                v_ndc = v_clip[:3] / v_clip[3]
            else:
                v_ndc = v_clip[:3]
                
            # NDC to Screen
            sx = int((v_ndc[0] + 1.0) * 0.5 * w)
            sy = int((1.0 - v_ndc[1]) * 0.5 * h)
            screen_verts.append((sx, sy))
            
        for e in self.mesh.edges:
            p1, p2 = screen_verts[e[0]], screen_verts[e[1]]
            painter.drawLine(p1[0], p1[1], p2[0], p2[1])

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lab 6: Procedural 3D Part")
        self.resize(1200, 900)
        
        self.mesh = renderer.generate_part(7)
        self.init_ui()
        self.update_viewports()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        
        # Side controls
        sidebar = QWidget()
        sidebar.setFixedWidth(250)
        sidebar_layout = QVBoxLayout(sidebar)
        
        ctrl_group = QGroupBox("Генерация")
        form = QFormLayout(ctrl_group)
        self.spn_seed = QSpinBox(); self.spn_seed.setRange(0, 1000); self.spn_seed.setValue(7)
        form.addRow("Seed:", self.spn_seed)
        btn_gen = QPushButton("Сгенерировать")
        btn_gen.clicked.connect(self.generate)
        form.addRow(btn_gen)
        sidebar_layout.addWidget(ctrl_group)
        
        self.lbl_stats = QLabel("V: 0, E: 0, F: 0\nV-E+F = 0")
        sidebar_layout.addWidget(self.lbl_stats)
        
        # Matrix table
        self.table_mat = QTableWidget(4, 4)
        self.table_mat.setFixedHeight(150)
        sidebar_layout.addWidget(QLabel("Матрица Модели:"))
        sidebar_layout.addWidget(self.table_mat)
        
        sidebar_layout.addStretch()
        main_layout.addWidget(sidebar)
        
        # Viewports grid
        grid = QVBoxLayout()
        row1 = QHBoxLayout()
        self.vp_front = Viewport("Front")
        self.vp_top = Viewport("Top")
        row1.addWidget(self.vp_front); row1.addWidget(self.vp_top)
        
        row2 = QHBoxLayout()
        self.vp_side = Viewport("Side")
        self.vp_persp = Viewport("Perspective")
        row2.addWidget(self.vp_side); row2.addWidget(self.vp_persp)
        
        grid.addLayout(row1); grid.addLayout(row2)
        main_layout.addLayout(grid)

    def generate(self):
        self.mesh = renderer.generate_part(self.spn_seed.value())
        self.update_viewports()
        
    def update_viewports(self):
        V = len(self.mesh.vertices)
        E = len(self.mesh.edges)
        F = len(self.mesh.triangles)
        self.lbl_stats.setText(f"V: {V}, E: {E}, F: {F}\nV-E+F = {V-E+F}")
        
        # Setup matrices for each viewport
        aspect = 1.0
        
        # Perspective
        self.vp_persp.mesh = self.mesh
        self.vp_persp.view_mat = renderer.look_at_mat(np.array([200, 200, 200], dtype=np.float32), 
                                                      np.array([0, 0, 40], dtype=np.float32), 
                                                      np.array([0, 0, 1], dtype=np.float32))
        self.vp_persp.proj_mat = renderer.perspective_mat(np.radians(45), aspect, 1.0, 1000.0)
        
        # Front (Oxy)
        self.vp_front.mesh = self.mesh
        self.vp_front.view_mat = renderer.look_at_mat(np.array([0, 0, 200], dtype=np.float32), 
                                                      np.array([0, 0, 0], dtype=np.float32), 
                                                      np.array([0, 1, 0], dtype=np.float32))
        self.vp_front.proj_mat = renderer.scale_mat(0.005, 0.005, 0.005) # Simple orthographic
        
        # Top (Oxz)
        self.vp_top.mesh = self.mesh
        self.vp_top.view_mat = renderer.look_at_mat(np.array([0, 200, 0], dtype=np.float32), 
                                                      np.array([0, 0, 40], dtype=np.float32), 
                                                      np.array([0, 0, 1], dtype=np.float32))
        self.vp_top.proj_mat = renderer.scale_mat(0.005, 0.005, 0.005)
        
        # Side (Oyz)
        self.vp_side.mesh = self.mesh
        self.vp_side.view_mat = renderer.look_at_mat(np.array([200, 0, 0], dtype=np.float32), 
                                                      np.array([0, 0, 40], dtype=np.float32), 
                                                      np.array([0, 0, 1], dtype=np.float32))
        self.vp_side.proj_mat = renderer.scale_mat(0.005, 0.005, 0.005)
        
        for vp in [self.vp_persp, self.vp_front, self.vp_top, self.vp_side]:
            vp.update()
            
        # Update matrix table
        M = self.vp_persp.model_mat
        for i in range(4):
            for j in range(4):
                self.table_mat.setItem(i, j, QTableWidgetItem(f"{M[i, j]:.2f}"))
