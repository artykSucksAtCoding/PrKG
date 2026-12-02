import sys
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QGroupBox, QFormLayout, QSpinBox)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QPainter, QColor, QPen

import clipping
import spatial
import worker

class ClippingWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(800, 600)
        self.window_rect = (200, 200, 600, 400) # xmin, ymin, xmax, ymax
        self.segments = worker.generate_random_segments(1000, (0, 0, 800, 600))
        self.aabbs = spatial.get_aabb(self.segments)
        self.polygon = [(100, 100), (400, 50), (700, 300), (300, 500)]
        self.mode = "Segments" # Segments or Polygon
        self.algo = "Cohen-Sutherland"
        
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(255, 255, 255))
        
        # Draw Window
        painter.setPen(QPen(QColor(255, 0, 0), 2))
        w_xmin, w_ymin, w_xmax, w_ymax = self.window_rect
        painter.drawRect(int(w_xmin), int(w_ymin), int(w_xmax - w_xmin), int(w_ymax - w_ymin))
        
        if self.mode == "Segments":
            # Draw Original Segments (light gray)
            painter.setPen(QPen(QColor(200, 200, 200), 1))
            for s in self.segments:
                painter.drawLine(int(s[0]), int(s[1]), int(s[2]), int(s[3]))
            
            # Draw Clipped Segments (blue)
            painter.setPen(QPen(QColor(0, 0, 255), 2))
            for s in self.segments:
                if self.algo == "Cohen-Sutherland":
                    res = clipping.cohen_sutherland(s[0], s[1], s[2], s[3], *self.window_rect)
                else:
                    res = clipping.liang_barsky(s[0], s[1], s[2], s[3], *self.window_rect)
                
                if res[4]:
                    painter.drawLine(int(res[0]), int(res[1]), int(res[2]), int(res[3]))
        else:
            # Draw Original Polygon (light gray)
            painter.setPen(QPen(QColor(200, 200, 200), 1))
            for i in range(len(self.polygon)):
                p1, p2 = self.polygon[i], self.polygon[(i+1)%len(self.polygon)]
                painter.drawLine(int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))
            
            # Draw Clipped Polygon (green)
            clipped = clipping.sutherland_hodgman(self.polygon, *self.window_rect)
            if len(clipped) > 1:
                painter.setPen(QPen(QColor(0, 150, 0), 2))
                for i in range(len(clipped)):
                    p1, p2 = clipped[i], clipped[(i+1)%len(clipped)]
                    painter.drawLine(int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lab 5: Clipping Algorithms")
        self.resize(1000, 700)
        
        self.clip_widget = ClippingWidget()
        self.init_ui()
        
        # 60 FPS Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_scene)
        self.timer.start(16)
        self.angle = 0

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        
        sidebar = QWidget()
        sidebar.setFixedWidth(200)
        sidebar_layout = QVBoxLayout(sidebar)
        
        self.btn_mode = QPushButton("Switch Mode (Seg/Poly)")
        self.btn_mode.clicked.connect(self.toggle_mode)
        sidebar_layout.addWidget(self.btn_mode)
        
        self.btn_algo = QPushButton("Switch Algo (CS/LB)")
        self.btn_algo.clicked.connect(self.toggle_algo)
        sidebar_layout.addWidget(self.btn_algo)
        
        self.btn_bench = QPushButton("Run Stress Test (500k)")
        self.btn_bench.clicked.connect(self.run_bench)
        sidebar_layout.addWidget(self.btn_bench)
        
        self.label_info = QLabel("FPS: 60")
        sidebar_layout.addWidget(self.label_info)
        sidebar_layout.addStretch()
        
        layout.addWidget(sidebar)
        layout.addWidget(self.clip_widget)

    def toggle_mode(self):
        self.clip_widget.mode = "Polygon" if self.clip_widget.mode == "Segments" else "Segments"
    
    def toggle_algo(self):
        self.clip_widget.algo = "Liang-Barsky" if self.clip_widget.algo == "Cohen-Sutherland" else "Cohen-Sutherland"

    def run_bench(self):
        res = worker.run_performance_test()
        print("Bench Results:", res)
        self.label_info.setText(f"CS: {res['time_cs']:.3f}s\nLB: {res['time_lb']:.3f}s\nAABB+CS: {res['time_aabb']:.3f}s")

    def update_scene(self):
        # Move window slightly for 60fps demo
        self.angle += 0.05
        cx, cy = 400, 300
        r = 100
        x, y = cx + r * np.cos(self.angle), cy + r * np.sin(self.angle)
        self.clip_widget.window_rect = (x - 100, y - 100, x + 100, y + 100)
        self.clip_widget.update()
