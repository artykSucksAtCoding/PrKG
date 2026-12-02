import sys
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QComboBox, QSpinBox, QGroupBox, QFormLayout,
                             QScrollArea)
from PyQt6.QtCore import Qt, QRectF
from PyQt6.QtGui import QPainter, QColor, QPen, QBrush

import raster_engine
import worker

class GridPainter(QWidget):
    def __init__(self, grid):
        super().__init__()
        self.grid = grid
        self.cell_size = 20
        self.offset_x = 0
        self.offset_y = 0
        self.setMinimumSize(800, 600)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(255, 255, 255))
        
        w, h = self.width(), self.height()
        
        # Center of the widget in screen pixels
        screen_cx = w // 2
        screen_cy = h // 2
        
        # Center of the grid in grid units
        grid_cx = self.grid.width // 2
        grid_cy = self.grid.height // 2
        
        # Draw grid lines
        pen = QPen(QColor(220, 220, 220), 1)
        painter.setPen(pen)
        
        # Vertical lines
        # Start from center and go left and right
        for i in range(-grid_cx, grid_cx + 1):
            x = screen_cx + i * self.cell_size
            painter.drawLine(x, 0, x, h)
            
        # Horizontal lines
        # Start from center and go up and down
        for i in range(-grid_cy, grid_cy + 1):
            y = screen_cy + i * self.cell_size
            painter.drawLine(0, y, w, y)
            
        # Draw axes
        painter.setPen(QPen(QColor(0, 0, 0), 2))
        # Y axis
        painter.drawLine(screen_cx, 0, screen_cx, h)
        # X axis
        painter.drawLine(0, screen_cy, w, screen_cy)

        # Draw pixels from virtual grid
        for y in range(self.grid.height):
            for x in range(self.grid.width):
                intensity = self.grid.grid[y, x]
                if intensity > 0:
                    color = QColor(0, 0, 0, int(intensity * 255))
                    painter.setBrush(QBrush(color))
                    painter.setPen(Qt.PenStyle.NoPen)
                    
                    # Map grid coordinates to screen
                    # In grid: (50, 50) is logical (0, 0)
                    # screen_cx, screen_cy is logical (0, 0)
                    screen_x = screen_cx + (x - grid_cx) * self.cell_size
                    screen_y = screen_cy - (y - grid_cy) * self.cell_size - self.cell_size
                    painter.drawRect(screen_x, screen_y, self.cell_size, self.cell_size)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lab 4: Raster Algorithms")
        self.resize(1100, 800)
        
        self.virtual_grid = raster_engine.VirtualGrid(100, 100)
        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # Left side: Controls
        sidebar = QWidget()
        sidebar.setFixedWidth(250)
        sidebar_layout = QVBoxLayout(sidebar)
        
        form_group = QGroupBox("Параметры")
        form = QFormLayout(form_group)
        
        self.combo_algo = QComboBox()
        self.combo_algo.addItems(["Step-by-Step", "DDA", "Bresenham Line", "Bresenham Circle", "Wu Line", "Bresenham Ellipse"])
        form.addRow("Алгоритм:", self.combo_algo)
        
        self.spn_x0 = QSpinBox(); self.spn_x0.setRange(-50, 50); form.addRow("X0:", self.spn_x0)
        self.spn_y0 = QSpinBox(); self.spn_y0.setRange(-50, 50); form.addRow("Y0:", self.spn_y0)
        self.spn_x1 = QSpinBox(); self.spn_x1.setRange(-50, 50); self.spn_x1.setValue(10); form.addRow("X1/R:", self.spn_x1)
        self.spn_y1 = QSpinBox(); self.spn_y1.setRange(-50, 50); self.spn_y1.setValue(10); form.addRow("Y1/Ry:", self.spn_y1)
        
        self.btn_draw = QPushButton("Нарисовать")
        self.btn_draw.clicked.connect(self.draw_primitive)
        form.addRow(self.btn_draw)
        
        self.btn_clear = QPushButton("Очистить")
        self.btn_clear.clicked.connect(self.clear_grid)
        form.addRow(self.btn_clear)
        
        sidebar_layout.addWidget(form_group)
        
        self.btn_bench = QPushButton("Запустить бенчмарк")
        self.btn_bench.clicked.connect(self.run_benchmark)
        sidebar_layout.addWidget(self.btn_bench)
        
        self.label_info = QLabel("Координаты: (0,0) в центре")
        sidebar_layout.addWidget(self.label_info)
        sidebar_layout.addStretch()
        
        layout.addWidget(sidebar)

        # Right side: Grid
        self.painter = GridPainter(self.virtual_grid)
        layout.addWidget(self.painter)

    def draw_primitive(self):
        algo = self.combo_algo.currentText()
        x0, y0 = self.spn_x0.value(), self.spn_y0.value()
        x1, y1 = self.spn_x1.value(), self.spn_y1.value()
        
        # Center of grid
        cx, cy = self.virtual_grid.width // 2, self.virtual_grid.height // 2
        
        pixels = []
        if algo == "Step-by-Step":
            pixels = raster_engine.step_by_step_line(cx + x0, cy + y0, cx + x1, cy + y1)
        elif algo == "DDA":
            pixels = raster_engine.dda_line(cx + x0, cy + y0, cx + x1, cy + y1)
        elif algo == "Bresenham Line":
            pixels = raster_engine.bresenham_line(cx + x0, cy + y0, cx + x1, cy + y1)
        elif algo == "Bresenham Circle":
            pixels = raster_engine.bresenham_circle(cx + x0, cy + y0, x1)
        elif algo == "Wu Line":
            pixels = raster_engine.wu_line(cx + x0, cy + y0, cx + x1, cy + y1)
        elif algo == "Bresenham Ellipse":
            pixels = raster_engine.bresenham_ellipse(cx + x0, cy + y0, x1, y1)
            
        for px in pixels:
            self.virtual_grid.set_pixel(px[0], px[1], px[2])
        self.painter.update()

    def clear_grid(self):
        self.virtual_grid.clear()
        self.painter.update()

    def run_benchmark(self):
        results = worker.run_benchmarks()
        print("Results:", results)
        self.label_info.setText(f"DDA 100k: {results['line_times_dda'][-1]:.3f}s\nBresenham 100k: {results['line_times_bres'][-1]:.3f}s")
