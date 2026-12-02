import sys
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QFileDialog, QLabel, QComboBox, QSlider,
                             QProgressBar, QSplitter, QGroupBox, QFormLayout)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from parser import load_image
import worker

class ProcessingThread(QThread):
    result_ready = pyqtSignal(np.ndarray, object) # img, histogram
    progress_update = pyqtSignal(int)
    error_occurred = pyqtSignal(str)

    def __init__(self, img, task_type, params):
        super().__init__()
        self.img = img
        self.task_type = task_type
        self.params = params

    def run(self):
        try:
            res_img = self.img
            if self.task_type == "box_filter":
                size = self.params.get("size", 3)
                padding = self.params.get("padding", "clamp")
                kernel = worker.get_box_kernel(size)
                res_img = worker.apply_separable_filter(self.img, kernel, kernel, padding)
            elif self.task_type == "gauss_filter":
                size = self.params.get("size", 3)
                sigma = self.params.get("sigma", 1.0)
                padding = self.params.get("padding", "clamp")
                kernel = worker.get_gaussian_kernel(size, sigma)
                res_img = worker.apply_separable_filter(self.img, kernel, kernel, padding)
            elif self.task_type == "otsu":
                # Convert to grayscale first if RGB
                gray = self.to_grayscale(self.img)
                threshold = worker.compute_otsu_threshold(gray)
                res_img = worker.global_threshold(gray, threshold)
            elif self.task_type == "sauvola":
                gray = self.to_grayscale(self.img)
                res_img = worker.adaptive_threshold_sauvola(gray, self.params.get("size", 15), self.params.get("k", 0.2))
            
            hist = worker.compute_histogram(res_img)
            self.result_ready.emit(res_img, hist)
        except Exception as e:
            self.error_occurred.emit(str(e))

    def to_grayscale(self, img):
        if len(img.shape) == 3:
            # Standard luminance weights
            return (0.299 * img[:,:,0] + 0.587 * img[:,:,1] + 0.114 * img[:,:,2]).astype(np.uint8)
        return img

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lab 3: Image Processing (Variant 7)")
        self.resize(1200, 800)
        self.original_img = None
        self.processed_img = None
        
        self.init_ui()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # Toolbar
        toolbar = QHBoxLayout()
        self.btn_load = QPushButton("Загрузить изображение")
        self.btn_load.clicked.connect(self.load_file)
        toolbar.addWidget(self.btn_load)
        
        self.progress = QProgressBar()
        toolbar.addWidget(self.progress)
        
        main_layout.addLayout(toolbar)

        # Main content
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Left side: Viewers
        viewer_widget = QWidget()
        viewer_layout = QVBoxLayout(viewer_widget)
        
        self.label_orig = QLabel("Оригинал")
        self.label_orig.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_orig.setStyleSheet("border: 1px solid gray;")
        viewer_layout.addWidget(self.label_orig)
        
        self.label_proc = QLabel("Результат")
        self.label_proc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_proc.setStyleSheet("border: 1px solid gray;")
        viewer_layout.addWidget(self.label_proc)
        
        splitter.addWidget(viewer_widget)
        
        # Right side: Controls and Histograms
        sidebar = QWidget()
        sidebar_layout = QVBoxLayout(sidebar)
        
        # Histograms
        self.figure, self.ax = plt.subplots(figsize=(4, 3))
        self.canvas = FigureCanvas(self.figure)
        sidebar_layout.addWidget(self.canvas)
        
        # Controls
        ctrl_group = QGroupBox("Параметры")
        form = QFormLayout(ctrl_group)
        
        self.combo_method = QComboBox()
        self.combo_method.addItems(["Box Filter", "Gaussian Filter", "Otsu Threshold", "Sauvola Threshold"])
        form.addRow("Метод:", self.combo_method)
        
        self.slider_size = QSlider(Qt.Orientation.Horizontal)
        self.slider_size.setRange(3, 51)
        self.slider_size.setSingleStep(2)
        self.slider_size.setValue(3)
        self.label_size_val = QLabel("3")
        self.slider_size.valueChanged.connect(lambda v: self.label_size_val.setText(str(v if v%2!=0 else v+1)))
        size_layout = QHBoxLayout()
        size_layout.addWidget(self.slider_size)
        size_layout.addWidget(self.label_size_val)
        form.addRow("Размер ядра:", size_layout)
        
        self.slider_param = QSlider(Qt.Orientation.Horizontal)
        self.slider_param.setRange(1, 100) # For sigma or k
        self.slider_param.setValue(10)
        form.addRow("Доп. параметр:", self.slider_param)
        
        self.combo_padding = QComboBox()
        self.combo_padding.addItems(["clamp", "reflect"])
        form.addRow("Края:", self.combo_padding)
        
        self.btn_apply = QPushButton("Применить")
        self.btn_apply.clicked.connect(self.apply_method)
        form.addRow(self.btn_apply)
        
        sidebar_layout.addWidget(ctrl_group)
        sidebar_layout.addStretch()
        
        splitter.addWidget(sidebar)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        
        main_layout.addWidget(splitter)

    def load_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть изображение", "", "Images (*.png *.jpg *.bmp *.tiff)")
        if path:
            try:
                self.original_img = load_image(path)
                self.display_image(self.original_img, self.label_orig)
                self.processed_img = None
                self.update_histogram(worker.compute_histogram(self.original_img))
            except Exception as e:
                print(f"Error: {e}")

    def display_image(self, img, label):
        h, w = img.shape[:2]
        if len(img.shape) == 3:
            qimg = QImage(img.data, w, h, w * 3, QImage.Format.Format_RGB888)
        else:
            qimg = QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8)
        
        pixmap = QPixmap.fromImage(qimg)
        label.setPixmap(pixmap.scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def update_histogram(self, hist):
        self.ax.clear()
        if len(hist.shape) == 2: # RGB
            colors = ['red', 'green', 'blue']
            for i, color in enumerate(colors):
                self.ax.plot(hist[i], color=color, alpha=0.7)
        else: # Grayscale
            self.ax.bar(range(256), hist, color='gray')
        self.ax.set_xlim(0, 255)
        self.canvas.draw()

    def apply_method(self):
        if self.original_img is None: return
        
        method_idx = self.combo_method.currentIndex()
        size = self.slider_size.value()
        if size % 2 == 0: size += 1
        
        params = {"size": size, "padding": self.combo_padding.currentText()}
        
        if method_idx == 0:
            task = "box_filter"
        elif method_idx == 1:
            task = "gauss_filter"
            params["sigma"] = self.slider_param.value() / 10.0
        elif method_idx == 2:
            task = "otsu"
        elif method_idx == 3:
            task = "sauvola"
            params["k"] = self.slider_param.value() / 100.0
            
        self.btn_apply.setEnabled(False)
        self.progress.setRange(0, 0) # Pulsing
        
        self.thread = ProcessingThread(self.original_img, task, params)
        self.thread.result_ready.connect(self.on_processing_done)
        self.thread.start()

    def on_processing_done(self, img, hist):
        self.processed_img = img
        self.display_image(img, self.label_proc)
        self.update_histogram(hist)
        self.btn_apply.setEnabled(True)
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
