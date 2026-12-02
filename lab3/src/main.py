import sys
import argparse
import numpy as np
from PyQt6.QtWidgets import QApplication
from gui import MainWindow
import worker

def smoke_test():
    print("Running Lab 3 smoke test...")
    # Create a 100x100 dummy image
    img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    gray = (0.299 * img[:,:,0] + 0.587 * img[:,:,1] + 0.114 * img[:,:,2]).astype(np.uint8)
    
    # Test filters
    box_k = worker.get_box_kernel(3)
    worker.apply_separable_filter(img, box_k, box_k, 'clamp')
    worker.apply_separable_filter(img, box_k, box_k, 'reflect')
    
    gauss_k = worker.get_gaussian_kernel(3, 1.0)
    worker.apply_separable_filter(img, gauss_k, gauss_k, 'clamp')
    
    # Test thresholding
    otsu_t = worker.compute_otsu_threshold(gray)
    worker.global_threshold(gray, otsu_t)
    
    worker.adaptive_threshold_sauvola(gray, 15, 0.2)
    
    # Test histogram
    worker.compute_histogram(img)
    worker.compute_histogram(gray)
    
    print("Smoke test passed!")
    return 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke-test', action='store_true', help='Run algorithms on dummy data and exit')
    args = parser.parse_args()

    if args.smoke_test:
        sys.exit(smoke_test())

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
