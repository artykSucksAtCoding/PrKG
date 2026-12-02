import sys
import argparse
import clipping
import spatial
import numpy as np

def smoke_test():
    print("Running Lab 5 smoke test...")
    win = (10, 10, 90, 90)
    
    # Test Line Clipping
    res_cs = clipping.cohen_sutherland(0, 0, 100, 100, *win)
    print("CS Test:", res_cs)
    
    res_lb = clipping.liang_barsky(0, 0, 100, 100, *win)
    print("LB Test:", res_lb)
    
    # Test Polygon Clipping
    poly = [(0, 0), (100, 0), (100, 100), (0, 100)]
    clipped = clipping.sutherland_hodgman(poly, *win)
    print("Poly Test:", len(clipped), "vertices")
    
    # Test Spatial
    segments = np.array([[0,0,10,10], [50,50,60,60]], dtype=np.float32)
    aabbs = spatial.get_aabb(segments)
    mask = spatial.fast_filter_aabb(aabbs, *win)
    print("Spatial Mask:", mask)
    
    print("Smoke test passed!")
    return 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()

    if args.smoke_test:
        sys.exit(smoke_test())

    from PyQt6.QtWidgets import QApplication
    from gui import MainWindow
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
