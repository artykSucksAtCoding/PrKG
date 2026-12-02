import sys
import argparse
import raster_engine

def smoke_test():
    print("Running Lab 4 smoke test...")
    # Test line algorithms
    raster_engine.step_by_step_line(0, 0, 10, 10)
    raster_engine.dda_line(0, 0, 10, 10)
    raster_engine.bresenham_line(0, 0, 10, 10)
    raster_engine.wu_line(0, 0, 10, 10)
    # Test circle and ellipse
    raster_engine.bresenham_circle(50, 50, 20)
    raster_engine.bresenham_ellipse(50, 50, 30, 20)
    
    # Test virtual grid
    grid = raster_engine.VirtualGrid(100, 100)
    grid.set_pixel(10, 10, 1.0)
    grid.clear()
    
    print("Smoke test passed!")
    return 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke-test', action='store_true', help='Run algorithms and exit')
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
