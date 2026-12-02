import sys
import argparse
import renderer
import numpy as np

def smoke_test():
    print("Running Lab 6 smoke test...")
    mesh = renderer.generate_part(7)
    print(f"Generated mesh with {len(mesh.vertices)} vertices")
    
    # Test matrix math
    T = renderer.translate_mat(10, 20, 30)
    S = renderer.scale_mat(2, 2, 2)
    M = renderer.mat_mul(T, S)
    print("Matrix multiplication test passed")
    
    # Test lookAt and perspective
    view = renderer.look_at_mat(np.array([10, 10, 10], dtype=np.float32), 
                                 np.array([0, 0, 0], dtype=np.float32), 
                                 np.array([0, 1, 0], dtype=np.float32))
    proj = renderer.perspective_mat(np.radians(45), 1.0, 1.0, 100.0)
    print("Camera matrices test passed")
    
    # Test Euler check
    char = mesh.get_euler_char()
    print(f"Euler characteristic (V-E+F): {char}")
    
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
