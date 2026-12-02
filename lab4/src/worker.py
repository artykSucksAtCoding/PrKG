import time
import random
import numpy as np
import raster_engine

def run_benchmarks():
    print("Starting benchmarks...")
    
    # 1. 100,000 lines
    line_counts = [100, 1000, 10000, 100000]
    line_times_dda = []
    line_times_bres = []
    
    for count in line_counts:
        # DDA
        start = time.perf_counter()
        for _ in range(count):
            x0, y0 = random.randint(0, 1000), random.randint(0, 1000)
            x1, y1 = random.randint(0, 1000), random.randint(0, 1000)
            raster_engine.dda_line(x0, y0, x1, y1)
        line_times_dda.append(time.perf_counter() - start)
        
        # Bresenham
        start = time.perf_counter()
        for _ in range(count):
            x0, y0 = random.randint(0, 1000), random.randint(0, 1000)
            x1, y1 = random.randint(0, 1000), random.randint(0, 1000)
            raster_engine.bresenham_line(x0, y0, x1, y1)
        line_times_bres.append(time.perf_counter() - start)
        
    print(f"DDA 100k lines: {line_times_dda[-1]:.4f}s")
    print(f"Bresenham 100k lines: {line_times_bres[-1]:.4f}s")
    
    # 2. 50,000 circles
    circle_counts = [100, 1000, 10000, 50000]
    circle_times = []
    for count in circle_counts:
        start = time.perf_counter()
        for _ in range(count):
            xc, yc = random.randint(200, 800), random.randint(200, 800)
            r = random.randint(1, 200)
            raster_engine.bresenham_circle(xc, yc, r)
        circle_times.append(time.perf_counter() - start)
    print(f"Bresenham 50k circles: {circle_times[-1]:.4f}s")
    
    return {
        "line_counts": line_counts,
        "line_times_dda": line_times_dda,
        "line_times_bres": line_times_bres,
        "circle_counts": circle_counts,
        "circle_times": circle_times
    }
