import time
import numpy as np
import clipping
import spatial

def generate_random_segments(n, bounds):
    xmin, ymin, xmax, ymax = bounds
    segments = np.random.uniform(xmin, ymin, (n, 4)).astype(np.float32)
    segments[:, 2:] = np.random.uniform(xmin, ymin, (n, 2)).astype(np.float32)
    # Scale to bounds
    segments[:, [0, 2]] = segments[:, [0, 2]] * (xmax - xmin) + xmin
    segments[:, [1, 3]] = segments[:, [1, 3]] * (ymax - ymin) + ymin
    return segments

def run_performance_test(n=500000):
    bounds = (0, 0, 1000, 1000)
    segments = generate_random_segments(n, bounds)
    aabbs = spatial.get_aabb(segments)
    
    window = (400, 400, 600, 600)
    
    # 1. Bruteforce Cohen-Sutherland
    start = time.perf_counter()
    count_cs = 0
    total_ops_cs = 0
    for i in range(n):
        s = segments[i]
        res = clipping.cohen_sutherland(s[0], s[1], s[2], s[3], *window)
        if res[4]: count_cs += 1
        total_ops_cs += res[5]
    time_cs = time.perf_counter() - start
    
    # 2. Bruteforce Liang-Barsky
    start = time.perf_counter()
    count_lb = 0
    total_ops_lb = 0
    for i in range(n):
        s = segments[i]
        res = clipping.liang_barsky(s[0], s[1], s[2], s[3], *window)
        if res[4]: count_lb += 1
        total_ops_lb += res[5]
    time_lb = time.perf_counter() - start

    # 3. AABB + CS
    start = time.perf_counter()
    mask = spatial.fast_filter_aabb(aabbs, *window)
    count_aabb = 0
    for i in range(n):
        if mask[i]:
            s = segments[i]
            res = clipping.cohen_sutherland(s[0], s[1], s[2], s[3], *window)
            if res[4]: count_aabb += 1
    time_aabb = time.perf_counter() - start

    return {
        "n": n,
        "time_cs": time_cs,
        "time_lb": time_lb,
        "time_aabb": time_aabb,
        "ops_cs": total_ops_cs / n,
        "ops_lb": total_ops_lb / n
    }
