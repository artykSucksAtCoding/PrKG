import numpy as np
from numba import njit

EPS = 1e-7

@njit(cache=True)
def get_code(x, y, xmin, ymin, xmax, ymax):
    code = 0
    if x < xmin - EPS: code |= 1
    elif x > xmax + EPS: code |= 2
    if y < ymin - EPS: code |= 4
    elif y > ymax + EPS: code |= 8
    return code

@njit(cache=True)
def cohen_sutherland(x0, y0, x1, y1, xmin, ymin, xmax, ymax):
    code0 = get_code(x0, y0, xmin, ymin, xmax, ymax)
    code1 = get_code(x1, y1, xmin, ymin, xmax, ymax)
    ops = 0
    
    while True:
        if not (code0 | code1): # Accept
            return x0, y0, x1, y1, True, ops
        if code0 & code1: # Reject
            return 0.0, 0.0, 0.0, 0.0, False, ops
        
        # Pick one outside point
        code_out = code0 if code0 else code1
        ops += 1 # Comparison
        
        if code_out & 8: # Top
            x = x0 + (x1 - x0) * (ymax - y0) / (y1 - y0)
            y = ymax
            ops += 3 # Mul, div, sub
        elif code_out & 4: # Bottom
            x = x0 + (x1 - x0) * (ymin - y0) / (y1 - y0)
            y = ymin
            ops += 3
        elif code_out & 2: # Right
            y = y0 + (y1 - y0) * (xmax - x0) / (x1 - x0)
            x = xmax
            ops += 3
        elif code_out & 1: # Left
            y = y0 + (y1 - y0) * (xmin - x0) / (x1 - x0)
            x = xmin
            ops += 3
        else:
            x, y = 0.0, 0.0 # Should not happen
            
        if code_out == code0:
            x0, y0 = x, y
            code0 = get_code(x0, y0, xmin, ymin, xmax, ymax)
        else:
            x1, y1 = x, y
            code1 = get_code(x1, y1, xmin, ymin, xmax, ymax)

@njit(cache=True)
def liang_barsky(x0, y0, x1, y1, xmin, ymin, xmax, ymax):
    dx = x1 - x0
    dy = y1 - y0
    p = [-dx, dx, -dy, dy]
    q = [x0 - xmin, xmax - x0, y0 - ymin, ymax - y0]
    t1, t2 = 0.0, 1.0
    ops = 0
    
    for i in range(4):
        if abs(p[i]) < EPS:
            if q[i] < -EPS: return 0.0, 0.0, 0.0, 0.0, False, ops
        else:
            t = q[i] / p[i]
            ops += 1 # Div
            if p[i] < 0:
                if t > t1: t1 = t
            else:
                if t < t2: t2 = t
                
    if t1 <= t2 + EPS:
        rx0 = x0 + t1 * dx
        ry0 = y0 + t1 * dy
        rx1 = x0 + t2 * dx
        ry1 = y0 + t2 * dy
        ops += 4 # Mul/Add
        return rx0, ry0, rx1, ry1, True, ops
    return 0.0, 0.0, 0.0, 0.0, False, ops

# Weiler-Atherton is complex for Numba, so we'll implement Sutherland-Hodgman first
# and add W-A in pure Python/Numba if possible.
@njit(cache=True)
def clip_polygon_edge(poly, edge_pt1, edge_pt2, xmin, ymin, xmax, ymax, edge_idx):
    # edge_idx: 0-left, 1-right, 2-bottom, 3-top
    new_poly = []
    if len(poly) == 0: return new_poly
    
    def is_inside(p, edge_idx, xmin, ymin, xmax, ymax):
        if edge_idx == 0: return p[0] >= xmin - EPS
        if edge_idx == 1: return p[0] <= xmax + EPS
        if edge_idx == 2: return p[1] >= ymin - EPS
        if edge_idx == 3: return p[1] <= ymax + EPS
        return False
    
    def intersect(p1, p2, edge_idx, xmin, ymin, xmax, ymax):
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        if edge_idx == 0: # x = xmin
            y = p1[1] + dy * (xmin - p1[0]) / dx
            return xmin, y
        if edge_idx == 1: # x = xmax
            y = p1[1] + dy * (xmax - p1[0]) / dx
            return xmax, y
        if edge_idx == 2: # y = ymin
            x = p1[0] + dx * (ymin - p1[1]) / dy
            return x, ymin
        if edge_idx == 3: # y = ymax
            x = p1[0] + dx * (ymax - p1[1]) / dy
            return x, ymax
        return 0.0, 0.0

    for i in range(len(poly)):
        p1 = poly[i]
        p2 = poly[(i + 1) % len(poly)]
        
        in1 = is_inside(p1, edge_idx, xmin, ymin, xmax, ymax)
        in2 = is_inside(p2, edge_idx, xmin, ymin, xmax, ymax)
        
        if in1 and in2:
            new_poly.append(p2)
        elif in1 and not in2:
            new_poly.append(intersect(p1, p2, edge_idx, xmin, ymin, xmax, ymax))
        elif not in1 and in2:
            new_poly.append(intersect(p1, p2, edge_idx, xmin, ymin, xmax, ymax))
            new_poly.append(p2)
            
    return new_poly

def sutherland_hodgman(poly, xmin, ymin, xmax, ymax):
    res = poly
    for i in range(4):
        res = clip_polygon_edge(res, None, None, xmin, ymin, xmax, ymax, i)
    return res
