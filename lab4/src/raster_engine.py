import numpy as np
from numba import njit

class IRasterTarget:
    def set_pixel(self, x, y, intensity):
        pass

class VirtualGrid(IRasterTarget):
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=np.float32)

    def set_pixel(self, x, y, intensity):
        if 0 <= x < self.width and 0 <= y < self.height:
            # We take the maximum intensity if multiple primitives overlap
            self.grid[int(y), int(x)] = max(self.grid[int(y), int(x)], float(intensity))

    def clear(self):
        self.grid.fill(0)

@njit(cache=True)
def dda_line(x0, y0, x1, y1):
    dx = x1 - x0
    dy = y1 - y0
    steps = int(max(abs(dx), abs(dy)))
    if steps == 0:
        return [(int(round(x0)), int(round(y0)), 1.0)]
    
    x_inc = dx / steps
    y_inc = dy / steps
    
    pixels = []
    x, y = x0, y0
    for _ in range(steps + 1):
        pixels.append((int(round(x)), int(round(y)), 1.0))
        x += x_inc
        y += y_inc
    return pixels

@njit(cache=True)
def step_by_step_line(x0, y0, x1, y1):
    dx = x1 - x0
    dy = y1 - y0
    pixels = []
    if abs(dx) >= abs(dy):
        if dx == 0:
            pixels.append((int(round(x0)), int(round(y0)), 1.0))
            return pixels
        if x0 > x1:
            x0, x1, y0, y1 = x1, x0, y1, y0
        k = dy / dx
        for x in range(int(round(x0)), int(round(x1)) + 1):
            y = y0 + k * (x - x0)
            pixels.append((int(x), int(round(y)), 1.0))
    else:
        if dy == 0:
            pixels.append((int(round(x0)), int(round(y0)), 1.0))
            return pixels
        if y0 > y1:
            x0, x1, y0, y1 = x1, x0, y1, y0
        k_inv = dx / dy
        for y in range(int(round(y0)), int(round(y1)) + 1):
            x = x0 + k_inv * (y - y0)
            pixels.append((int(round(x)), int(y), 1.0))
    return pixels

@njit(cache=True)
def bresenham_line(x0, y0, x1, y1):
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    
    pixels = []
    while True:
        pixels.append((x0, y0, 1.0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy
    return pixels

@njit(cache=True)
def bresenham_circle(xc, yc, r):
    xc, yc, r = int(round(xc)), int(round(yc)), int(round(r))
    x = 0
    y = r
    d = 3 - 2 * r
    pixels = []
    
    def add_8_points(xc, yc, x, y, p_list):
        p_list.append((xc + x, yc + y, 1.0))
        p_list.append((xc - x, yc + y, 1.0))
        p_list.append((xc + x, yc - y, 1.0))
        p_list.append((xc - x, yc - y, 1.0))
        p_list.append((xc + y, yc + x, 1.0))
        p_list.append((xc - y, yc + x, 1.0))
        p_list.append((xc + y, yc - x, 1.0))
        p_list.append((xc - y, yc - x, 1.0))

    add_8_points(xc, yc, x, y, pixels)
    while y >= x:
        x += 1
        if d > 0:
            y -= 1
            d = d + 4 * (x - y) + 10
        else:
            d = d + 4 * x + 6
        add_8_points(xc, yc, x, y, pixels)
    return pixels

@njit(cache=True)
def wu_line(x0, y0, x1, y1):
    pixels = []
    
    def ipart(x): return int(np.floor(x))
    def round_val(x): return int(np.floor(x + 0.5))
    def fpart(x): return x - np.floor(x)
    def rfpart(x): return 1.0 - fpart(x)

    steep = abs(y1 - y0) > abs(x1 - x0)
    if steep:
        x0, y0 = y0, x0
        x1, y1 = y1, x1
    if x0 > x1:
        x0, x1 = x1, x0
        y0, y1 = y1, y0

    dx = x1 - x0
    dy = y1 - y0
    gradient = dy / dx if dx != 0 else 1.0

    # Handle first endpoint
    xend = round_val(x0)
    yend = y0 + gradient * (xend - x0)
    xgap = rfpart(x0 + 0.5)
    xpxl1 = xend
    ypxl1 = ipart(yend)
    if steep:
        pixels.append((ypxl1, xpxl1, rfpart(yend) * xgap))
        pixels.append((ypxl1 + 1, xpxl1, fpart(yend) * xgap))
    else:
        pixels.append((xpxl1, ypxl1, rfpart(yend) * xgap))
        pixels.append((xpxl1, ypxl1 + 1, fpart(yend) * xgap))
    intery = yend + gradient

    # Handle second endpoint
    xend = round_val(x1)
    yend = y1 + gradient * (xend - x1)
    xgap = fpart(x1 + 0.5)
    xpxl2 = xend
    ypxl2 = ipart(yend)
    if steep:
        pixels.append((ypxl2, xpxl2, rfpart(yend) * xgap))
        pixels.append((ypxl2 + 1, xpxl2, fpart(yend) * xgap))
    else:
        pixels.append((xpxl2, ypxl2, rfpart(yend) * xgap))
        pixels.append((xpxl2, ypxl2 + 1, fpart(yend) * xgap))

    # Main loop
    if steep:
        for x in range(xpxl1 + 1, xpxl2):
            pixels.append((ipart(intery), x, rfpart(intery)))
            pixels.append((ipart(intery) + 1, x, fpart(intery)))
            intery += gradient
    else:
        for x in range(xpxl1 + 1, xpxl2):
            pixels.append((x, ipart(intery), rfpart(intery)))
            pixels.append((x, ipart(intery) + 1, fpart(intery)))
            intery += gradient
            
    return pixels

@njit(cache=True)
def castle_pitway_step(x, y, d, a, b, c):
    # This is a simplified integer-based conic generator logic
    # For a general conic F(x,y) = ax^2 + bxy + cy^2 + dx + ey + f = 0
    # Here we just implement a basic version for demonstration if needed, 
    # but let's stick to a robust one.
    pass

@njit(cache=True)
def bresenham_ellipse(xc, yc, rx, ry):
    xc, yc, rx, ry = int(round(xc)), int(round(yc)), int(round(rx)), int(round(ry))
    pixels = []
    x = 0
    y = ry
    
    # Region 1
    d1 = (ry * ry) - (rx * rx * ry) + (0.25 * rx * rx)
    dx = 2 * ry * ry * x
    dy = 2 * rx * rx * y
    
    while dx < dy:
        pixels.append((xc + x, yc + y, 1.0))
        pixels.append((xc - x, yc + y, 1.0))
        pixels.append((xc + x, yc - y, 1.0))
        pixels.append((xc - x, yc - y, 1.0))
        if d1 < 0:
            x += 1
            dx = dx + (2 * ry * ry)
            d1 = d1 + dx + (ry * ry)
        else:
            x += 1
            y -= 1
            dx = dx + (2 * ry * ry)
            dy = dy - (2 * rx * rx)
            d1 = d1 + dx - dy + (ry * ry)
            
    # Region 2
    d2 = ((ry * ry) * ((x + 0.5) * (x + 0.5))) + ((rx * rx) * ((y - 1) * (y - 1))) - (rx * rx * ry * ry)
    while y >= 0:
        pixels.append((xc + x, yc + y, 1.0))
        pixels.append((xc - x, yc + y, 1.0))
        pixels.append((xc + x, yc - y, 1.0))
        pixels.append((xc - x, yc - y, 1.0))
        if d2 > 0:
            y -= 1
            dy = dy - (2 * rx * rx)
            d2 = d2 + (rx * rx) - dy
        else:
            y -= 1
            x += 1
            dx = dx + (2 * ry * ry)
            dy = dy - (2 * rx * rx)
            d2 = d2 + dx - dy + (rx * rx)
    return pixels
