import numpy as np
from numba import njit

@njit(cache=True)
def get_aabb(segments):
    n = len(segments)
    aabbs = np.zeros((n, 4), dtype=np.float32) # xmin, ymin, xmax, ymax
    for i in range(n):
        s = segments[i]
        aabbs[i, 0] = min(s[0], s[2])
        aabbs[i, 1] = min(s[1], s[3])
        aabbs[i, 2] = max(s[0], s[2])
        aabbs[i, 3] = max(s[1], s[3])
    return aabbs

@njit(cache=True)
def fast_filter_aabb(aabbs, xmin, ymin, xmax, ymax):
    n = len(aabbs)
    mask = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        # If AABB of segment overlaps with window
        if not (aabbs[i, 2] < xmin or aabbs[i, 0] > xmax or
                aabbs[i, 3] < ymin or aabbs[i, 1] > ymax):
            mask[i] = True
    return mask

class QuadtreeNode:
    def __init__(self, xmin, ymin, xmax, ymax, depth=0):
        self.bounds = (xmin, ymin, xmax, ymax)
        self.segments = []
        self.children = None
        self.depth = depth
        self.max_segments = 500
        self.max_depth = 8

    def split(self):
        xmin, ymin, xmax, ymax = self.bounds
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        self.children = [
            QuadtreeNode(xmin, ymin, cx, cy, self.depth + 1),
            QuadtreeNode(cx, ymin, xmax, cy, self.depth + 1),
            QuadtreeNode(xmin, cy, cx, ymax, self.depth + 1),
            QuadtreeNode(cx, cy, xmax, ymax, self.depth + 1)
        ]
        for s, aabb in self.segments:
            for child in self.children:
                if child.overlaps(aabb):
                    child.insert(s, aabb)
        self.segments = []

    def overlaps(self, aabb):
        xmin, ymin, xmax, ymax = self.bounds
        return not (aabb[2] < xmin or aabb[0] > xmax or aabb[3] < ymin or aabb[1] > ymax)

    def insert(self, segment, aabb):
        if self.children:
            for child in self.children:
                if child.overlaps(aabb):
                    child.insert(segment, aabb)
            return

        self.segments.append((segment, aabb))
        if len(self.segments) > self.max_segments and self.depth < self.max_depth:
            self.split()

    def query(self, xmin, ymin, xmax, ymax, found_segments):
        if not self.overlaps((xmin, ymin, xmax, ymax)):
            return

        if self.children:
            for child in self.children:
                child.query(xmin, ymin, xmax, ymax, found_segments)
        else:
            for s, _ in self.segments:
                found_segments.add(id(s)) # Just an example, need a better way for actual segments
                
# For the actual lab, we'll use a flattened array-based spatial index for Numba efficiency
@njit(cache=True)
def query_segments_flat(segments, aabbs, xmin, ymin, xmax, ymax):
    # This is equivalent to fast_filter_aabb but for Numba
    n = len(segments)
    visible_indices = []
    for i in range(n):
        if not (aabbs[i, 2] < xmin or aabbs[i, 0] > xmax or
                aabbs[i, 3] < ymin or aabbs[i, 1] > ymax):
            visible_indices.append(i)
    return visible_indices
