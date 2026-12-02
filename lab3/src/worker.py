import numpy as np
from numba import njit, prange

@njit(cache=True)
def get_pixel_clamp_2d(img, x, y):
    h = img.shape[0]
    w = img.shape[1]
    nx = int(max(0, min(x, w - 1)))
    ny = int(max(0, min(y, h - 1)))
    return img[ny, nx]

@njit(cache=True)
def get_pixel_clamp_3d(img, x, y):
    h = img.shape[0]
    w = img.shape[1]
    nx = int(max(0, min(x, w - 1)))
    ny = int(max(0, min(y, h - 1)))
    return img[ny, nx]

@njit(cache=True)
def get_pixel_reflect_2d(img, x, y):
    h = img.shape[0]
    w = img.shape[1]
    nx, ny = x, y
    if nx < 0: nx = -nx - 1
    elif nx >= w: nx = 2 * w - nx - 1
    if ny < 0: ny = -ny - 1
    elif ny >= h: ny = 2 * h - ny - 1
    if nx < 0 or nx >= w: nx = max(0, min(nx, w - 1))
    if ny < 0 or ny >= h: ny = max(0, min(ny, h - 1))
    return img[int(ny), int(nx)]

@njit(cache=True)
def get_pixel_reflect_3d(img, x, y):
    h = img.shape[0]
    w = img.shape[1]
    nx, ny = x, y
    if nx < 0: nx = -nx - 1
    elif nx >= w: nx = 2 * w - nx - 1
    if ny < 0: ny = -ny - 1
    elif ny >= h: ny = 2 * h - ny - 1
    if nx < 0 or nx >= w: nx = max(0, min(nx, w - 1))
    if ny < 0 or ny >= h: ny = max(0, min(ny, h - 1))
    return img[int(ny), int(nx)]

@njit(parallel=True, cache=True)
def apply_separable_filter_rgb(img_f, kernel_x, kernel_y, padding_mode):
    h, w = img_f.shape[:2]
    kx_len = len(kernel_x)
    ky_len = len(kernel_y)
    ox, oy = kx_len // 2, ky_len // 2
    temp = np.zeros_like(img_f)
    output = np.zeros_like(img_f)
    for y in prange(h):
        for x in range(w):
            vr = vg = vb = np.float32(0.0)
            for k in range(kx_len):
                px = x + k - ox
                p = get_pixel_reflect_3d(img_f, px, y) if padding_mode == 'reflect' else get_pixel_clamp_3d(img_f, px, y)
                vr += p[0] * kernel_x[k]
                vg += p[1] * kernel_x[k]
                vb += p[2] * kernel_x[k]
            temp[y, x, 0], temp[y, x, 1], temp[y, x, 2] = vr, vg, vb
    for y in prange(h):
        for x in range(w):
            vr = vg = vb = np.float32(0.0)
            for k in range(ky_len):
                py = y + k - oy
                p = get_pixel_reflect_3d(temp, x, py) if padding_mode == 'reflect' else get_pixel_clamp_3d(temp, x, py)
                vr += p[0] * kernel_y[k]
                vg += p[1] * kernel_y[k]
                vb += p[2] * kernel_y[k]
            output[y, x, 0], output[y, x, 1], output[y, x, 2] = vr, vg, vb
    return output

@njit(parallel=True, cache=True)
def apply_separable_filter_gray2d(img_f, kernel_x, kernel_y, padding_mode):
    h, w = img_f.shape
    kx_len = len(kernel_x)
    ky_len = len(kernel_y)
    ox, oy = kx_len // 2, ky_len // 2
    temp = np.zeros_like(img_f)
    output = np.zeros_like(img_f)
    for y in prange(h):
        for x in range(w):
            v = np.float32(0.0)
            for k in range(kx_len):
                px = x + k - ox
                p = get_pixel_reflect_2d(img_f, px, y) if padding_mode == 'reflect' else get_pixel_clamp_2d(img_f, px, y)
                v += p * kernel_x[k]
            temp[y, x] = v
    for y in prange(h):
        for x in range(w):
            v = np.float32(0.0)
            for k in range(ky_len):
                py = y + k - oy
                p = get_pixel_reflect_2d(temp, x, py) if padding_mode == 'reflect' else get_pixel_clamp_2d(temp, x, py)
                v += p * kernel_y[k]
            output[y, x] = v
    return output

def apply_separable_filter(img, kernel_x, kernel_y, padding_mode='clamp'):
    img_f = img.astype(np.float32)
    if img_f.ndim == 3 and img_f.shape[2] == 3:
        output = apply_separable_filter_rgb(img_f, kernel_x, kernel_y, padding_mode)
    elif img_f.ndim == 2:
        output = apply_separable_filter_gray2d(img_f, kernel_x, kernel_y, padding_mode)
    else: # 3D single channel
        output = apply_separable_filter_gray2d(img_f[:,:,0], kernel_x, kernel_y, padding_mode)
        output = np.expand_dims(output, axis=2)
    return np.clip(output, 0, 255).astype(np.uint8)

@njit(cache=True)
def get_box_kernel(size):
    return np.ones(size, dtype=np.float32) / size

@njit(cache=True)
def get_gaussian_kernel(size, sigma):
    kernel = np.zeros(size, dtype=np.float32)
    center = size // 2
    s2 = 2.0 * sigma * sigma
    sum_val = 0.0
    for i in range(size):
        dist = i - center
        kernel[i] = np.exp(-(dist * dist) / s2)
        sum_val += kernel[i]
    return kernel / sum_val

@njit(cache=True)
def compute_integral_image(img):
    h, w = img.shape
    sat = np.zeros((h + 1, w + 1), dtype=np.float64)
    for y in range(h):
        row_sum = 0.0
        for x in range(w):
            row_sum += img[y, x]
            sat[y + 1, x + 1] = sat[y, x + 1] + row_sum
    return sat

@njit(cache=True)
def get_area_sum(sat, x1, y1, x2, y2):
    return sat[y2+1, x2+1] - sat[y1, x2+1] - sat[y2+1, x1] + sat[y1, x1]

@njit(parallel=True, cache=True)
def adaptive_threshold_sauvola_core(img_2d, window_size, k, r):
    h, w = img_2d.shape
    sat = compute_integral_image(img_2d)
    img_sq = img_2d.astype(np.float64)**2
    sat_sq = compute_integral_image(img_sq)
    output = np.zeros_like(img_2d)
    wh = window_size // 2
    for y in prange(h):
        for x in range(w):
            x1, y1 = max(0, x - wh), max(0, y - wh)
            x2, y2 = min(w - 1, x + wh), min(h - 1, y + wh)
            count = (x2 - x1 + 1) * (y2 - y1 + 1)
            m = get_area_sum(sat, x1, y1, x2, y2) / count
            s = np.sqrt(max(0.0, get_area_sum(sat_sq, x1, y1, x2, y2) / count - m*m))
            threshold = m * (1.0 + k * (s / r - 1.0))
            output[y, x] = 255 if img_2d[y, x] > threshold else 0
    return output

def adaptive_threshold_sauvola(img, window_size=15, k=0.2, r=128):
    img_2d = img[:, :, 0] if img.ndim == 3 else img
    return adaptive_threshold_sauvola_core(img_2d, window_size, k, r)

@njit(cache=True)
def compute_otsu_threshold_core(img_2d):
    hist = np.zeros(256, dtype=np.int64)
    for val in img_2d.ravel():
        hist[val] += 1
    total = img_2d.size
    current_max = 0.0
    threshold = 0
    sum_total = 0.0
    for i in range(256):
        sum_total += i * hist[i]
    sum_b = 0.0
    w_b = 0
    for i in range(256):
        w_b += hist[i]
        if w_b == 0: continue
        w_f = total - w_b
        if w_f == 0: break
        sum_b += i * hist[i]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var_between = float(w_b) * float(w_f) * (m_b - m_f)**2
        if var_between > current_max:
            current_max = var_between
            threshold = i
    return threshold

def compute_otsu_threshold(img):
    img_2d = img[:, :, 0] if img.ndim == 3 else img
    return compute_otsu_threshold_core(img_2d)

@njit(cache=True)
def global_threshold_core(img_2d, threshold):
    output = np.zeros_like(img_2d)
    for i in range(img_2d.size):
        output.ravel()[i] = 255 if img_2d.ravel()[i] > threshold else 0
    return output

def global_threshold(img, threshold):
    img_2d = img[:, :, 0] if img.ndim == 3 else img
    return global_threshold_core(img_2d, threshold)

@njit(cache=True)
def compute_histogram_rgb(img):
    hist = np.zeros((3, 256), dtype=np.int64)
    for c in range(3):
        for y in range(img.shape[0]):
            for x in range(img.shape[1]):
                val = img[y, x, c]
                hist[c, val] += 1
    return hist

@njit(cache=True)
def compute_histogram_gray(img_2d):
    hist = np.zeros(256, dtype=np.int64)
    for y in range(img_2d.shape[0]):
        for x in range(img_2d.shape[1]):
            val = img_2d[y, x]
            hist[val] += 1
    return hist

def compute_histogram(img):
    if img.ndim == 3 and img.shape[2] == 3:
        return compute_histogram_rgb(img)
    else:
        img_2d = img[:, :, 0] if img.ndim == 3 else img
        return compute_histogram_gray(img_2d)
