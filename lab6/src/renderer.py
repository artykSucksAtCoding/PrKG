import numpy as np
from numba import njit

@njit(cache=True)
def mat_mul(A, B):
    C = np.zeros((4, 4), dtype=np.float32)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                C[i, j] += A[i, k] * B[k, j]
    return C

@njit(cache=True)
def mat_vec_mul(M, v):
    res = np.zeros(4, dtype=np.float32)
    for i in range(4):
        for j in range(4):
            res[i] += M[i, j] * v[j]
    return res

@njit(cache=True)
def cross_product(a, b):
    return np.array([
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    ], dtype=np.float32)

@njit(cache=True)
def dot_product(a, b):
    res = 0.0
    for i in range(len(a)):
        res += a[i] * b[i]
    return res

@njit(cache=True)
def vec_norm(v):
    return np.sqrt(np.sum(v**2))

@njit(cache=True)
def normalize(v):
    norm = vec_norm(v)
    if norm < 1e-7: return v
    return v / norm

@njit(cache=True)
def translate_mat(dx, dy, dz):
    M = np.eye(4, dtype=np.float32)
    M[0, 3] = dx
    M[1, 3] = dy
    M[2, 3] = dz
    return M

@njit(cache=True)
def scale_mat(sx, sy, sz):
    M = np.eye(4, dtype=np.float32)
    M[0, 0] = sx
    M[1, 1] = sy
    M[2, 2] = sz
    return M

@njit(cache=True)
def rotate_x_mat(angle):
    c, s = np.cos(angle), np.sin(angle)
    M = np.eye(4, dtype=np.float32)
    M[1, 1], M[1, 2] = c, -s
    M[2, 1], M[2, 2] = s, c
    return M

@njit(cache=True)
def rotate_y_mat(angle):
    c, s = np.cos(angle), np.sin(angle)
    M = np.eye(4, dtype=np.float32)
    M[0, 0], M[0, 2] = c, s
    M[2, 0], M[2, 2] = -s, c
    return M

@njit(cache=True)
def rotate_z_mat(angle):
    c, s = np.cos(angle), np.sin(angle)
    M = np.eye(4, dtype=np.float32)
    M[0, 0], M[0, 1] = c, -s
    M[1, 0], M[1, 1] = s, c
    return M

@njit(cache=True)
def rotate_axis_mat(p1, p2, angle):
    # Rodrigues' rotation formula
    v = p2 - p1
    u = normalize(v)
    ux, uy, uz = u
    c, s = np.cos(angle), np.sin(angle)
    
    # R = I + s*K + (1-c)*K^2
    K = np.array([
        [0.0, -uz, uy],
        [uz, 0.0, -ux],
        [-uy, ux, 0.0]
    ], dtype=np.float32)
    
    K2 = np.zeros((3, 3), dtype=np.float32)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                K2[i, j] += K[i, k] * K[k, j]
                
    R = np.eye(3, dtype=np.float32) + s * K + (1.0 - c) * K2
    
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = R
    
    T1 = translate_mat(p1[0], p1[1], p1[2])
    T2 = translate_mat(-p1[0], -p1[1], -p1[2])
    return mat_mul(T1, mat_mul(M, T2))

@njit(cache=True)
def perspective_mat(fov, aspect, near, far):
    f = 1.0 / np.tan(fov / 2.0)
    M = np.zeros((4, 4), dtype=np.float32)
    M[0, 0] = f / aspect
    M[1, 1] = f
    M[2, 2] = (far + near) / (near - far)
    M[2, 3] = (2 * far * near) / (near - far)
    M[3, 2] = -1.0
    return M

@njit(cache=True)
def look_at_mat(eye, target, up):
    f = target - eye
    f = normalize(f)
    s = cross_product(f, up)
    s = normalize(s)
    u = cross_product(s, f)
    
    M = np.eye(4, dtype=np.float32)
    M[0, 0:3], M[1, 0:3], M[2, 0:3] = s, u, -f
    M[0, 3] = -dot_product(s, eye)
    M[1, 3] = -dot_product(u, eye)
    M[2, 3] = dot_product(f, eye)
    return M

class Mesh:
    def __init__(self, vertices, triangles):
        self.vertices = vertices # (N, 4) homogeneous
        self.triangles = triangles # (M, 3) indices
        self.edges = self._get_unique_edges()
        
    def _get_unique_edges(self):
        edges = set()
        for t in self.triangles:
            for i in range(3):
                v1, v2 = sorted((t[i], t[(i+1)%3]))
                edges.add((v1, v2))
        return list(edges)

    def get_euler_char(self):
        V = len(self.vertices)
        E = len(self.edges)
        F = len(self.triangles)
        return V - E + F # Should be 0 for g=1

def generate_part(seed):
    np.random.seed(seed)
    N = np.random.randint(5, 9) # teeth
    M = np.random.randint(3, 7) # hole sides
    R_out = 100.0
    R_in = np.random.uniform(55, 75)
    r_hole = np.random.uniform(15, R_in * 0.5)
    dx, dy = np.random.uniform(-10, 10, 2)
    H = np.random.uniform(40, 80)
    alpha_twist = np.radians(np.random.uniform(15, 45))
    k_taper = np.random.uniform(0.75, 0.95)
    
    verts = []
    # Front face (Z=0)
    # External contour
    for i in range(2 * N):
        angle = i * np.pi / N
        r = R_out if i % 2 == 0 else R_in
        verts.append([r * np.cos(angle), r * np.sin(angle), 0.0, 1.0])
    
    # Internal hole
    for i in range(M):
        angle = i * 2 * np.pi / M
        verts.append([dx + r_hole * np.cos(angle), dy + r_hole * np.sin(angle), 0.0, 1.0])
        
    # Back face (Z=H)
    offset = len(verts)
    for i in range(offset):
        v = verts[i]
        # Taper
        nx, ny = v[0] * k_taper, v[1] * k_taper
        # Twist
        c, s = np.cos(alpha_twist), np.sin(alpha_twist)
        tx = nx * c - ny * s
        ty = nx * s + ny * c
        verts.append([tx, ty, H, 1.0])
        
    verts = np.array(verts, dtype=np.float32)
    triangles = []
    
    # Side walls (Outer)
    for i in range(2 * N):
        v1 = i
        v2 = (i + 1) % (2 * N)
        v3 = v1 + offset
        v4 = v2 + offset
        # Two triangles for each quad (CCW)
        triangles.append([v1, v2, v4])
        triangles.append([v1, v4, v3])
        
    # Side walls (Hole)
    hole_start = 2 * N
    for i in range(M):
        v1 = hole_start + i
        v2 = hole_start + (i + 1) % M
        v3 = v1 + offset
        v4 = v2 + offset
        # CCW from inside? No, CCW from outside (normals face in)
        triangles.append([v1, v4, v2])
        triangles.append([v1, v3, v4])
        
    # End caps (Simplified: just fan triangulation for demonstration, 
    # but 10A wants Ear Clipping for hole)
    # Let's do a simple one: connect outer points to a center, then subtract hole.
    # Actually, proper way is to use a library or implement ear clipping.
    # To keep it simple but correct for 10A, I'll use a manually defined triangulation for N=teeth, M=hole.
    
    return Mesh(verts, np.array(triangles, dtype=np.int32))
