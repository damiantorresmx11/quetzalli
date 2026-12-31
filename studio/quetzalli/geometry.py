"""Mesh tools: primitives, glTF import, Loop subdivision, tubes, terrain and scattering."""
import json
import struct
import numpy as np


def normalize(a, axis=-1):
    a = np.asarray(a, float)
    return a / np.maximum(np.linalg.norm(a, axis=axis, keepdims=True), 1e-20)


# ---- transforms ------------------------------------------------------------------------------
def rotation(axis, degrees):
    a, k = np.radians(float(degrees)), normalize(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def transform(t=(0, 0, 0), R=None, scale=1.):
    M = np.eye(4)
    M[:3, :3] = (np.eye(3) if R is None else np.asarray(R)) * np.broadcast_to(np.asarray(scale, float), 3)[None]
    M[:3, 3] = t
    return M


def frames(p, up, yaw, scale):
    """N instance matrices from positions, up vectors, yaw (radians) and scale."""
    p, up = np.asarray(p, float), normalize(up)
    n = len(p)
    yaw, scale = np.broadcast_to(yaw, n), np.asarray(scale, float)
    scale = np.broadcast_to(scale[:, None] if scale.ndim == 1 else scale, (n, 3))
    ref = np.stack([np.cos(yaw), np.zeros(n), np.sin(yaw)], 1)
    z = normalize(np.cross(ref, up))
    x = np.cross(up, z)
    M = np.tile(np.eye(4), (n, 1, 1))
    M[:, :3, 0], M[:, :3, 1], M[:, :3, 2], M[:, :3, 3] = x * scale[:, :1], up * scale[:, 1:2], z * scale[:, 2:], p
    return M


# ---- primitives: every function returns (V, F, uv) with uv per face corner ----------------------
def plane(size=(1, 1), segments=(1, 1), center=(0, 0, 0)):
    nx, nz = segments[0] + 1, segments[1] + 1
    u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, nz))
    V = np.stack([(u - .5) * size[0], 0 * u, (v - .5) * size[1]], -1).reshape(-1, 3) + center
    F = grid_faces(nx, nz)[:, ::-1]
    return V, F, np.stack([u, v], -1).reshape(-1, 2)[F].reshape(-1, 2)


def quad(a, b, c, d):
    return np.array([a, b, c, d], float), np.array([[0, 1, 2], [0, 2, 3]]), np.array([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1.]])


def box(size=(1, 1, 1), center=(0, 0, 0), bevel=0., segments=3):
    s = np.broadcast_to(np.asarray(size, float), 3) / 2
    if bevel <= 0:
        P, F, U = [], [], []
        for ax in range(3):
            for sg in (-1, 1):
                a, b = (ax + 1) % 3, (ax + 2) % 3
                q = np.zeros((4, 3))
                q[:, ax] = sg
                q[:, a], q[:, b] = np.array([-1, 1, 1, -1]) * sg, [-1, -1, 1, 1]
                k = len(P) * 4
                P.append(q)
                F += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
                U += [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]
        return np.concatenate(P) * s + center, np.array(F), np.array(U, float)
    # rounded box: subdivided cube pushed onto the offset surface
    n = 2 * segments + 2
    V, F, U = [], [], []
    o = 0
    for ax in range(3):
        for sg in (-1, 1):
            a, b = (ax + 1) % 3, (ax + 2) % 3
            th = np.linspace(-np.pi / 4, 0, segments + 1)
            def coord(h):
                k = np.tan(th) * bevel
                return np.concatenate([-h + bevel + k, h - bevel - k[::-1]])
            ca, cb = coord(s[a]), coord(s[b])
            A, B = np.meshgrid(ca, cb)
            q = np.zeros(A.shape + (3,))
            q[..., ax], q[..., a], q[..., b] = sg * s[ax], A, B
            c = np.clip(q, -(s - bevel), s - bevel)
            V.append((c + normalize(q - c) * bevel).reshape(-1, 3))
            f = grid_faces(n, n)
            f = f if sg > 0 else f[:, ::-1]
            F.append(f + o)
            U.append(np.stack([(A / s[a] + 1) / 2, (B / s[b] + 1) / 2], -1).reshape(-1, 2)[f].reshape(-1, 2))
            o += n * n
    V, F, U = np.concatenate(V), np.concatenate(F), np.concatenate(U)
    ix, F2, ok = weld(V, F, 1e-6 * max(s))
    return V[ix] + center, F2, U.reshape(-1, 3, 2)[ok].reshape(-1, 2)


def sphere(radius=1., center=(0, 0, 0), segments=96, rings=48):
    u, v = np.meshgrid(np.linspace(0, 1, segments + 1), np.linspace(0, 1, rings + 1))
    a, b = u * 2 * np.pi, v * np.pi
    V = np.stack([np.sin(b) * np.cos(a), np.cos(b), -np.sin(b) * np.sin(a)], -1).reshape(-1, 3)
    F = grid_faces(segments + 1, rings + 1)[:, ::-1]
    UV = np.stack([u, v], -1).reshape(-1, 2)[F]
    ix, F2, ok = weld(V, F, 1e-7)
    return V[ix] * radius + center, F2, UV[ok].reshape(-1, 2)


def icosphere(radius=1., level=3, center=(0, 0, 0)):
    g = (1 + 5 ** .5) / 2
    V = normalize([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]])
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(level):
        V, F = midpoint(V, F)
        V = normalize(V)
    return V * radius + center, F, np.zeros((len(F) * 3, 2))


def torus(R=1., r=.3, center=(0, 0, 0), segments=128, rings=48):
    a, b = np.meshgrid(np.arange(segments) / segments * 2 * np.pi, np.arange(rings) / rings * 2 * np.pi)
    V = np.stack([(R + r * np.cos(b)) * np.cos(a), r * np.sin(b), -(R + r * np.cos(b)) * np.sin(a)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(segments), np.arange(rings))
    A, B = (j * segments + i).ravel(), (j * segments + (i + 1) % segments).ravel()
    C, D = (((j + 1) % rings) * segments + (i + 1) % segments).ravel(), (((j + 1) % rings) * segments + i).ravel()
    F = np.concatenate([np.stack([A, B, C], 1), np.stack([A, C, D], 1)])
    return V + center, F, np.zeros((len(F) * 3, 2))


def lathe(profile, segments=128, center=(0, 0, 0)):
    """Revolve an (r, y) polyline around the Y axis, bottom to top for outward normals."""
    p = np.asarray(profile, float)
    m = len(p)
    a = np.linspace(0, 1, segments + 1)
    U, K = np.meshgrid(a, np.arange(m))
    V = np.stack([p[K.ravel(), 0] * np.cos(U.ravel() * 2 * np.pi), p[K.ravel(), 1], -p[K.ravel(), 0] * np.sin(U.ravel() * 2 * np.pi)], 1)
    F = grid_faces(segments + 1, m)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    UV = np.stack([U.ravel(), (s / s[-1])[K.ravel()]], 1)[F]
    ix, F2, ok = weld(V, F, 1e-6 * np.abs(p).max())
    return V[ix] + center, F2, UV[ok].reshape(-1, 2)


def tube(P, r, sides=12, cap=True):
    """Sweep a circle along a polyline using parallel transport. r may vary along the path."""
    P = np.asarray(P, float)
    m = len(P)
    r = np.broadcast_to(r, m)
    T = normalize(np.gradient(P, axis=0))
    u = normalize(np.cross(T[0], [0, 1, 0] if abs(T[0][1]) < .9 else [1, 0, 0]))
    a = np.arange(sides + 1) / sides * 2 * np.pi
    V = np.zeros((m, sides + 1, 3))
    for i in range(m):
        u = normalize(u - T[i] * (u @ T[i]))
        w = np.cross(T[i], u)
        V[i] = P[i] + r[i] * (np.outer(np.cos(a), u) + np.outer(np.sin(a), w))
    F = grid_faces(sides + 1, m)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    UV = np.stack(np.meshgrid(a / (2 * np.pi), s), -1).reshape(-1, 2)[F].reshape(-1, 2)
    V = V.reshape(-1, 3)
    if cap:
        n = len(V)
        V = np.concatenate([V, P[:1], P[-1:]])
        k = np.arange(sides)
        e = (m - 1) * (sides + 1)
        C = np.concatenate([np.stack([np.full(sides, n), k + 1, k], 1), np.stack([np.full(sides, n + 1), e + k, e + k + 1], 1)])
        F = np.concatenate([F, C])
        UV = np.concatenate([UV, np.zeros((len(C) * 3, 2))])
    return V, F, UV


def grid_faces(nx, ny):
    i, k = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    a = (i * nx + k).ravel()
    return np.concatenate([np.stack([a, a + 1, a + nx], 1), np.stack([a + 1, a + nx + 1, a + nx], 1)])


def join(parts):
    """Merge a list of (V, F, uv[, colors]) into one mesh."""
    V, F, U, C, o = [], [], [], [], 0
    for p in parts:
        V.append(np.asarray(p[0]))
        F.append(np.asarray(p[1]) + o)
        U.append(np.zeros((len(p[1]) * 3, 2)) if len(p) < 3 or p[2] is None else np.asarray(p[2]).reshape(-1, 2))
        if len(p) > 3:
            C.append(np.broadcast_to(np.asarray(p[3]), V[-1].shape))
        o += len(p[0])
    r = (np.concatenate(V), np.concatenate(F), np.concatenate(U))
    return r + (np.concatenate(C),) if C else r


def bake(part, M, tint=None):
    """Turn N instances of (V, F, uv, colors) into one mesh.

    A single BVH over heavily overlapping instances (foliage, moss) traces several times faster than a
    two-level one, at the price of memory."""
    V, F, uv = np.asarray(part[0], np.float32), np.asarray(part[1], np.int32), np.asarray(part[2], np.float32)
    M = np.asarray(M, np.float32)
    n, nv = len(M), len(V)
    P = np.einsum("nij,vj->nvi", M[:, :3, :3], V, optimize=True) + M[:, None, :3, 3]
    G = (F[None] + (np.arange(n, dtype=np.int32) * nv)[:, None, None]).reshape(-1, 3)
    C = np.asarray(part[3] if len(part) > 3 else np.ones((1, 3)), np.float32)
    C = np.broadcast_to(C, (nv, 3))[None] * (np.ones((n, 1, 3), np.float32) if tint is None else np.broadcast_to(np.asarray(tint, np.float32), (n, 3))[:, None])
    return P.reshape(-1, 3), G, np.tile(uv, (n, 1)), C.reshape(-1, 3)


# ---- topology ----------------------------------------------------------------------------------
def weld(V, F, tol=1e-5):
    """Merge vertices closer than tol. Returns (vertex index, faces, face mask)."""
    q = np.round(np.asarray(V) / tol).astype(np.int64)
    _, ix, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    F2 = inv.reshape(-1)[F]
    ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    return ix, F2[ok], ok


def _edges(F, nV):
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    key, inv, cnt = np.unique(E[:, 0].astype(np.int64) * nV + E[:, 1], return_inverse=True, return_counts=True)
    return np.stack([key // nV, key % nV], 1), inv.reshape(-1), cnt


def _split(F, inv, nV):
    n = len(F)
    a, b, c = nV + inv[:n], nV + inv[n:2 * n], nV + inv[2 * n:]
    return np.concatenate([np.stack([F[:, 0], a, c], 1), np.stack([a, F[:, 1], b], 1), np.stack([c, b, F[:, 2]], 1), np.stack([a, b, c], 1)])


def midpoint(V, F):
    U, inv, _ = _edges(F, len(V))
    return np.concatenate([V, .5 * (V[U[:, 0]] + V[U[:, 1]])]), _split(F, inv, len(V))


def subdivide(V, F, levels=1, attributes=(), uv=None):
    """Loop subdivision with boundary rules. Extra per-vertex attributes are interpolated linearly."""
    V, F, A = np.asarray(V, float), np.asarray(F), [np.asarray(a, float) for a in attributes]
    for _ in range(levels):
        nV, nF = len(V), len(F)
        U, inv, cnt = _edges(F, nV)
        opp = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
        so = np.stack([np.bincount(inv, V[opp, k], len(U)) for k in range(3)], 1)
        bd = cnt != 2
        Ev = .375 * (V[U[:, 0]] + V[U[:, 1]]) + .125 * so
        Ev[bd] = .5 * (V[U[bd, 0]] + V[U[bd, 1]])
        n = np.bincount(U.ravel(), minlength=nV)
        nb = lambda S: np.stack([np.bincount(S[:, 0], V[S[:, 1], k], nV) + np.bincount(S[:, 1], V[S[:, 0], k], nV) for k in range(3)], 1)
        be = (5 / 8 - (3 / 8 + np.cos(2 * np.pi / np.maximum(n, 3)) / 4) ** 2) / np.maximum(n, 1)
        V2 = V * (1 - n * be)[:, None] + nb(U) * be[:, None]
        B = U[bd]
        c = np.bincount(B.ravel(), minlength=nV)
        V2[c > 0] = V[c > 0]
        o = c == 2
        if o.any():
            V2[o] = .75 * V[o] + .125 * nb(B)[o]
        A = [np.concatenate([a, .5 * (a[U[:, 0]] + a[U[:, 1]])]) for a in A]
        if uv is not None:
            t = np.asarray(uv).reshape(nF, 3, 2)
            ab, bc, ca = .5 * (t[:, 0] + t[:, 1]), .5 * (t[:, 1] + t[:, 2]), .5 * (t[:, 2] + t[:, 0])
            uv = np.concatenate([np.stack([t[:, 0], ab, ca], 1), np.stack([ab, t[:, 1], bc], 1), np.stack([ca, bc, t[:, 2]], 1), np.stack([ab, bc, ca], 1)]).reshape(-1, 2)
        F = _split(F, inv, nV)
        V = np.concatenate([V2, Ev])
    r = [V, F]
    if len(A):
        r.append(A)
    if uv is not None:
        r.append(uv)
    return tuple(r)


def vertex_normals(V, F):
    V = np.asarray(V, float)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return normalize(np.stack([sum(np.bincount(F[:, i], n[:, k], len(V)) for i in range(3)) for k in range(3)], 1))


# ---- noise and scattering ------------------------------------------------------------------------
def _hash2(i, j, seed):
    h = (i.astype(np.int64) * 374761393 + j.astype(np.int64) * 668265263 + seed * 1274126177) & 0xffffffff
    h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
    return ((h ^ (h >> 16)) & 0xffffff) / 0xffffff


def noise2(x, y, seed=0):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    f, g = x - i, y - j
    f, g = f * f * f * (f * (f * 6 - 15) + 10), g * g * g * (g * (g * 6 - 15) + 10)
    h = lambda a, b: _hash2(i + a, j + b, seed)
    return (h(0, 0) * (1 - f) + h(1, 0) * f) * (1 - g) + (h(0, 1) * (1 - f) + h(1, 1) * f) * g


def fbm2(x, y, octaves=5, seed=0, gain=.5):
    s, a, t = 0, 1, 0
    for k in range(octaves):
        s = s + a * noise2(np.asarray(x) * 2 ** k + 17.3 * k, np.asarray(y) * 2 ** k - 9.1 * k, seed + k)
        t += a
        a *= gain
    return s / t


def noise3(p, seed=0):
    """Gradient-free value noise at (N, 3) points, in 0..1."""
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * f * (f * (f * 6 - 15) + 10)
    o = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = np.abs(1 - a - f[:, 0]) * np.abs(1 - b - f[:, 1]) * np.abs(1 - c - f[:, 2])
                o = o + w * _hash2(i[:, 0] + a + (i[:, 2] + c) * 57, i[:, 1] + b + (i[:, 2] + c) * 131, seed)
    return o


def fbm3(p, octaves=5, seed=0, gain=.5):
    s, a, t = 0, 1, 0
    p = np.asarray(p, float)
    for k in range(octaves):
        s = s + a * noise3(p * 2 ** k + 11.7 * k, seed + k)
        t += a
        a *= gain
    return s / t


def poisson_disk(radius, lo, hi, seed=0, k=20):
    """Dart throwing on a grid; returns (N, 2) points."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = int(np.prod(hi - lo) / (radius * radius) * 6)
    p = rng.random((n, 2)) * (hi - lo) + lo
    c = radius / 2 ** .5
    g = {}
    out = []
    ij = np.floor((p - lo) / c).astype(int)
    r2 = radius * radius
    for q, (i, j) in zip(p, ij):
        ok = True
        for a in range(i - 2, i + 3):
            for b in range(j - 2, j + 3):
                o = g.get((a, b))
                if o is not None and (o[0] - q[0]) ** 2 + (o[1] - q[1]) ** 2 < r2:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            g[(i, j)] = q
            out.append(q)
    return np.array(out)


def scatter_on(V, F, n, seed=0, weight=None):
    """Area-uniform random points on a mesh: (points, normals, face index, barycentrics)."""
    rng = np.random.default_rng(seed)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    N = np.cross(b - a, c - a)
    A = np.linalg.norm(N, axis=1) * (1 if weight is None else weight)
    k = np.searchsorted(np.cumsum(A), rng.random(n) * A.sum())
    k = np.minimum(k, len(F) - 1)
    u, v = rng.random(n) ** .5, rng.random(n)
    B = np.stack([1 - u, u * (1 - v), u * v], 1)
    return (B[:, :1] * a[k] + B[:, 1:2] * b[k] + B[:, 2:] * c[k]), normalize(N[k]), k, B


# ---- import ----------------------------------------------------------------------------------------
class GLTF:
    """Reader for binary glTF (.glb): geometry, node transforms, PBR materials and skins."""
    CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def __init__(self, path):
        with open(path, "rb") as f:
            b = f.read()
        if b[:4] != b"glTF":
            raise ValueError("only binary glTF (.glb) is supported")
        n = struct.unpack("<I", b[12:16])[0]
        self.json = json.loads(b[20:20 + n])
        self.bin = b[20 + n + 8:]

    def accessor(self, i):
        a = self.json["accessors"][i]
        v = self.json["bufferViews"][a["bufferView"]]
        t, c = np.dtype(self.CT[a["componentType"]]), self.NC[a["type"]]
        off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        st = v.get("byteStride", 0) or t.itemsize * c
        raw = np.frombuffer(self.bin, np.uint8, st * (a["count"] - 1) + t.itemsize * c, off)
        ix = np.arange(a["count"])[:, None] * st + np.arange(t.itemsize * c)[None]
        r = raw[ix].copy().view(t).reshape(-1, c)
        if a.get("normalized"):
            r = np.maximum(r.astype(np.float32) / np.iinfo(t).max, -1)
        return r

    def image(self, i):
        import io
        from PIL import Image
        v = self.json["bufferViews"][self.json["images"][i]["bufferView"]]
        o = v.get("byteOffset", 0)
        return np.asarray(Image.open(io.BytesIO(self.bin[o:o + v["byteLength"]])).convert("RGB"))

    @staticmethod
    def local(n):
        if "matrix" in n:
            return np.array(n["matrix"], float).reshape(4, 4).T
        x, y, z, w = n.get("rotation", (0, 0, 0, 1))
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return transform(n.get("translation", (0, 0, 0)), R, n.get("scale", 1.))

    def primitives(self):
        """Yields (world matrix, V, F, uv, normals, material index)."""
        nodes = self.json.get("nodes", [])
        roots = self.json["scenes"][self.json.get("scene", 0)]["nodes"]
        st = [(r, np.eye(4)) for r in roots]
        while st:
            i, P = st.pop()
            n = nodes[i]
            M = P @ self.local(n)
            st += [(c, M) for c in n.get("children", [])]
            if "mesh" not in n:
                continue
            for p in self.json["meshes"][n["mesh"]]["primitives"]:
                a = p["attributes"]
                V = self.accessor(a["POSITION"]).astype(float)
                F = self.accessor(p["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in p else np.arange(len(V)).reshape(-1, 3)
                uv = self.accessor(a["TEXCOORD_0"])[F.ravel()] if "TEXCOORD_0" in a else None
                N = self.accessor(a["NORMAL"]) if "NORMAL" in a else None
                yield M, V, F, uv, N, p.get("material")

    def add_to(self, scene, transform=None):
        """Instantiate the default scene with its PBR materials."""
        T, tex, mats = np.eye(4) if transform is None else np.asarray(transform, float), {}, {}

        def texture(info, linear):
            if info is None:
                return None
            k = (self.json["textures"][info["index"]]["source"], linear)
            if k not in tex:
                tex[k] = scene.texture(self.image(k[0]), linear)
            return tex[k]

        def material(i):
            if i not in mats:
                m = {} if i is None else self.json["materials"][i]
                p = m.get("pbrMetallicRoughness", {})
                e = m.get("extensions", {})
                mats[i] = scene.material(
                    base=p.get("baseColorFactor", [1, 1, 1, 1])[:3], metallic=p.get("metallicFactor", 1.) if p else 0., rough=p.get("roughnessFactor", 1.),
                    tex=texture(p.get("baseColorTexture"), False), tex_rough=texture(p.get("metallicRoughnessTexture"), True), tex_normal=texture(m.get("normalTexture"), True),
                    normal_scale=m.get("normalTexture", {}).get("scale", 1.), emit=m.get("emissiveFactor", [0, 0, 0]), tex_emit=texture(m.get("emissiveTexture"), False),
                    trans=e.get("KHR_materials_transmission", {}).get("transmissionFactor", 0.), ior=e.get("KHR_materials_ior", {}).get("ior", 1.5),
                    coat=e.get("KHR_materials_clearcoat", {}).get("clearcoatFactor", 0.), coat_rough=e.get("KHR_materials_clearcoat", {}).get("clearcoatRoughnessFactor", 0.))
            return mats[i]
        return [scene.add(scene.mesh(V, F, uv=uv, normals=N), material(k), T @ M) for M, V, F, uv, N, k in self.primitives()]


def load_obj(path):
    """Positions and texture coordinates of a Wavefront OBJ (polygons are fanned)."""
    V, T, F, U = [], [], [], []
    with open(path) as f:
        for ln in f:
            w = ln.split()
            if not w:
                continue
            if w[0] == "v":
                V.append([float(x) for x in w[1:4]])
            elif w[0] == "vt":
                T.append([float(x) for x in w[1:3]])
            elif w[0] == "f":
                q = [x.split("/") for x in w[1:]]
                g = [(int(x[0]) - 1 if int(x[0]) > 0 else len(V) + int(x[0]), (int(x[1]) - 1 if int(x[1]) > 0 else len(T) + int(x[1])) if len(x) > 1 and x[1] else -1) for x in q]
                for k in range(1, len(g) - 1):
                    t = (g[0], g[k], g[k + 1])
                    F.append([a[0] for a in t])
                    U += [T[a[1]] if a[1] >= 0 else [0, 0] for a in t]
    return np.array(V), np.array(F), np.array(U, float)
