"""Helpers shared by the procedural assets."""
import numpy as np
from scipy.interpolate import CubicSpline
from quetzalli import geometry as G

norm, grid = G.normalize, G.grid_faces
vnormals = G.vertex_normals


def ss(a, b, x):
    """smoothstep"""
    t = np.clip((np.asarray(x) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def nz(p, f, seed=0):
    """Smooth noise as a sum of random plane waves."""
    r = np.random.default_rng(seed)
    o = np.zeros(len(p))
    for _ in range(6):
        d = norm(r.normal(size=3))
        o += np.sin(p @ d * f * r.uniform(.6, 1.7) + r.uniform(0, 6.28))
    return o / 6 ** .5


def rot(axis, a):
    return G.rotation(axis, np.degrees(a))


def tube(P, r, n=8, cap=True):
    V, F, _ = G.tube(P, r, n, cap)
    return V, F


def sphere(c, r, nu=24, nv=16):
    V, F, _ = G.sphere(r, c, nu, nv)
    return V, F


def join(parts):
    V, F, C, o = [], [], [], 0
    for v, f, c in parts:
        V.append(v)
        F.append(np.asarray(f) + o)
        C.append(np.broadcast_to(np.asarray(c, float), v.shape))
        o += len(v)
    return np.concatenate(V), np.concatenate(F), np.concatenate(C)


class Obj:
    """Plain mesh record: vertices, faces, per-corner uv, per-vertex colour, rest pose."""

    def __init__(s, V, F, uv=None, C=None, R=None):
        s.V, s.F = np.asarray(V, np.float32), np.asarray(F, np.int32)
        s.uv = np.zeros((len(s.F) * 3, 2), np.float32) if uv is None else np.asarray(uv, np.float32).reshape(-1, 2)
        s.C = np.ones_like(s.V) if C is None else np.asarray(C, np.float32)
        s.R = s.V if R is None else np.asarray(R, np.float32)


def _basis(t, M):
    return CubicSpline(np.linspace(0, 1, M), np.eye(M), bc_type="natural")(np.clip(t, 0, 1)).astype(np.float32)


def card_rows(U):
    """Rows per feather card in an array made by bird.blades (0 when it is not made of cards)."""
    if not np.any(U[:, 1] > 0):
        return 0
    z = np.flatnonzero(U[3:, 1] == 0)
    return (z[0] + 3 if len(z) else len(U)) // 3


def barbs(V, C, M, K, seed=0, sweep=.26, width=1.8, roll=.22, split=.8, rachis=.03):
    """Replace flat feather cards by individually modelled barbs.

    V, C: (n * M * 3, 3) card vertices (left edge, shaft, right edge for M stations).
    Every barb is a bent, tapered, slightly rolled strip living on the card surface."""
    r = np.random.default_rng(seed)
    X, Cc = np.asarray(V, np.float32).reshape(-1, M, 3, 3), np.asarray(C, np.float32).reshape(-1, M, 3, 3)
    n = len(X)
    q = np.array([0, .5, 1.], np.float32)
    t0 = (np.arange(K) + .5) / K * .985
    tt = np.clip(t0[:, None] + sweep * (q ** 1.3)[None] * np.clip(1.25 - t0, .25, 1)[:, None], 0, .998)
    B = _basis(tt.ravel(), M)
    Bd = (_basis(np.clip(tt.ravel() + .01, 0, 1), M) - _basis(np.clip(tt.ravel() - .01, 0, 1), M)) / .02
    e = lambda A, B: np.einsum("nma,tm->nta", A, B, optimize=True)
    sh, dsh = e(X[:, :, 1], B), e(X[:, :, 1], Bd)
    col = e(Cc[:, :, 1], B)
    out_v, out_c, out_u = [], [], []
    T = norm(dsh).astype(np.float32)
    LK = np.linalg.norm(dsh, axis=2, keepdims=True) / K * .5 * width
    qq = np.tile(q, K)[None, :, None]
    # vane splits: barbs beyond a random station lean a little further
    cut = r.uniform(.25, .95, (n, 1, 1))
    lean = split * .10 * r.random((n, 1, 1)) * (np.repeat(t0, 3)[None, :, None] > cut)
    for k, sg in ((0, -1), (2, 1)):
        ed = e(X[:, :, k], B) - sh
        w = np.linalg.norm(ed, axis=2, keepdims=True)
        S = ed / np.maximum(w, 1e-7)
        N = np.cross(T, S) * -sg
        j = np.repeat(r.normal(size=(n, K, 3)).astype(np.float32), 3, 1)
        P = sh + ed * qq + T * ((lean + .10 * j[..., :1] / K * 3) * w * qq ** 1.5 * 2) + N * (w * (.035 * j[..., 1:2] * qq + .05 * qq * (1 - qq)))
        a = roll * (1 + .6 * j[..., 2:3])
        d = (T * np.cos(a) + N * np.sin(a)) * LK * (1 - .72 * qq ** 2)
        out_v.append(np.stack([P - d, P + d], 2))
        g = 1 + .10 * j[..., :1]
        out_c.append(np.stack([col * g, col * g], 2))
        u = np.broadcast_to(np.stack([np.tile(q * sg, K), tt.ravel()], 1).astype(np.float32)[None, :, None], out_v[-1].shape[:3] + (2,))
        out_u.append(u)
    V2, C2, U2 = (np.concatenate(a, 1).reshape(-1, a[0].shape[-1]) for a in (out_v, out_c, out_u))
    f = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4]])
    F2 = (f[None] + (np.arange(n * K * 2) * 6)[:, None, None]).reshape(-1, 3)
    if rachis > 0:
        t = np.linspace(0, .97, 7)
        B, Bd = _basis(t, M), (_basis(np.clip(t + .01, 0, 1), M) - _basis(np.clip(t - .01, 0, 1), M))
        P, T = e(X[:, :, 1], B), norm(e(X[:, :, 1], Bd))
        S = norm(X[:, M // 2, 2] - X[:, M // 2, 0])[:, None]
        W = np.linalg.norm(X[:, M // 2, 2] - X[:, M // 2, 0], axis=1)[:, None, None] * rachis * np.linspace(1, .3, 7)[None, :, None]
        N = np.cross(S, T)
        V3 = np.stack([P - S * W, P + N * W * .8, P + S * W], 2)
        c3 = np.repeat(e(Cc[:, :, 1], B)[:, :, None] * .6 + .004, 3, 2)
        F3 = (grid(3, 7)[None] + (np.arange(n) * 21)[:, None, None]).reshape(-1, 3) + len(V2)
        V2, C2, F2 = np.concatenate([V2, V3.reshape(-1, 3)]), np.concatenate([C2, c3.reshape(-1, 3)]), np.concatenate([F2, F3])
        U2 = np.concatenate([U2, np.zeros((len(V3.reshape(-1, 3)), 2), np.float32)])
    return V2.astype(np.float32), F2, U2, C2.astype(np.float32)
