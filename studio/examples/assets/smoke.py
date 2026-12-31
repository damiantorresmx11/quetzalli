"""Incense smoke: tracer particles advected by buoyancy plus curl noise, splatted into a density grid."""
import numpy as np
from quetzalli import geometry as G


def curl(p, t, f, seed=0, e=.04):
    """Divergence-free turbulence from three independent noise potentials."""
    q = p * f + np.array([0, -t * .55, 0])
    d = np.eye(3) * e
    n = lambda x, k: G.noise3(x + 31.7 * k, seed + k)
    dx = [[(n(q + d[a], k) - n(q - d[a], k)) / (2 * e) for a in range(3)] for k in range(3)]
    return np.stack([dx[2][1] - dx[1][2], dx[0][2] - dx[2][0], dx[1][0] - dx[0][1]], 1)


class Plume:
    def __init__(self, source=(0, 0, 0), rate=5200, rise=2.2, radius=.05, life=5., seed=0):
        self.src, self.rate, self.rise, self.rad, self.life = np.asarray(source, float), rate, rise, radius, life
        self.r = np.random.default_rng(seed)
        self.p, self.a, self.t, self.seed = np.zeros((0, 3)), np.zeros(0), 0., seed

    def step(self, dt, sub=2):
        for _ in range(sub):
            h = dt / sub
            n = int(self.rate * h)
            ang, q = self.r.uniform(0, 6.283, n), self.rad * np.sqrt(self.r.random(n))
            new = self.src + np.stack([q * np.cos(ang), self.r.random(n) * self.rise * h, q * np.sin(ang)], 1)
            self.p, self.a = np.concatenate([self.p, new]), np.concatenate([self.a, self.r.random(n) * h])
            y = np.clip((self.p[:, 1] - self.src[1]) / 6, 0, 1)[:, None]
            v = np.array([0, self.rise, 0]) * (1 - .35 * y) + curl(self.p, self.t, .32, self.seed) * (.15 + 2.4 * y ** 1.5) + curl(self.p, self.t * 1.4, 1.25, self.seed + 9) * (.55 * y ** 1.5)
            self.p = self.p + v * h
            self.a = self.a + h
            k = self.a < self.life
            self.p, self.a, self.t = self.p[k], self.a[k], self.t + h
        return self

    def grid(self, lo, hi, shape=(180, 96, 96)):
        """Trilinear splat; returns [z, y, x]-indexed density. shape is (ny, nz, nx)."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        ny, nz, nx = shape
        u = (self.p - lo) / (hi - lo) * np.array([nx, ny, nz]) - .5
        i = np.floor(u).astype(int)
        f = u - i
        w0 = (1 - self.a / self.life) ** .8 / (1 + 1.2 * self.a)
        g = np.zeros(nx * ny * nz)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    j = i + (a, b, c)
                    ok = ((j >= 0) & (j < (nx, ny, nz))).all(1)
                    w = w0 * np.abs(1 - a - f[:, 0]) * np.abs(1 - b - f[:, 1]) * np.abs(1 - c - f[:, 2])
                    g += np.bincount((j[ok, 2] * ny + j[ok, 1]) * nx + j[ok, 0], w[ok], nx * ny * nz)
        from scipy.ndimage import gaussian_filter
        g = g.reshape(nz, ny, nx)
        return (gaussian_filter(g, .8) * .6 + gaussian_filter(g, 2.2) * .4).astype(np.float32)
