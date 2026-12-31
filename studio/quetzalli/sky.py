"""Physical daylight sky baked to a lat-long map.

Single scattering is integrated through a spherical Rayleigh + Mie + ozone atmosphere; higher
orders use the isotropic series of Hillaire (EGSR 2020). Everything is plain vectorised numpy, so
baking 1024x512 takes a couple of seconds and happens once."""
import numpy as np

RG, RT = 6360e3, 6460e3
BR = np.array([5.802e-6, 13.558e-6, 33.1e-6])
BMS, BMA = 3.996e-6, 4.40e-6
BO = np.array([0.650e-6, 1.881e-6, 0.085e-6])
HR, HM = 8000.0, 1200.0
SUN_E = np.array([1.0, 0.949, 0.886]) * 1.6        # solar irradiance, scene units
SUN_COS = np.cos(np.radians(0.2665))


def _ext(h, turb):
    h = np.maximum(h, 0)
    r = np.exp(-h / HR)[..., None] * BR
    m = np.exp(-h / HM)[..., None] * turb
    o = np.maximum(0, 1 - np.abs(h - 25e3) / 15e3)[..., None] * BO
    return r, m * BMS, r + m * BMA + o


def _top(r, mu):
    return -r * mu + np.sqrt(np.maximum(r * r * (mu * mu - 1) + RT * RT, 0))


def _ground(r, mu):
    d = r * r * (mu * mu - 1) + RG * RG
    return np.where((mu < 0) & (d >= 0), -r * mu - np.sqrt(np.maximum(d, 0)), np.inf)


class Atmosphere:
    def __init__(s, turbidity=1.0, albedo=0.25):
        s.turb, s.alb = turbidity, albedo
        s.nh, s.nm = 64, 256
        h = (np.linspace(0, 1, s.nh) ** 2) * (RT - RG)
        mu = np.linspace(-1, 1, s.nm)
        H, M = np.meshgrid(h, mu, indexing="ij")
        r = RG + H
        L = _top(r, M)
        n = 64
        t = (np.arange(n) + .5) / n
        od = np.zeros(H.shape + (3,))
        for x in t:
            d = L * x
            hh = np.sqrt(r * r + d * d + 2 * r * M * d) - RG
            od += _ext(hh, s.turb)[2] * (L / n)[..., None]
        s.Tt = np.exp(-od) * (_ground(r, M) == np.inf)[..., None]
        s._multi()

    def T(s, h, mu):
        """Transmittance to space (0 below the horizon)."""
        y = np.sqrt(np.clip(h / (RT - RG), 0, 1)) * (s.nh - 1)
        x = (np.clip(mu, -1, 1) + 1) * .5 * (s.nm - 1)
        y0, x0 = np.minimum(y.astype(int), s.nh - 2), np.minimum(x.astype(int), s.nm - 2)
        fy, fx = (y - y0)[..., None], (x - x0)[..., None]
        T = s.Tt
        return (T[y0, x0] * (1 - fx) + T[y0, x0 + 1] * fx) * (1 - fy) + (T[y0 + 1, x0] * (1 - fx) + T[y0 + 1, x0 + 1] * fx) * fy

    def _multi(s):
        s.mh, s.mm = 24, 32
        h = np.linspace(0, 1, s.mh) * (RT - RG) * .999 + 1
        ms = np.linspace(-1, 1, s.mm)
        H, MS = np.meshgrid(h, ms, indexing="ij")
        nd = 64
        k = np.arange(nd) + .5
        cz = 1 - 2 * k / nd
        ph = np.pi * (1 + 5 ** .5) * k
        D = np.stack([np.sqrt(1 - cz * cz) * np.cos(ph), cz, np.sqrt(1 - cz * cz) * np.sin(ph)], 1)
        S = np.stack([np.sqrt(np.maximum(0, 1 - MS ** 2)), MS, 0 * MS], -1)
        L2, F = np.zeros(H.shape + (3,)), np.zeros(H.shape + (3,))
        for d in D:
            a, b = s._march(RG + H, np.full(H.shape, d[1]), S @ d, MS, d, S, 20, True)
            L2 += a / nd
            F += b / nd
        s.Ms = L2 / (1 - F)

    def M(s, h, mu):
        y = np.clip(h / (RT - RG), 0, 1) * (s.mh - 1)
        x = (np.clip(mu, -1, 1) + 1) * .5 * (s.mm - 1)
        y0, x0 = np.minimum(y.astype(int), s.mh - 2), np.minimum(x.astype(int), s.mm - 2)
        fy, fx = (y - y0)[..., None], (x - x0)[..., None]
        T = s.Ms
        return (T[y0, x0] * (1 - fx) + T[y0, x0 + 1] * fx) * (1 - fy) + (T[y0 + 1, x0] * (1 - fx) + T[y0 + 1, x0 + 1] * fx) * fy

    def _march(s, r, mu, nu, mus, d, S, n, iso):
        tg = _ground(r, mu)
        L = np.minimum(_top(r, mu), tg)
        T = np.ones(r.shape + (3,))
        out, F = np.zeros(r.shape + (3,)), np.zeros(r.shape + (3,))
        pr = 3 / (16 * np.pi) * (1 + nu * nu)
        g = .8
        pm = 3 / (8 * np.pi) * (1 - g * g) * (1 + nu * nu) / ((2 + g * g) * np.power(1 + g * g - 2 * g * nu, 1.5))
        if iso:
            pr = pm = np.full(r.shape, 1 / (4 * np.pi))
        e = np.linspace(0, 1, n + 1) ** (1.0 if iso else 2.0)
        for i in range(n):
            t, dt = L * (e[i] + e[i + 1]) * .5, L * (e[i + 1] - e[i])
            rr = np.sqrt(r * r + t * t + 2 * r * mu * t)
            h = rr - RG
            ms = (r * mus + t * nu) / rr
            sr, sm, ex = _ext(h, s.turb)
            st = np.exp(-ex * dt[..., None])
            src = s.T(h, ms) * (sr * pr[..., None] + sm * pm[..., None])
            sc = sr + sm
            if not iso:
                src = src + s.M(h, ms) * sc
            w = T * (1 - st) / np.maximum(ex, 1e-12)
            out += src * w
            F += sc * w
            T = T * st
        hit = np.isfinite(tg)
        rr = np.sqrt(r * r + L * L + 2 * r * mu * L)
        ms = (r * mus + L * nu) / rr
        out += (hit * np.maximum(ms, 0))[..., None] * T * s.T(rr - RG, ms) * s.alb / np.pi
        return out, F


def sun_dir(elevation, azimuth):
    e, a = np.radians(elevation), np.radians(azimuth)
    return np.array([np.cos(e) * np.sin(a), np.sin(e), -np.cos(e) * np.cos(a)])


def latlong_dirs(w, h):
    th = (np.arange(h) + .5) / h * np.pi
    ph = ((np.arange(w) + .5) / w - .5) * 2 * np.pi
    T, P = np.meshgrid(th, ph, indexing="ij")
    return np.stack([np.sin(T) * np.sin(P), np.cos(T), -np.sin(T) * np.cos(P)], -1)


def bake(elevation=35.0, azimuth=0.0, turbidity=1.0, ground=(0.25, 0.25, 0.25), size=(1024, 512), exposure=1.0, altitude=200.0):
    """Returns (sky radiance HxWx3, sun direction, sun disc radiance rgb)."""
    A = Atmosphere(turbidity, float(np.mean(ground)))
    w, h = size
    D = latlong_dirs(w, h)
    S = sun_dir(elevation, azimuth)
    r = np.full(D.shape[:2], RG + altitude)
    up = np.maximum(D[..., 1], -1)
    L, _ = A._march(r, up, D @ S, np.full(r.shape, S[1]), None, None, 40, False)
    L = L * SUN_E
    k = 20.0 * exposure
    # below the horizon: replace by a soft ground colour lit by the sky
    Tsun = A.T(np.array([altitude]), np.array([S[1]]))[0]
    dw = np.clip(D[..., 1], 0, 1)[..., None]
    E = (L * dw).sum((0, 1)) * (2 * np.pi / w) * (np.pi / h) if False else (L * dw * np.sqrt(1 - D[..., 1:2] ** 2)).sum((0, 1)) * (2 * np.pi / w) * (np.pi / h)
    gl = np.asarray(ground) / np.pi * (E + Tsun * SUN_E * max(S[1], 0))
    b = np.clip(-D[..., 1] / .06, 0, 1)[..., None]
    hz = L[h // 2 - 1][None]
    L = np.where(D[..., 1:2] < 0, hz * (1 - b) + gl * b, L)
    om = 2 * np.pi * (1 - SUN_COS)
    return (L * k).astype(np.float32), S, Tsun * SUN_E * k / om
