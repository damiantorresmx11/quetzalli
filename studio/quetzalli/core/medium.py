"""Participating media: exponential height fog with procedural noise plus one dense density grid.

The two components are tracked independently (the minimum of two free flights is a free flight of
the sum), each with its own majorant, so a thin haze never pays for a dense plume."""
import warp as wp
from .maths import *
from .types import *


@wp.func
def fog_density(M: Medium, p: wp.vec3):
    s = M.sigma * wp.exp(-M.falloff * wp.max(p[1] - M.y0, 0.0))
    if M.noise > 0.0:
        n = fbm(p * M.nfreq + M.drift) * 1.07
        s = s * (1.0 - M.noise + M.noise * sstep(0.28, 0.72, n) * 1.0)
    return s


@wp.func
def grid_density(S: SceneData, p: wp.vec3):
    M = S.med
    e = M.ghi - M.glo
    x = (p[0] - M.glo[0]) / e[0] * float(M.gn[0]) - 0.5
    y = (p[1] - M.glo[1]) / e[1] * float(M.gn[1]) - 0.5
    z = (p[2] - M.glo[2]) / e[2] * float(M.gn[2]) - 0.5
    ix = int(wp.floor(x))
    iy = int(wp.floor(y))
    iz = int(wp.floor(z))
    fx = x - float(ix)
    fy = y - float(iy)
    fz = z - float(iz)
    s = float(0.0)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                i = ix + a
                j = iy + b
                k = iz + c
                if i >= 0 and j >= 0 and k >= 0 and i < M.gn[0] and j < M.gn[1] and k < M.gn[2]:
                    w = wp.abs(1.0 - float(a) - fx) * wp.abs(1.0 - float(b) - fy) * wp.abs(1.0 - float(c) - fz)
                    s = s + w * S.grid[(k * M.gn[1] + j) * M.gn[0] + i]
    return s * M.gsigma


@wp.func
def box_span(lo: wp.vec3, hi: wp.vec3, o: wp.vec3, d: wp.vec3, tmax: float):
    a = float(0.0)
    b = float(tmax)
    for k in range(3):
        inv = 1.0 / wp.where(wp.abs(d[k]) < 1.0e-9, 1.0e-9, d[k])
        t0 = (lo[k] - o[k]) * inv
        t1 = (hi[k] - o[k]) * inv
        a = wp.max(a, wp.min(t0, t1))
        b = wp.min(b, wp.max(t0, t1))
    return a, b


@wp.func
def fog_majorant(M: Medium, o: wp.vec3, d: wp.vec3, t: float):
    y = wp.min(o[1], o[1] + d[1] * t)
    return M.sigma * wp.exp(-M.falloff * wp.max(y - M.y0, 0.0))


@wp.func
def medium_sample(S: SceneData, o: wp.vec3, d: wp.vec3, tmax: float, rng: wp.uint32):
    """Delta tracking. Returns (kind, t, rng): 0 no event, 1 fog, 2 grid."""
    M = S.med
    st = rng
    kind = int(0)
    best = float(wp.min(tmax, M.tmax))
    x = float(0.0)
    if M.on == 1 and M.sigma > 0.0:
        # piecewise majorants keep tracking cheap inside height fog
        a = float(0.0)
        seg = float(4.0 / wp.max(M.falloff, 0.02))
        k = int(0)
        while a < best and kind == 0 and k < 512:
            b = wp.min(a + seg, best)
            sm = wp.max(M.sigma * wp.exp(-M.falloff * wp.max(o[1] + d[1] * a - M.y0, 0.0)), M.sigma * wp.exp(-M.falloff * wp.max(o[1] + d[1] * b - M.y0, 0.0)))
            t = float(a)
            while sm > 1.0e-9:
                x, st = rand(st)
                t = t - wp.log(1.0 - x) / sm
                k = k + 1
                if t >= b or k > 512:
                    break
                x, st = rand(st)
                if x * sm < fog_density(M, o + d * t):
                    kind = 1
                    best = t
                    break
            a = b
            seg = seg * 1.5
            k = k + 1
    if M.grid_on == 1:
        a, b = box_span(M.glo, M.ghi, o, d, best)
        if b > a:
            t = float(a)
            for k in range(1024):
                x, st = rand(st)
                t = t - wp.log(1.0 - x) / M.gsigma
                if t >= b:
                    break
                x, st = rand(st)
                if x * M.gsigma < grid_density(S, o + d * t):
                    kind = 2
                    best = t
                    break
    return kind, best, st


@wp.func
def height_integral(h0: float, dy: float, f: float, t: float):
    """Closed form of the optical depth of exp(-f * max(h, 0)) along a segment."""
    if f <= 0.0:
        return t
    if wp.abs(dy) * t < 1.0e-4:
        return t * wp.exp(-f * wp.max(h0, 0.0))
    h1 = h0 + dy * t
    a = h0
    if h0 > 0.0:
        a = (1.0 - wp.exp(-f * h0)) / f
    b = h1
    if h1 > 0.0:
        b = (1.0 - wp.exp(-f * h1)) / f
    return wp.max((b - a) / dy, 0.0)


@wp.func
def transmittance(S: SceneData, o: wp.vec3, d: wp.vec3, tmax: float, rng: wp.uint32):
    """Ratio tracking through both components."""
    M = S.med
    st = rng
    T = float(1.0)
    x = float(0.0)
    end = wp.min(tmax, M.tmax)
    if M.on == 1 and M.sigma > 0.0:
        if M.noise <= 0.0:
            T = T * wp.exp(-M.sigma * height_integral(o[1] - M.y0, d[1], M.falloff, end))
        else:
            a = float(0.0)
            seg = float(4.0 / wp.max(M.falloff, 0.02))
            k = int(0)
            while a < end and k < 384 and T > 0.0:
                b = wp.min(a + seg, end)
                sm = wp.max(M.sigma * wp.exp(-M.falloff * wp.max(o[1] + d[1] * a - M.y0, 0.0)), M.sigma * wp.exp(-M.falloff * wp.max(o[1] + d[1] * b - M.y0, 0.0)))
                t = float(a)
                while sm > 1.0e-9:
                    x, st = rand(st)
                    t = t - wp.log(1.0 - x) / sm
                    k = k + 1
                    if t >= b or k > 384:
                        break
                    T = T * (1.0 - fog_density(M, o + d * t) / sm)
                    if T < 0.05:
                        x, st = rand(st)
                        if x > 0.5:
                            T = 0.0
                            break
                        T = T * 2.0
                a = b
                seg = seg * 1.5
                k = k + 1
    if M.grid_on == 1 and T > 0.0:
        a, b = box_span(M.glo, M.ghi, o, d, end)
        if b > a:
            t = float(a)
            for k in range(1024):
                x, st = rand(st)
                t = t - wp.log(1.0 - x) / M.gsigma
                if t >= b:
                    break
                T = T * (1.0 - grid_density(S, o + d * t) / M.gsigma)
                if T < 0.05:
                    x, st = rand(st)
                    if x > 0.5:
                        T = 0.0
                        break
                    T = T * 2.0
    return T


@wp.func
def hg(c: float, g: float):
    k = 1.0 + g * g - 2.0 * g * c
    return (1.0 - g * g) / (4.0 * PI * k * wp.sqrt(wp.max(k, 1.0e-9)))


@wp.func
def hg_sample(d: wp.vec3, g: float, u: wp.vec2):
    """d: propagation direction"""
    c = 1.0 - 2.0 * u[0]
    if wp.abs(g) > 1.0e-3:
        q = (1.0 - g * g) / (1.0 - g + 2.0 * g * u[0])
        c = (1.0 + g * g - q * q) / (2.0 * g)
    s = wp.sqrt(wp.max(0.0, 1.0 - c * c))
    a = 2.0 * PI * u[1]
    return to_world(vec3(s * wp.cos(a), s * wp.sin(a), c), d)
