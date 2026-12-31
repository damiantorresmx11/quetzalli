"""Light sampling. Every light carries an exact pdf so it can be combined with BSDF sampling (MIS)."""
import warp as wp
from .maths import *
from .types import *


@wp.func
def env_dir_uv(S: SceneData, d: wp.vec3):
    u = wp.atan2(d[0], -d[2]) * (0.5 * INV_PI) + 0.5 + S.env_rot
    return vec2(u - wp.floor(u), wp.acos(wp.clamp(d[1], -1.0, 1.0)) * INV_PI)


@wp.func
def env_radiance(S: SceneData, d: wp.vec3):
    if S.env_w == 0:
        return vec3(0.0, 0.0, 0.0)
    uv = env_dir_uv(S, d)
    x = uv[0] * float(S.env_w) - 0.5
    y = uv[1] * float(S.env_h) - 0.5
    x0 = int(wp.floor(x))
    y0 = int(wp.floor(y))
    fx = x - float(x0)
    fy = y - float(y0)
    x1 = (x0 + 1 + S.env_w) % S.env_w
    x0 = (x0 + S.env_w) % S.env_w
    y1 = wp.clamp(y0 + 1, 0, S.env_h - 1)
    y0 = wp.clamp(y0, 0, S.env_h - 1)
    a = wp.lerp(S.env[y0 * S.env_w + x0], S.env[y0 * S.env_w + x1], fx)
    b = wp.lerp(S.env[y1 * S.env_w + x0], S.env[y1 * S.env_w + x1], fx)
    return wp.lerp(a, b, fy) * S.env_scale


@wp.func
def cdf_find(c: wp.array(dtype=wp.float32), off: int, n: int, x: float):
    lo = int(0)
    hi = int(n - 1)
    while lo < hi:
        m = (lo + hi) // 2
        if c[off + m] < x:
            lo = m + 1
        else:
            hi = m
    return lo


@wp.func
def env_pdf(S: SceneData, d: wp.vec3):
    """pdf of environment sampling in solid angle, including light selection"""
    if S.env_light < 0:
        return 0.0
    uv = env_dir_uv(S, d)
    ix = wp.min(int(uv[0] * float(S.env_w)), S.env_w - 1)
    iy = wp.min(int(uv[1] * float(S.env_h)), S.env_h - 1)
    pm = S.env_marg[iy]
    if iy > 0:
        pm = pm - S.env_marg[iy - 1]
    o = iy * S.env_w
    pc = S.env_cond[o + ix]
    if ix > 0:
        pc = pc - S.env_cond[o + ix - 1]
    st = wp.sqrt(wp.max(1.0e-8, 1.0 - d[1] * d[1]))
    return pm * pc * float(S.env_w * S.env_h) / (2.0 * PI * PI * st) * S.lights[S.env_light].pmf


@wp.func
def pick_light(S: SceneData, x: float):
    k = int(0)
    while k < S.n_light - 1 and S.lights[k].cdf < x:
        k = k + 1
    return k


@wp.func
def light_sample(S: SceneData, p: wp.vec3, ul: float, u: wp.vec2):
    """Returns (direction, distance, radiance, solid-angle pdf incl. selection)."""
    k = pick_light(S, ul)
    L = S.lights[k]
    z = vec3(0.0, 0.0, 0.0)
    if L.kind == 0:
        q = L.p + L.u * (2.0 * u[0] - 1.0) + L.v * (2.0 * u[1] - 1.0)
        w = q - p
        r2 = wp.dot(w, w)
        r = wp.sqrt(r2)
        w = w / r
        c = -wp.dot(L.n, w)
        if c <= 1.0e-6:
            return w, r, z, 0.0
        return w, r, L.col, r2 / (L.area * c) * L.pmf
    if L.kind == 1:
        w = L.p - p
        r2 = wp.dot(w, w)
        s2 = L.r * L.r / r2
        if s2 >= 0.9999:
            return w, 0.0, z, 0.0
        cm = wp.sqrt(1.0 - s2)
        om = s2 / (1.0 + cm)            # 1 - cos, accurate for small cones
        ct = 1.0 - u[0] * om
        st = wp.sqrt(wp.max(0.0, 1.0 - ct * ct))
        a = 2.0 * PI * u[1]
        d = to_world(vec3(st * wp.cos(a), st * wp.sin(a), ct), w / wp.sqrt(r2))
        b = wp.dot(w, d)
        t = b - wp.sqrt(wp.max(0.0, L.r * L.r - (r2 - b * b)))
        return d, t, L.col, L.pmf / (2.0 * PI * om)
    if L.kind == 2:
        om = 1.0 - L.r
        ct = 1.0 - u[0] * om
        st = wp.sqrt(wp.max(0.0, 1.0 - ct * ct))
        a = 2.0 * PI * u[1]
        d = to_world(vec3(st * wp.cos(a), st * wp.sin(a), ct), L.n)
        return d, 1.0e8, L.col, L.pmf / (2.0 * PI * om)
    iy = cdf_find(S.env_marg, 0, S.env_h, u[0])
    m0 = 0.0
    if iy > 0:
        m0 = S.env_marg[iy - 1]
    fy = (u[0] - m0) / wp.max(S.env_marg[iy] - m0, 1.0e-12)
    o = iy * S.env_w
    ix = cdf_find(S.env_cond, o, S.env_w, u[1])
    c0 = 0.0
    if ix > 0:
        c0 = S.env_cond[o + ix - 1]
    fx = (u[1] - c0) / wp.max(S.env_cond[o + ix] - c0, 1.0e-12)
    th = (float(iy) + wp.clamp(fy, 0.0, 1.0)) / float(S.env_h) * PI
    ph = ((float(ix) + wp.clamp(fx, 0.0, 1.0)) / float(S.env_w) - 0.5 - S.env_rot) * 2.0 * PI
    st = wp.sin(th)
    d = vec3(st * wp.sin(ph), wp.cos(th), -st * wp.cos(ph))
    return d, 1.0e8, env_radiance(S, d), env_pdf(S, d)


@wp.func
def lights_hit(S: SceneData, o: wp.vec3, d: wp.vec3, tmax: float, pdf: float, cam: int):
    """Emission of analytic lights crossed by a ray before tmax, MIS-weighted against pdf."""
    out = vec3(0.0, 0.0, 0.0)
    for k in range(S.n_light):
        L = S.lights[k]
        if cam == 1 and L.vis == 0:
            continue
        pl = float(0.0)
        if L.kind == 0:
            c = -wp.dot(d, L.n)
            if c > 1.0e-6:
                t = wp.dot(o - L.p, L.n) / c
                if t > 1.0e-5 and t < tmax:
                    e = o + d * t - L.p
                    if wp.abs(wp.dot(e, L.u)) <= wp.dot(L.u, L.u) and wp.abs(wp.dot(e, L.v)) <= wp.dot(L.v, L.v):
                        pl = t * t / (L.area * c) * L.pmf
        elif L.kind == 1:
            v = L.p - o
            b = wp.dot(v, d)
            r2 = wp.dot(v, v)
            q = L.r * L.r - (r2 - b * b)
            if q > 0.0 and b > 0.0 and r2 > L.r * L.r:
                if b - wp.sqrt(q) < tmax:
                    s2 = L.r * L.r / r2
                    pl = L.pmf * (1.0 + wp.sqrt(1.0 - s2)) / (2.0 * PI * s2)
        elif L.kind == 2:
            if wp.dot(d, L.n) >= L.r and tmax > 1.0e7:
                pl = L.pmf / (2.0 * PI * (1.0 - L.r))
        if pl > 0.0:
            w = float(1.0)
            if pdf > 0.0:
                w = pdf * pdf / (pdf * pdf + pl * pl)
            out = out + L.col * w
    return out
