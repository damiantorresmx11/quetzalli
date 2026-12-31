"""Two-level ray tracing (instances over triangle BVHs), textures and shading frames."""
import warp as wp
from .maths import *
from .types import *
from .bsdf import Shade


@wp.func
def closest(S: SceneData, o: wp.vec3, d: wp.vec3, tmax: float, mask: int):
    """Closest hit over every instance: (t, instance, face, barycentrics). instance < 0: miss"""
    t = float(tmax)
    hi = int(-1)
    hf = int(0)
    hb = vec2(0.0, 0.0)
    if S.n_inst == 0:
        return t, hi, hf, hb
    q = wp.bvh_query_ray(S.tlas, o, d)
    i = int(0)
    while wp.bvh_query_next(q, i, t):
        I = S.inst[i]
        if (I.flags & mask) != 0:
            r = wp.mesh_query_ray(I.mesh, I.Ri * (o - I.t), I.Ri * d, t)
            if r.result:
                t = r.t
                hi = i
                hf = r.face
                hb = vec2(r.u, r.v)
    return t, hi, hf, hb


@wp.func
def blocked(S: SceneData, o: wp.vec3, d: wp.vec3, tmax: float):
    if S.n_inst == 0:
        return False
    q = wp.bvh_query_ray(S.tlas, o, d)
    i = int(0)
    while wp.bvh_query_next(q, i, tmax):
        I = S.inst[i]
        if (I.flags & 2) != 0:
            if wp.mesh_query_ray_anyhit(I.mesh, I.Ri * (o - I.t), I.Ri * d, tmax):
                return True
    return False


@wp.func
def offset_ray(p: wp.vec3, n: wp.vec3, scale: float):
    e = 1.0e-5 * (1.0 + wp.max(wp.abs(p[0]), wp.max(wp.abs(p[1]), wp.abs(p[2])))) * 4.0
    return p + n * wp.max(e, scale)


@wp.func
def tex4(S: SceneData, k: int, uv: wp.vec2):
    T = S.texs[k]
    x = (uv[0] - wp.floor(uv[0])) * float(T.w) - 0.5
    y = (uv[1] - wp.floor(uv[1])) * float(T.h) - 0.5
    x0 = int(wp.floor(x))
    y0 = int(wp.floor(y))
    fx = x - float(x0)
    fy = y - float(y0)
    x1 = (x0 + 1 + T.w) % T.w
    y1 = (y0 + 1 + T.h) % T.h
    x0 = (x0 + T.w) % T.w
    y0 = (y0 + T.h) % T.h
    a = wp.lerp(S.texd[T.off + y0 * T.w + x0], S.texd[T.off + y0 * T.w + x1], fx)
    b = wp.lerp(S.texd[T.off + y1 * T.w + x0], S.texd[T.off + y1 * T.w + x1], fx)
    return wp.lerp(a, b, fy)


@wp.func
def height(kind: int, r: wp.vec3, uv: wp.vec2, f: float):
    """Procedural relief library, evaluated in rest space."""
    if kind == 1:       # skin: pores and micro relief
        c = worley(r * f)
        return sstep(0.05, 0.42, c) * 0.7 + worley(r * f * 2.3) * 0.35 + vnoise(r * f * 0.35) * 0.35
    if kind == 2:       # woven cloth
        a = wp.sin(uv[0] * f)
        b = wp.sin(uv[1] * f)
        return wp.max(a * wp.sign(wp.sin(uv[1] * f * 0.5)), b * wp.sign(wp.sin(uv[0] * f * 0.5 + 1.57))) * 0.5
    if kind == 3:       # feather barbs (u in -1..1, v along the shaft)
        return wp.sin((uv[1] - wp.abs(uv[0]) * 0.22) * f) * 0.5 + wp.exp(-uv[0] * uv[0] * 160.0) * 1.2
    if kind == 4:       # bark / rock
        rid = 1.0 - wp.abs(2.0 * fbm(vec3(r[0] * f, r[1] * f * 0.32, r[2] * f)) * 1.07 - 1.0)
        return rid * 0.8 + fbm(r * f * 3.1) * 0.5
    if kind == 5:       # fractal noise
        return fbm(r * f)
    if kind == 6:       # leaf venation (u in -1..1)
        v = wp.abs(wp.sin((uv[1] * 1.0 - wp.abs(uv[0]) * 0.45) * f))
        return wp.pow(v, 0.35) * 0.5 - wp.exp(-uv[0] * uv[0] * 220.0) * 0.8 + vnoise(r * f * 2.0) * 0.15
    if kind == 7:       # hammered metal
        return -sstep(0.0, 0.75, worley(r * f))
    if kind == 8:       # brushed scratches
        return vnoise(vec3(uv[0] * f * 40.0, uv[1] * f, 0.0)) * 0.6 + vnoise(vec3(uv[0] * f * 110.0, uv[1] * f * 2.0, 3.0)) * 0.4
    return 0.0


@wp.struct
class Surf:
    p: wp.vec3
    ng: wp.vec3         # geometric normal, facing the viewer
    ns: wp.vec3         # shading normal, facing the viewer
    uv: wp.vec2
    base: wp.vec3
    emit: wp.vec3
    front: wp.int32
    rough: wp.float32
    rest: wp.vec3


@wp.func
def surface(S: SceneData, i: int, face: int, b: wp.vec2, d: wp.vec3):
    s = Surf()
    I = S.inst[i]
    m = S.mats[I.mat]
    k = I.foff + face
    F = S.F[k]
    w = 1.0 - b[0] - b[1]
    P0 = wp.mesh_get_point(I.mesh, face * 3)
    P1 = wp.mesh_get_point(I.mesh, face * 3 + 1)
    P2 = wp.mesh_get_point(I.mesh, face * 3 + 2)
    e1 = I.R * (P1 - P0)
    e2 = I.R * (P2 - P0)
    s.p = I.R * (P0 * b[0] + P1 * b[1] + P2 * w) + I.t
    ng = wp.normalize(wp.cross(e1, e2))
    if wp.determinant(I.R) < 0.0:
        ng = -ng
    s.front = 1
    if wp.dot(ng, d) > 0.0:
        ng = -ng
        s.front = 0
    ia = I.voff + F[0]
    ib = I.voff + F[1]
    ic = I.voff + F[2]
    n = ng
    if (I.flags & 4) != 0:
        n = wp.normalize(wp.transpose(I.Ri) * (S.N[ia] * b[0] + S.N[ib] * b[1] + S.N[ic] * w))
        if wp.dot(n, ng) < 0.0:
            n = -n
    t0 = S.UV[k * 3]
    d1 = S.UV[k * 3 + 1] - t0
    d2 = S.UV[k * 3 + 2] - t0
    s.uv = t0 * b[0] + S.UV[k * 3 + 1] * b[1] + S.UV[k * 3 + 2] * w
    r0 = S.P0[ia]
    r1 = S.P0[ib] - r0
    r2 = S.P0[ic] - r0
    s.rest = r0 + r1 * b[1] + r2 * w
    base = m.base
    if m.use_back == 1 and s.front == 0:
        base = m.back
    if m.use_vcol == 1:
        base = mul(base, S.C[ia] * b[0] + S.C[ib] * b[1] + S.C[ic] * w)
    if m.t_base >= 0:
        c = tex4(S, m.t_base, s.uv)
        base = mul(base, vec3(c[0], c[1], c[2]))
    base = mul(base, I.tint)
    if m.grime > 0.0:
        g = fbm(s.rest * m.grime_f + I.tint * 17.0) * 1.07
        base = base * (1.0 + m.grime * (g - 0.5) * 2.0)
    s.base = vec3(wp.clamp(base[0], 0.0, 1.0), wp.clamp(base[1], 0.0, 1.0), wp.clamp(base[2], 0.0, 1.0))
    s.rough = m.rough
    if m.t_rough >= 0:
        c = tex4(S, m.t_rough, s.uv)
        s.rough = wp.clamp(s.rough * c[1], 0.0, 1.0)
    s.emit = m.emit
    if m.emit_vcol == 1:
        s.emit = mul(s.emit, S.C[ia] * b[0] + S.C[ib] * b[1] + S.C[ic] * w)
    if m.t_emit >= 0:
        c = tex4(S, m.t_emit, s.uv)
        s.emit = mul(s.emit, vec3(c[0], c[1], c[2]))
    if m.t_norm >= 0:
        det = d1[0] * d2[1] - d2[0] * d1[1]
        if wp.abs(det) > 1.0e-14:
            T = (e1 * d2[1] - e2 * d1[1]) / det
            T = T - n * wp.dot(n, T)
            if wp.length_sq(T) > 1.0e-20:
                T = wp.normalize(T)
                B = wp.cross(n, T) * wp.sign(det)
                c = tex4(S, m.t_norm, s.uv)
                n = wp.normalize(T * ((c[0] * 2.0 - 1.0) * m.nscale) + B * ((c[1] * 2.0 - 1.0) * m.nscale) + n * wp.max(c[2] * 2.0 - 1.0, 0.05))
    if m.bump > 0 and m.bump_s != 0.0:
        g11 = wp.dot(e1, e1)
        g12 = wp.dot(e1, e2)
        g22 = wp.dot(e2, e2)
        D = g11 * g22 - g12 * g12
        if D > 1.0e-30:
            tx = tangent(n)
            ty = wp.cross(n, tx)
            eps = 0.05 / m.bump_f
            if m.bump == 2 or m.bump == 3 or m.bump == 6 or m.bump == 8:
                eps = wp.sqrt(wp.sqrt(D)) * 0.01
            h0 = height(m.bump, s.rest, s.uv, m.bump_f)
            x1 = wp.dot(tx, e1)
            x2 = wp.dot(tx, e2)
            al = (x1 * g22 - x2 * g12) / D * eps
            be = (x2 * g11 - x1 * g12) / D * eps
            hx = height(m.bump, s.rest + r1 * al + r2 * be, s.uv + d1 * al + d2 * be, m.bump_f)
            x1 = wp.dot(ty, e1)
            x2 = wp.dot(ty, e2)
            al = (x1 * g22 - x2 * g12) / D * eps
            be = (x2 * g11 - x1 * g12) / D * eps
            hy = height(m.bump, s.rest + r1 * al + r2 * be, s.uv + d1 * al + d2 * be, m.bump_f)
            n = wp.normalize(n - (tx * (hx - h0) + ty * (hy - h0)) * (m.bump_s / eps))
    # keep the shading normal visible (Keller et al. style clamp)
    nd = -wp.dot(n, d)
    if nd < 0.02:
        n = wp.normalize(n - d * (0.02 - nd))
    if wp.dot(n, ng) <= 0.0:
        n = ng
    s.ng = ng
    s.ns = n
    return s


@wp.func
def make_shade(m: Material, s: Surf):
    r = Shade()
    r.base = s.base
    r.metallic = m.metallic
    r.rough = wp.max(s.rough, 0.02)
    r.a = wp.max(s.rough * s.rough, 0.0004)
    r.ior = m.ior
    r.eta = 1.0 / m.ior
    r.inside = 0
    if s.front == 0 and m.trans > 0.0:
        r.eta = m.ior
        r.inside = 1
    r.F0 = s.base
    r.spec = m.spec
    r.coat = m.coat
    r.ca = wp.max(m.coat_rough * m.coat_rough, 0.0004)
    r.sheen = m.sheen
    r.sa = wp.max(m.sheen_rough * m.sheen_rough, 0.02)
    r.sheen_col = m.sheen_col
    r.trans = m.trans
    r.thin = m.thin
    r.thin_col = mul(m.thin_col, s.base)
    r.sss = m.sss
    r.irid = m.irid
    r.film_nm = m.film_nm
    if m.irid > 0.0 and m.film_var > 0.0:
        r.film_nm = m.film_nm * (1.0 + m.film_var * (vnoise(s.rest * m.bump_f * 0.7 + vec3(3.0, 5.0, 7.0)) - 0.5) * 2.0)
    r.film_ior = m.film_ior
    r.ms = one()
    return r
