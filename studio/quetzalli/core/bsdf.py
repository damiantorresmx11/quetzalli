"""Layered principled BSDF.

Lobes: diffuse / diffuse transmission, GGX dielectric specular, GGX metal, rough refraction,
clearcoat, Charlie sheen, optional thin-film interference and random-walk subsurface entry.
All directions point away from the surface and live in the shading frame (n = +z)."""
import warp as wp
from .maths import *


@wp.struct
class Shade:
    base: wp.vec3
    metallic: wp.float32
    a: wp.float32           # GGX alpha
    rough: wp.float32
    ior: wp.float32         # relative to the outside
    eta: wp.float32         # n_i / n_t for this side of the interface
    F0: wp.vec3
    spec: wp.float32
    coat: wp.float32
    ca: wp.float32
    sheen: wp.float32
    sa: wp.float32
    sheen_col: wp.vec3
    trans: wp.float32
    thin: wp.float32
    thin_col: wp.vec3
    sss: wp.float32
    irid: wp.float32
    film_nm: wp.float32
    film_ior: wp.float32
    inside: wp.int32
    # lobe probabilities
    pc: wp.float32
    ps: wp.float32
    pt: wp.float32
    pd: wp.float32
    pb: wp.float32          # diffuse transmission
    px: wp.float32          # subsurface entry
    Ed: wp.float32          # directional albedo of the specular layer
    ms: wp.vec3             # multiple-scattering compensation


@wp.func
def fresnel_d(c: float, eta: float):
    """Unpolarised dielectric Fresnel. eta = n_i / n_t"""
    s2 = eta * eta * (1.0 - c * c)
    if s2 >= 1.0:
        return 1.0
    ct = wp.sqrt(1.0 - s2)
    a = (eta * c - ct) / (eta * c + ct)
    b = (c - eta * ct) / (c + eta * ct)
    return 0.5 * (a * a + b * b)


@wp.func
def schlick(F0: wp.vec3, c: float):
    m = wp.clamp(1.0 - c, 0.0, 1.0)
    m2 = m * m
    return F0 + (one() - F0) * (m2 * m2 * m)


@wp.func
def film_channel(c: float, nm: float, nf: float, F0: float, lam: float):
    """Airy reflectance of one thin film averaged around a wavelength (nm)."""
    st2 = (1.0 - c * c) / (nf * nf)
    ct = wp.sqrt(wp.max(0.0, 1.0 - st2))
    r12 = wp.sqrt(fresnel_d(c, 1.0 / nf))
    f23 = F0 + (1.0 - F0) * wp.pow(1.0 - ct, 5.0)
    r23 = wp.sqrt(f23)
    ph = 4.0 * PI * nf * nm * ct / lam + PI
    vis = wp.exp(-0.5 * sqr(4.0 * PI * nf * nm * ct * 38.0 / (lam * lam)) * 0.18)
    a = r12 * r12 + r23 * r23 + 2.0 * r12 * r23 * wp.cos(ph) * vis
    b = 1.0 + r12 * r12 * r23 * r23 + 2.0 * r12 * r23 * wp.cos(ph) * vis
    return wp.clamp(a / b, 0.0, 1.0)


@wp.func
def film(c: float, nm: float, nf: float, F0: wp.vec3):
    return vec3(film_channel(c, nm, nf, F0[0], 612.0), film_channel(c, nm, nf, F0[1], 549.0), film_channel(c, nm, nf, F0[2], 464.0))


@wp.func
def D_ggx(nh: float, a: float):
    a2 = a * a
    k = nh * nh * (a2 - 1.0) + 1.0
    return a2 / (PI * k * k)


@wp.func
def lam_ggx(c: float, a: float):
    c2 = c * c
    return 0.5 * (wp.sqrt(1.0 + a * a * (1.0 - c2) / wp.max(c2, 1.0e-9)) - 1.0)


@wp.func
def G1(c: float, a: float):
    return 1.0 / (1.0 + lam_ggx(wp.abs(c), a))


@wp.func
def G2(ci: float, co: float, a: float):
    return 1.0 / (1.0 + lam_ggx(wp.abs(ci), a) + lam_ggx(wp.abs(co), a))


@wp.func
def vndf(v: wp.vec3, a: float, u: wp.vec2):
    """Visible normal sampling with spherical caps (Dupuy & Benyoub 2023)."""
    w = wp.normalize(vec3(v[0] * a, v[1] * a, v[2]))
    ph = 2.0 * PI * u[0]
    z = (1.0 - u[1]) * (1.0 + w[2]) - w[2]
    s = wp.sqrt(wp.clamp(1.0 - z * z, 0.0, 1.0))
    h = vec3(s * wp.cos(ph), s * wp.sin(ph), z) + w
    return wp.normalize(vec3(h[0] * a, h[1] * a, wp.max(h[2], 1.0e-7)))


@wp.func
def charlie(nh: float, a: float):
    inv = 1.0 / a
    s = wp.sqrt(wp.max(0.0, 1.0 - nh * nh))
    return (2.0 + inv) * wp.pow(s, inv) / (2.0 * PI)


@wp.func
def lut2(L: wp.array(dtype=wp.float32), c: float, r: float):
    x = wp.clamp(c, 0.0, 1.0) * 31.0
    y = wp.clamp(r, 0.0, 1.0) * 31.0
    x0 = wp.min(int(x), 30)
    y0 = wp.min(int(y), 30)
    fx = x - float(x0)
    fy = y - float(y0)
    return wp.lerp(wp.lerp(L[y0 * 32 + x0], L[y0 * 32 + x0 + 1], fx), wp.lerp(L[y0 * 32 + 32 + x0], L[y0 * 32 + 33 + x0], fx), fy)


@wp.func
def spec_F(s: Shade, c: float):
    F = schlick(s.F0, c)
    if s.irid > 0.0:
        F = F * (1.0 - s.irid) + film(c, s.film_nm, s.film_ior, s.F0) * s.irid
    if s.metallic < 1.0:
        d = one() * (fresnel_d(c, s.eta) * s.spec)
        if s.irid > 0.0:
            d = d * (1.0 - s.irid) + film(c, s.film_nm, s.film_ior, one() * 0.04) * s.irid
        F = F * s.metallic + d * (1.0 - s.metallic)
    return F


@wp.func
def lobes(s: Shade, wo: wp.vec3, lut: wp.array(dtype=wp.float32), lutd: wp.array(dtype=wp.float32)):
    """Fill in layer albedos and the sampling distribution for this view direction."""
    r = s
    c = wp.max(wo[2], 1.0e-4)
    E = lut2(lut, c, s.rough)
    f0 = sqr((s.ior - 1.0) / (s.ior + 1.0))
    r.Ed = wp.min(lut2(lutd, c, s.rough) * f0 / 0.04 * s.spec, 0.95)
    Fa = s.F0 * s.metallic + one() * (f0 * s.spec * (1.0 - s.metallic))
    r.ms = one() + Fa * ((1.0 - E) / wp.max(E, 0.05) * (1.0 - s.trans * (1.0 - s.metallic)))
    dw = (1.0 - s.metallic) * (1.0 - s.trans)
    wc = s.coat * lut2(lutd, c, wp.sqrt(s.ca))
    fc = spec_F(s, c)
    wspec = wp.max(lum(fc), 0.02) * wp.where(s.spec > 0.0 or s.metallic > 0.0, 1.0, 0.0)
    wt = (1.0 - s.metallic) * s.trans * (1.0 - fresnel_d(c, s.eta))
    wd = dw * wp.max(lum(s.base), 0.02) * (1.0 - r.Ed) * (1.0 - s.sss) * (1.0 - s.thin) + 0.25 * s.sheen
    wb = dw * wp.max(lum(s.thin_col), 0.02) * s.thin * (1.0 - r.Ed)
    wx = dw * s.sss * (1.0 - r.Ed)
    t = wc + wspec + wt + wd + wb + wx + 1.0e-9
    r.pc = wc / t
    r.ps = wspec / t
    r.pt = wt / t
    r.pd = wd / t
    r.pb = wb / t
    r.px = wx / t
    return r


@wp.func
def bsdf_eval(s: Shade, wo: wp.vec3, wi: wp.vec3):
    """Returns f * |cos| and the total sampling pdf (subsurface excluded)."""
    co = wo[2]
    ci = wi[2]
    f = vec3(0.0, 0.0, 0.0)
    pdf = 0.0
    if co <= 1.0e-5 or wp.abs(ci) <= 1.0e-6:
        return f, 0.0
    under = 1.0
    if s.coat > 0.0:
        under = 1.0 - s.coat * fresnel_d(co, 1.0 / 1.5)
    dw = (1.0 - s.metallic) * (1.0 - s.trans)
    if ci > 0.0:
        h = wp.normalize(wo + wi)
        oh = wp.clamp(wp.dot(wo, h), 0.0, 1.0)
        # specular reflection (metal and dielectric interfaces)
        if s.ps > 0.0:
            D = D_ggx(h[2], s.a)
            sp = D * G2(ci, co, s.a) / (4.0 * co)
            f = f + mul(mul(spec_F(s, oh), s.ms) * sp, one()) * under
            pdf = pdf + s.ps * D * G1(co, s.a) / (4.0 * co)
        # diffuse
        k = dw * (1.0 - s.sss) * (1.0 - s.thin)
        f = f + s.base * (k * (1.0 - s.Ed) * ci * INV_PI * under)
        pdf = pdf + s.pd * ci * INV_PI
        if s.sheen > 0.0:
            Dc = charlie(h[2], s.sa)
            V = 1.0 / (4.0 * (ci + co - ci * co) + 1.0e-5)
            f = f + s.sheen_col * (s.sheen * Dc * V * ci * under)
        if s.coat > 0.0:
            Dk = D_ggx(h[2], s.ca)
            f = f + one() * (s.coat * fresnel_d(oh, 1.0 / 1.5) * Dk * G2(ci, co, s.ca) / (4.0 * co))
            pdf = pdf + s.pc * Dk * G1(co, s.ca) / (4.0 * co)
    else:
        if s.thin > 0.0:
            f = f + s.thin_col * (dw * s.thin * (1.0 - s.Ed) * (-ci) * INV_PI * under)
            pdf = pdf + s.pb * (-ci) * INV_PI
        if s.trans > 0.0 and s.metallic < 1.0:
            # Walter et al. 2007
            h = wo * s.eta + wi
            h = wp.normalize(h)
            if h[2] < 0.0:
                h = -h
            oh = wp.dot(wo, h)
            ih = wp.dot(wi, h)
            if oh > 0.0 and ih < 0.0:
                F = fresnel_d(oh, s.eta)
                D = D_ggx(h[2], s.a)
                den = sqr(s.eta * oh + ih)
                j = wp.abs(ih) / wp.max(den, 1.0e-9)
                k = D * G2(ci, co, s.a) * oh * j / co
                f = f + s.base * ((1.0 - s.metallic) * s.trans * (1.0 - F) * k * under * s.eta * s.eta)
                pdf = pdf + s.pt * D * G1(co, s.a) * oh * j / co
    return f, pdf


@wp.func
def bsdf_sample(s: Shade, wo: wp.vec3, uc: float, u: wp.vec2):
    """Pick a lobe and a direction. Returns (code, wi): 0 failed, 1 ok, 2 enter the medium."""
    x = uc
    if x < s.ps:
        h = vndf(wo, s.a, u)
        wi = h * (2.0 * wp.dot(wo, h)) - wo
        if wi[2] <= 0.0:
            return 0, wi
        return 1, wi
    x = x - s.ps
    if x < s.pd:
        return 1, cos_hemi(u)
    x = x - s.pd
    if x < s.pc:
        h = vndf(wo, s.ca, u)
        wi = h * (2.0 * wp.dot(wo, h)) - wo
        if wi[2] <= 0.0:
            return 0, wi
        return 1, wi
    x = x - s.pc
    if x < s.pt:
        h = vndf(wo, s.a, u)
        c = wp.dot(wo, h)
        k = 1.0 - s.eta * s.eta * (1.0 - c * c)
        if k <= 0.0:
            return 0, wo
        wi = wp.normalize(h * (s.eta * c - wp.sqrt(k)) - wo * s.eta)
        if wi[2] >= 0.0:
            return 0, wi
        return 1, wi
    x = x - s.pt
    if x < s.pb:
        w = cos_hemi(u)
        return 1, vec3(w[0], w[1], -w[2])
    if s.px > 0.0:
        return 2, wo
    return 0, wo
