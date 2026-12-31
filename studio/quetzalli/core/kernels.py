"""Wavefront stages. Each kernel handles one kind of work and pushes survivors to the next queue."""
import warp as wp
from .maths import *
from .types import *
from .bsdf import *
from .trace import *
from .lights import *
from .medium import *


wp.set_module_options({"enable_backward": False, "max_unroll": 1, "fast_math": True})
# queue counters
C_NEXT, C_MISS, C_SURF, C_MED, C_SSS, C_SHADOW = 0, 1, 2, 3, 4, 5
DIM0, DIMB = 2, 4


@wp.func
def gauss(x: float, m: float, s: float):
    return wp.exp(-0.5 * sqr((x - m) / s))


@wp.func
def add_light(S: SceneData, P: Paths, i: int, c: wp.vec3, depth: int):
    v = mul(P.T[i], c)
    if depth > 0 and S.clamp > 0.0:
        m = maxc(v)
        if m > S.clamp:
            v = v * (S.clamp / m)
    if wp.isfinite(v[0] + v[1] + v[2]):
        P.L[i] = P.L[i] + v


@wp.func
def push_shadow(S: SceneData, P: Paths, cnt: wp.array(dtype=wp.int32), i: int, o: wp.vec3, d: wp.vec3, t: float, c: wp.vec3, depth: int):
    v = c
    if depth > 0 and S.clamp > 0.0:
        m = maxc(v)
        if m > S.clamp:
            v = v * (S.clamp / m)
    if maxc(v) > 0.0 and wp.isfinite(v[0] + v[1] + v[2]):
        k = wp.atomic_add(cnt, C_SHADOW, 1)
        P.so[k] = o
        P.sd[k] = d
        P.st[k] = t
        P.sc[k] = v
        P.si[k] = i


@wp.kernel
def k_raygen(cam: Camera, W: int, H: int, pixels: wp.array(dtype=wp.int32), base: int, sample: int, seed: int, fwidth: float, P: Paths, q: wp.array(dtype=wp.int32)):
    i = wp.tid()
    px = pixels[base + i]
    x = px % W
    y = px // W
    s = hash_c(wp.uint32(px), wp.uint32(seed))
    P.seed[i] = s
    P.idx[i] = wp.uint32(sample)
    P.rng[i] = hash_c(s, wp.uint32(sample) + wp.uint32(77731))
    u = sobol2(wp.uint32(sample), s, 0)
    # tent filter importance sampling
    fx = wp.where(u[0] < 0.5, wp.sqrt(2.0 * u[0]) - 1.0, 1.0 - wp.sqrt(2.0 - 2.0 * u[0]))
    fy = wp.where(u[1] < 0.5, wp.sqrt(2.0 * u[1]) - 1.0, 1.0 - wp.sqrt(2.0 - 2.0 * u[1]))
    sx = (2.0 * (float(x) + 0.5 + fx * fwidth) / float(W) - 1.0) * cam.aspect + cam.shift[0]
    sy = 1.0 - 2.0 * (float(y) + 0.5 + fy * fwidth) / float(H) + cam.shift[1]
    d = wp.normalize(cam.f + cam.r * (sx * cam.tan) + cam.u * (sy * cam.tan))
    o = cam.o
    if cam.lens > 0.0:
        v = sobol2(wp.uint32(sample), s, 1)
        r = wp.sqrt(v[0])
        a = 2.0 * PI * v[1]
        if cam.blades > 2:
            n = float(cam.blades)
            seg = 2.0 * PI / n
            b = a - wp.floor(a / seg) * seg - 0.5 * seg
            r = r * wp.cos(0.5 * seg) / wp.cos(b)
            a = a + cam.rot
        fp = o + d * (cam.focus / wp.dot(d, cam.f))
        o = o + (cam.r * wp.cos(a) + cam.u * wp.sin(a)) * (r * cam.lens)
        d = wp.normalize(fp - o)
    P.o[i] = o
    P.d[i] = d
    P.T[i] = one()
    P.L[i] = vec3(0.0, 0.0, 0.0)
    P.pix[i] = px
    P.pdf[i] = -1.0
    P.depth[i] = 0
    P.lam[i] = 0.4 + 0.3 * u2f(hash_c(P.rng[i], wp.uint32(9176)))
    P.done[i] = 0
    P.alb[i] = vec3(0.0, 0.0, 0.0)
    P.nrm[i] = vec3(0.0, 0.0, 0.0)
    P.dep[i] = 1.0e6
    P.dyn[i] = 0.0
    q[i] = i


@wp.kernel
def k_trace(S: SceneData, P: Paths, q: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32), qm: wp.array(dtype=wp.int32), qs: wp.array(dtype=wp.int32), qv: wp.array(dtype=wp.int32)):
    i = q[wp.tid()]
    o = P.o[i]
    d = P.d[i]
    mask = 7
    if P.depth[i] == 0:
        mask = 1
    t, hi, hf, hb = closest(S, o, d, 1.0e8, mask)
    kind = 0
    if S.med.on == 1 or S.med.grid_on == 1:
        kind, tm, st = medium_sample(S, o, d, t, P.rng[i])
        P.rng[i] = st
        if kind > 0:
            t = tm
    cam = 0
    if P.depth[i] == 0:
        cam = 1
    if S.n_light > 0:
        e = lights_hit(S, o, d, t, P.pdf[i], cam)
        if maxc(e) > 0.0:
            add_light(S, P, i, e, P.depth[i])
    P.t[i] = t
    if P.done[i] == 0:
        P.dep[i] = wp.min(P.dep[i], t)
    if kind > 0:
        P.hi[i] = kind
        qv[wp.atomic_add(cnt, C_MED, 1)] = i
    elif hi < 0:
        qm[wp.atomic_add(cnt, C_MISS, 1)] = i
    else:
        P.hi[i] = hi
        P.hf[i] = hf
        P.hb[i] = hb
        qs[wp.atomic_add(cnt, C_SURF, 1)] = i


@wp.kernel
def k_miss(S: SceneData, P: Paths, q: wp.array(dtype=wp.int32), W: int, H: int):
    i = q[wp.tid()]
    d = P.d[i]
    if P.depth[i] == 0 and S.bg_on == 1:
        px = P.pix[i]
        x = (float(px % W) + 0.5) / float(W) * 2.0 - 1.0
        y = (float(px // W) + 0.5) / float(H) * 2.0 - 1.0
        c = wp.lerp(S.bg1, S.bg0, sstep(0.0, 1.3, wp.sqrt(x * x + y * y)))
        add_light(S, P, i, c, 0)
        if P.done[i] == 0:
            P.alb[i] = vec3(wp.min(c[0], 1.0), wp.min(c[1], 1.0), wp.min(c[2], 1.0))
            P.done[i] = 1
        return
    e = env_radiance(S, d)
    if P.done[i] == 0:
        P.alb[i] = e / (one()[0] + maxc(e))
        P.done[i] = 1
    w = 1.0
    if P.pdf[i] > 0.0:
        pl = env_pdf(S, d)
        w = sqr(P.pdf[i]) / (sqr(P.pdf[i]) + sqr(pl))
    add_light(S, P, i, e * w, P.depth[i])


@wp.kernel
def k_medium(S: SceneData, P: Paths, q: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32), qn: wp.array(dtype=wp.int32), maxd: int):
    i = q[wp.tid()]
    dep = P.depth[i]
    o = P.o[i]
    d = P.d[i]
    p = o + d * P.t[i]
    M = S.med
    al = M.albedo
    g = M.g
    if P.hi[i] == 2:
        al = M.galbedo
        g = M.gg
        if maxc(M.gemit) > 0.0:
            add_light(S, P, i, M.gemit, dep)
    T = mul(P.T[i], al)
    if P.done[i] == 0:
        P.alb[i] = al
        P.nrm[i] = -d
        P.done[i] = 1
    s = P.seed[i]
    n = P.idx[i]
    b = DIM0 + dep * DIMB
    if S.n_light > 0:
        ul = sobol2(n, s, b)
        wi, tl, Li, pl = light_sample(S, p, ul[1], sobol2(n, s, b + 2))
        if pl > 0.0:
            f = hg(wp.dot(d, wi), g)
            w = sqr(pl) / (sqr(pl) + sqr(f))
            push_shadow(S, P, cnt, i, p, wi, tl, mul(T, Li) * (f * w / pl), dep)
    u = sobol2(n, s, b + 1)
    wi = hg_sample(d, g, u)
    P.pdf[i] = hg(wp.dot(d, wi), g)
    if dep >= 2:
        k = wp.min(maxc(T), 0.95)
        r = sobol2(n, s, b + 3)
        if r[0] >= k:
            return
        T = T / k
    if dep + 1 >= maxd:
        return
    P.T[i] = T
    P.o[i] = p
    P.d[i] = wi
    P.depth[i] = dep + 1
    qn[wp.atomic_add(cnt, C_NEXT, 1)] = i


@wp.kernel
def k_surface(S: SceneData, P: Paths, q: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32), qn: wp.array(dtype=wp.int32), qx: wp.array(dtype=wp.int32), maxd: int):
    i = q[wp.tid()]
    dep = P.depth[i]
    d = P.d[i]
    I = S.inst[P.hi[i]]
    m = S.mats[I.mat]
    s = surface(S, P.hi[i], P.hf[i], P.hb[i], d)
    T = P.T[i]
    if m.trans > 0.0 and s.front == 0:
        T = mul(T, expv(m.atten * (-P.t[i])))
        P.T[i] = T
    if maxc(s.emit) > 0.0:
        add_light(S, P, i, s.emit, dep)
    if m.xray > 0.0:
        # see-through shell: a glow that grows towards the outline, then straight on without spending a bounce
        rim = wp.pow(1.0 - wp.abs(wp.dot(s.ns, d)), 2.5)
        add_light(S, P, i, s.base * (m.xray * (1.6 * rim + 0.02)), dep)
        P.T[i] = T * 0.96
        P.o[i] = offset_ray(s.p, d, 0.0)
        qn[wp.atomic_add(cnt, C_NEXT, 1)] = i
        return
    if P.done[i] == 0:
        P.alb[i] = wp.lerp(s.base, one(), m.trans)
        if (I.flags & 8) != 0:
            P.dyn[i] = 1.0
        P.nrm[i] = s.ns
        P.done[i] = 1
    wo = to_local(-d, s.ns)
    q0 = make_shade(m, s)
    if m.disp > 0.0 and m.trans > 0.0:
        # one wavelength per path, chosen at birth and applied at the first dispersive interface
        l = wp.abs(P.lam[i])
        if P.lam[i] > 0.0:
            T = mul(T, vec3(gauss(l, 0.608, 0.038) + 0.22 * gauss(l, 0.425, 0.016), gauss(l, 0.545, 0.036), gauss(l, 0.456, 0.027)))
            T = mul(T, vec3(2.9184, 3.3255, 4.5195))
            P.T[i] = T
            P.lam[i] = -l
        q0.ior = m.ior + m.disp * (1.0 / (l * l) - 2.8963)
        q0.eta = wp.where(q0.inside == 1, q0.ior, 1.0 / q0.ior)
    sh = lobes(q0, wo, S.lut, S.lutd)
    sd = P.seed[i]
    n = P.idx[i]
    b = DIM0 + dep * DIMB
    u0 = sobol2(n, sd, b)
    # next-event estimation
    if S.n_light > 0:
        wi, tl, Li, pl = light_sample(S, s.p, u0[1], sobol2(n, sd, b + 2))
        if pl > 0.0:
            side = wp.dot(wi, s.ng)
            wl = to_local(wi, s.ns)
            if side * wl[2] > 0.0:
                f, pb = bsdf_eval(sh, wo, wl)
                if maxc(f) > 0.0:
                    w = sqr(pl) / (sqr(pl) + sqr(pb))
                    push_shadow(S, P, cnt, i, offset_ray(s.p, s.ng * wp.sign(side), 0.0), wi, tl, mul(mul(T, f), Li) * (w / pl), dep)
    if dep + 1 >= maxd:
        return
    u = sobol2(n, sd, b + 1)
    code, wl = bsdf_sample(sh, wo, u0[0], u)
    if code == 0:
        return
    if code == 2:
        k = (1.0 - sh.Ed) * sh.sss * (1.0 - m.metallic) * (1.0 - m.trans)
        if m.coat > 0.0:
            k = k * (1.0 - m.coat * fresnel_d(wp.max(wo[2], 0.001), 1.0 / 1.5))
        P.T[i] = T * (k / sh.px)
        P.o[i] = s.p
        P.d[i] = s.ng
        P.alb[i] = P.alb[i]
        P.sc[i + P.pix.shape[0] * 2] = s.base
        qx[wp.atomic_add(cnt, C_SSS, 1)] = i
        return
    f, pdf = bsdf_eval(sh, wo, wl)
    if pdf <= 0.0 or maxc(f) <= 0.0:
        return
    wi = wp.normalize(to_world(wl, s.ns))
    side = wp.dot(wi, s.ng)
    if side * wl[2] <= 0.0:
        return
    T = mul(T, f) / pdf
    if dep >= 2:
        k = wp.min(maxc(T), 0.96)
        r = sobol2(n, sd, b + 3)
        if r[0] >= k:
            return
        T = T / k
    P.T[i] = T
    P.pdf[i] = pdf
    P.o[i] = offset_ray(s.p, s.ng * wp.sign(side), 0.0)
    P.d[i] = wi
    P.depth[i] = dep + 1
    qn[wp.atomic_add(cnt, C_NEXT, 1)] = i


@wp.kernel
def k_sss(S: SceneData, P: Paths, q: wp.array(dtype=wp.int32), cnt: wp.array(dtype=wp.int32), qn: wp.array(dtype=wp.int32), maxd: int, steps: int):
    """Brute-force random walk inside the instance (spectral MIS over the three channels)."""
    i = q[wp.tid()]
    I = S.inst[P.hi[i]]
    m = S.mats[I.mat]
    A = P.sc[i + P.pix.shape[0] * 2]
    n = P.d[i]
    p = P.o[i]
    st = P.rng[i]
    al = vec3(0.0, 0.0, 0.0)
    sg = vec3(0.0, 0.0, 0.0)
    for c in range(3):
        a = wp.clamp(A[c], 0.004, 0.985)
        # Kulla & Conty 2017 albedo inversion
        al[c] = 1.0 - wp.exp(-5.09406 * a + 2.61188 * a * a - 4.31805 * a * a * a)
        sg[c] = (1.9 - a + 3.5 * (a - 0.8) * (a - 0.8)) / wp.max(m.sss_r[c], 1.0e-7)
    mfp = 1.0 / wp.max(sg[0], wp.max(sg[1], sg[2]))
    x, st = rand(st)
    y, st = rand(st)
    d = to_world(cos_hemi(vec2(x, y)), -n)
    o = p - n * wp.min(mfp * 0.05, 1.0e-3 + mfp * 0.02)
    T = one()
    ok = int(0)
    ng = n
    for k in range(steps):
        w = mul(T, al)
        w = w / (w[0] + w[1] + w[2] + 1.0e-12)
        x, st = rand(st)
        ch = 2
        if x < w[0]:
            ch = 0
        elif x < w[0] + w[1]:
            ch = 1
        x, st = rand(st)
        t = -wp.log(1.0 - x) / sg[ch]
        r = wp.mesh_query_ray(I.mesh, I.Ri * (o - I.t), I.Ri * d, t)
        if r.result:
            e = expv(sg * (-r.t))
            T = mul(T, e) / wp.max(wp.dot(w, e), 1.0e-12)
            o = o + d * r.t
            ng = wp.normalize(wp.transpose(I.Ri) * r.normal)
            if wp.dot(ng, d) < 0.0:
                ng = -ng
            ok = 1
            break
        e = expv(sg * (-t))
        T = mul(T, mul(al, mul(sg, e))) / wp.max(wp.dot(w, mul(sg, e)), 1.0e-12)
        o = o + d * t
        if k > 8:
            c0 = wp.min(maxc(T), 0.99)
            x, st = rand(st)
            if x >= c0:
                break
            T = T / c0
        x, st = rand(st)
        y, st = rand(st)
        d = sphere_dir(vec2(x, y))
    if ok == 0:
        P.rng[i] = st
        return
    T = mul(P.T[i], T)
    dep = P.depth[i]
    po = offset_ray(o, ng, mfp * 0.02)
    if S.n_light > 0:
        x, st = rand(st)
        y, st = rand(st)
        z, st = rand(st)
        wi, tl, Li, pl = light_sample(S, o, z, vec2(x, y))
        cw = wp.dot(wi, ng)
        if pl > 0.0 and cw > 0.0:
            pb = cw * INV_PI
            push_shadow(S, P, cnt, i, po, wi, tl, mul(T, Li) * (pb * sqr(pl) / (sqr(pl) + sqr(pb)) / pl), dep)
    x, st = rand(st)
    y, st = rand(st)
    d = cos_hemi(vec2(x, y))
    if dep >= 2:
        k0 = wp.min(maxc(T), 0.96)
        x, st = rand(st)
        if x >= k0:
            P.rng[i] = st
            return
        T = T / k0
    P.rng[i] = st
    if dep + 1 >= maxd:
        return
    P.T[i] = T
    P.pdf[i] = d[2] * INV_PI
    P.o[i] = po
    P.d[i] = to_world(d, ng)
    P.depth[i] = dep + 1
    qn[wp.atomic_add(cnt, C_NEXT, 1)] = i


@wp.kernel
def k_shadow(S: SceneData, P: Paths, salt: int):
    k = wp.tid()
    o = P.so[k]
    d = P.sd[k]
    t = P.st[k] * 0.9999 - 1.0e-5
    if blocked(S, o, d, t):
        return
    c = P.sc[k]
    i = P.si[k]
    if S.med.on == 1 or S.med.grid_on == 1:
        c = c * transmittance(S, o, d, t, hash_c(P.rng[i] + wp.uint32(k), wp.uint32(salt)))
    wp.atomic_add(P.L, i, c)


@wp.kernel
def k_film(P: Paths, half: int, rgb: wp.array(dtype=wp.vec3), rgbh: wp.array(dtype=wp.vec3), alb: wp.array(dtype=wp.vec3), nrm: wp.array(dtype=wp.vec3), dep: wp.array(dtype=wp.float32), dyn: wp.array(dtype=wp.float32), num: wp.array(dtype=wp.float32)):
    i = wp.tid()
    p = P.pix[i]
    c = P.L[i]
    if not wp.isfinite(c[0] + c[1] + c[2]):
        c = vec3(0.0, 0.0, 0.0)
    wp.atomic_add(rgb, p, c)
    if half == 1:
        wp.atomic_add(rgbh, p, c)
    wp.atomic_add(alb, p, P.alb[i])
    wp.atomic_add(nrm, p, P.nrm[i])
    wp.atomic_add(dep, p, wp.min(P.dep[i], 1.0e4))
    wp.atomic_add(dyn, p, P.dyn[i])
    wp.atomic_add(num, p, 1.0)


@wp.kernel
def k_skin(rest: wp.array(dtype=wp.vec3), W: wp.array2d(dtype=wp.float32), J: wp.array2d(dtype=wp.int32), M: wp.array(dtype=wp.mat44), out: wp.array(dtype=wp.vec3)):
    """Linear blend skinning on the GPU."""
    i = wp.tid()
    p = wp.vec4(rest[i][0], rest[i][1], rest[i][2], 1.0)
    r = vec3(0.0, 0.0, 0.0)
    for k in range(4):
        q = M[J[i, k]] * p
        r = r + vec3(q[0], q[1], q[2]) * W[i, k]
    out[i] = r
