"""Resplendent quetzal (Pharomachrus mocinno), feather by feather. One unit is 10 cm."""
from .common import *

GREEN = np.array([.012, .205, .070])
GOLD = np.array([.060, .235, .035])
TEAL = np.array([.006, .165, .115])
RED = np.array([.47, .008, .012])


def blades(P, D, N, L, W, lift=.12, droop=.0, camber=.25, m=5, tip=2.2, root=.25, curl=None, grav=None):
    """Vectorised feather cards: root P, direction D, normal N, length L, half width W."""
    n = len(P)
    L, W = np.broadcast_to(L, n)[:, None], np.broadcast_to(W, n)[:, None]
    lift, droop = np.broadcast_to(lift, n)[:, None], np.broadcast_to(droop, n)[:, None]
    D = norm(D)
    N = norm(N - D * np.sum(N * D, 1, keepdims=True))
    S = np.cross(D, N)
    t = np.linspace(0, 1, m + 1)[None]
    sh = (root + (1 - root) * np.clip(t / .35, 0, 1) ** .7) * np.sqrt(np.clip(1 - t ** tip, 0, 1) + .003)
    cl = P[:, None] + D[:, None] * (L * t)[..., None] + N[:, None] * (L * (lift * t - droop * t ** 2))[..., None]
    if curl is not None:
        cl = cl + S[:, None] * (L * np.asarray(curl)[:, None] * t ** 2)[..., None]
    if grav is not None:
        cl = cl + np.array([0, -1, 0]) * (L * np.asarray(grav)[:, None] * t ** 2)[..., None]
    w = W * sh
    V = np.stack([cl - S[:, None] * w[..., None] - N[:, None] * (camber * w)[..., None], cl,
                  cl + S[:, None] * w[..., None] - N[:, None] * (camber * w)[..., None]], 2)      # n, m+1, 3, 3
    F = grid(3, m + 1)
    F = (F[None] + (np.arange(n) * (3 * (m + 1)))[:, None, None]).reshape(-1, 3)
    u = np.stack([np.tile([-1., 0, 1], m + 1), np.repeat(t[0], 3)], 1)
    uv = np.broadcast_to(u, (n,) + u.shape).reshape(-1, 2)
    return V.reshape(-1, 3), F, uv


def shade(c, n, m=5, seed=0, base=.45, tipc=1.25, jit=.12):
    """Vertex colours with a dark root and a lighter tip."""
    r = np.random.default_rng(seed)
    t = np.repeat(np.linspace(0, 1, m + 1), 3)
    g = base + (tipc - base) * t ** .8
    j = 1 + jit * r.normal(size=(n, 1, 1))
    return np.clip(np.asarray(c)[:, None] * g[None, :, None] * j, .002, .95).reshape(-1, 3)


class Body:
    """Body surface: a tube over a spine with dorsal and lateral radii. phi = 0 is the back, pi the belly."""

    def __init__(b, pts, rd, rl, up):
        pts = np.asarray(pts, float)
        s = np.linspace(0, 1, len(pts))
        b.c, b.rd, b.rl = CubicSpline(s, pts), CubicSpline(s, rd), CubicSpline(s, rl)
        b.dc = b.c.derivative()
        b.up = np.asarray(up, float)

    def at(b, s, ph):
        s = np.asarray(s, float)
        T = norm(b.dc(s))
        Z = norm(np.cross(np.broadcast_to(b.up, T.shape), T))
        D = np.cross(T, Z)
        rd, rl = np.maximum(b.rd(s), .02)[:, None], np.maximum(b.rl(s), .02)[:, None]
        c, sn = np.cos(ph)[:, None], np.sin(ph)[:, None]
        P = b.c(s) + D * (rd * c) + Z * (rl * sn)
        N = norm(D * (c / rd) + Z * (sn / rl))
        return P, N, T

    def surface(b, s, ph):
        """True surface point, normal and tangent (pointing at the head)."""
        s = np.asarray(s, float)
        P, _, _ = b.at(s, ph)
        a, c = b.at(np.clip(s - .006, 0, 1), ph)[0], b.at(np.clip(s + .006, 0, 1), ph)[0]
        T = norm(c - a)
        B = b.at(s, ph + .02)[0] - b.at(s, ph - .02)[0]
        N = norm(np.cross(T, B))
        o = P - b.c(s)
        N *= np.sign(np.sum(N * o, 1, keepdims=True))
        return P, N, T

    def mesh(b, ns=90, na=64):
        s, a = np.meshgrid(np.linspace(0, 1, ns), np.linspace(0, 2 * np.pi, na, endpoint=False), indexing='ij')
        P, _, _ = b.at(s.ravel(), a.ravel())
        P = np.concatenate([P, b.c(np.array([0., 1.]))])
        i, j = np.meshgrid(np.arange(ns - 1), np.arange(na), indexing='ij')
        A, B = (i * na + j).ravel(), (i * na + (j + 1) % na).ravel()
        k = np.arange(na); n0 = ns * na
        F = np.concatenate([np.stack([A, B, A + na], 1), np.stack([B, B + na, A + na], 1), np.stack([np.full(na, n0), (k + 1) % na, k], 1), np.stack([np.full(na, n0 + 1), n0 - na + k, n0 - na + (k + 1) % na], 1)])
        return P, F

    def scatter(b, sp, s0, s1, seed):
        """Seed points about sp(s) apart."""
        r = np.random.default_rng(seed)
        S, A = [], []
        s = s0
        k = 0
        while s < s1:
            d = sp(s)
            rad = .5 * (float(b.rd(s)) + float(b.rl(s)))
            n = max(6, int(2 * np.pi * max(rad, .03) / d))
            S.append(np.full(n, s))
            A.append((np.arange(n) + .5 * (k % 2)) / n * 2 * np.pi)
            s += d * .62 / np.linalg.norm(b.dc(s))
            k += 1
        S, A = np.concatenate(S), np.concatenate(A)
        return np.clip(S + r.normal(size=len(S)) * .010, 0, 1), A + r.normal(size=len(A)) * .11


def perched_body(turn=0., tilt=0.):
    """Spine of the perched_body pose."""
    b = Body([(-.62, -1.62, 0), (-.42, -1.10, 0), (-.14, -.42, 0), (.06, .32, 0), (.12, .93, 0), (.245, 1.38, 0), (.56, 1.515, 0)],
               [.16, .40, .64, .64, .52, .43, .065], [.18, .42, .66, .66, .50, .42, .065], (-1, .0, 0))
    hc = np.array([.24, 1.46, 0.])
    return b, hc


def head_warp(P, turn, tilt, pivot=(.08, 1.05, 0.), y0=.75, y1=1.45):
    """Turn the head smoothly: only vertices above the neck move."""
    w = ss(y0, y1, P[:, 1])
    a = np.radians(turn) * w
    t = np.radians(tilt) * w
    Q = P - pivot
    x, z = Q[:, 0] * np.cos(a) + Q[:, 2] * np.sin(a), -Q[:, 0] * np.sin(a) + Q[:, 2] * np.cos(a)
    y = Q[:, 1]
    x, y = x * np.cos(t) - y * np.sin(t), x * np.sin(t) + y * np.cos(t)
    return np.stack([x, y, z], 1) + pivot


def streamer(C, width, n=520, seed=0, ref=(0, 0, 1), droop=.10):
    """Long upper-tail covert: rachis plus individual barbs along the polyline C."""
    r = np.random.default_rng(seed)
    C = np.asarray(C, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    cs = CubicSpline(d / d[-1], C)
    LT = d[-1]
    t = np.sort(r.uniform(.01, .995, n))
    P, T = cs(t), norm(cs(t, 1))
    ref = np.asarray(ref, float)
    S = norm(np.cross(T, np.cross(np.broadcast_to(ref, T.shape), T)))
    N = np.cross(T, S)
    Vs, Fs, UV, Cs, o = [], [], [], [], 0
    for sg in (-1, 1):
        ta = t + r.uniform(-.5, .5, n) / n
        ang = .60 + .10 * r.normal(size=n)
        w = width * np.clip(ta / .10, .35, 1) ** .5 * np.clip((1 - ta) / .10, .10, 1) ** .6 * r.uniform(.75, 1.08, n)
        D = T * np.cos(ang)[:, None] + S * (sg * np.sin(ang))[:, None] + N * (.10 * r.normal(size=n))[:, None]
        V, F, uv = blades(P, D, N + S * (.35 * sg), w / np.sin(ang), LT / n * 1.25 + .004, lift=.03, droop=droop + .06 * r.normal(size=n), camber=.1, m=4, tip=3., root=.8, grav=.06 + .05 * r.random(n))
        k = r.random((n, 1))
        c = GREEN * (1 - k) + (TEAL if seed % 2 else GOLD) * k
        Vs.append(V); Fs.append(F + o); UV.append(uv); Cs.append(shade(c * .95, n, 4, seed + 5, .55, 1.25, .10)); o += len(V)
    V, F = tube(cs(np.linspace(0, 1, 60)), np.linspace(.020, .005, 60), 6, False)
    Vs.append(V); Fs.append(F + o); UV.append(np.zeros((len(V), 2))); Cs.append(np.ones((len(V), 1)) * GREEN * .35)
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(UV), np.concatenate(Cs)


_K = {}


class Acc:
    """Accumulates pieces that share a material. `detail` barbs per vane side replace flat cards."""

    def __init__(a, detail=0):
        a.V, a.F, a.U, a.C, a.n, a.detail = [], [], [], [], 0, detail

    def add(a, V, F, U, C):
        a.V.append(V); a.F.append(F + a.n); a.U.append(U); a.C.append(np.broadcast_to(C, V.shape)); a.n += len(V)

    def obj(a, warp=lambda X: X, detail=None):
        k = a.detail if detail is None else detail
        if not k:
            F = np.concatenate(a.F)
            return Obj(warp(np.concatenate(a.V)), F, uv=np.concatenate(a.U)[F], C=np.concatenate(a.C))
        o, n = [], 0
        for i, (V, F, U, C) in enumerate(zip(a.V, a.F, a.U, a.C)):
            M = card_rows(U)
            X = warp(V)
            if M < 4 or len(V) % (3 * M):
                q = (X, F - n, U, C)
            else:
                L = np.linalg.norm(np.diff(X.reshape(-1, M, 3, 3)[:, :, 1], axis=1), axis=2).sum(1).mean()
                # remembered so that the topology stays fixed while the bird moves
                K = _K.setdefault((k, i, len(V), M), int(np.clip(k * (L / .3) ** .75, 8, 90)))
                q = barbs(X, C, M, K, i)
            o.append(q)
            n += len(V)
        off = np.cumsum([0] + [len(q[0]) for q in o])
        F = np.concatenate([q[1] + s for q, s in zip(o, off)])
        return Obj(np.concatenate([q[0] for q in o]), F, uv=np.concatenate([q[2] for q in o])[F], C=np.concatenate([q[3] for q in o]))


def plumage(b, grow=None, eyeoff=np.zeros(3), dens=1., head=.72, wind=0., perch=True):
    """Contour feather tracts. grow(s, a) in 0..1 lets them sprout."""
    r = np.random.default_rng(1)
    sp = lambda s: (.0225 if s > head + .05 else .0225 + .0515 * ss(head + .05, head - .25, s)) / dens
    S, A = b.scatter(sp, .03, .997, 2)
    P, N, T = b.surface(S, A)
    n = len(S)
    v = (1 - np.cos(A)) / 2                       # 0 back, 1 belly
    L = (.13 + .28 * ss(head + .06, head - .22, S)) * r.uniform(.85, 1.2, n)
    W = L * (.34 - .06 * ss(head, .3, S))
    fine = ss(head - .02, head + .10, S)
    L, W = L * (1 - .30 * fine), W * (1 - .52 * fine)
    lim = .515 + .015 * np.cos(A * 2) + .022 * r.normal(size=n)       # green/red border
    red = (S < lim) & (v > .42 + .05 * r.normal(size=n))
    de = np.linalg.norm(P * (1, 1, 0) + np.abs(P) * (0, 0, 1) - EYE - eyeoff, axis=1)
    L = L * (.45 + .55 * ss(.085, .24, de)); W = W * (.6 + .4 * ss(.085, .24, de))
    ok = de > .086
    gar = ss(.80, .92, S) * ss(.35, .7, v)
    L = L * (1 - .62 * gar)
    D = -T + N * .10 + r.normal(size=(n, 3)) * .07
    g = np.ones(n) if grow is None else grow(S, A)
    L, W = L * (.02 + .98 * g), W * (.10 + .90 * g)
    f = .10 + .10 * wind * r.normal(size=n)
    G, R = Acc(), Acc()
    k = np.clip(.5 + .5 * nz(P, 3.0, 4) + .25 * r.normal(size=n), 0, 1)[:, None]
    hd = ss(head - .10, head + .05, S)[:, None]
    ch = (ss(.35, .7, v) * ss(.5, .62, S))[:, None]
    c = GREEN * (1 - k) + GOLD * k
    c = c * (1 - .55 * hd) + GOLD * 1.05 * .55 * hd
    c = c * (1 - .4 * ch) + TEAL * 1.1 * .4 * ch
    q = ~red & ok
    V, F, U = blades(P[q], D[q], N[q], L[q], W[q], lift=f[q] * (1 - .8 * gar[q]), droop=.10, camber=.30, m=4, tip=2.6)
    G.add(V, F, U, shade(c[q], q.sum(), 4, 3, .35, 1.3))
    q = red
    cr = RED * (1 + .25 * (k[q] - .5)) * np.array([1, 1, 1])
    L2 = L[q] * 1.35
    V, F, U = blades(P[q], D[q], N[q], L2, W[q] * .9, lift=f[q] + .05, droop=.10, camber=.30, m=4, tip=1.7)
    R.add(V, F, U, shade(cr, q.sum(), 4, 4, .5, 1.15))
    return G, R


def crest(b, G, grow=1., head=.72, eyeoff=np.zeros(3)):
    r = np.random.default_rng(8)
    n = 4600
    S = r.uniform(head + .02, .985, n)
    A = np.clip(r.normal(size=n) * .55, -1.35, 1.35)
    P, N, T = b.surface(S, A)
    f = ss(head, head + .12, S) * ss(1.5, .5, np.abs(A))
    L = (.07 + .25 * f * (1 - .35 * ss(.93, .99, S))) * r.uniform(.7, 1.15, n) * grow
    L = L * ss(.12, .30, np.linalg.norm(P * (1, 1, 0) + np.abs(P) * (0, 0, 1) - EYE - eyeoff, axis=1)) + .004
    D = N * 1.0 + T * (.15 + .75 * ss(.86, .98, S))[:, None] - T * (.55 * ss(.86, .74, S))[:, None] + r.normal(size=(n, 3)) * .13
    D[:, 2] *= .72
    V, F, U = blades(P, D, np.cross(D, r.normal(size=(n, 3))), L, .0060 + .005 * r.random(n), lift=0., droop=.12 * r.normal(size=n), camber=0., m=3, tip=2., root=.7)
    k = r.random((n, 1))
    G.add(V, F, U, shade(GOLD * 1.15 * (1 - k) + GREEN * 1.3 * k, n, 3, 9, .35, 1.6))


def bristles(b, G, bp, grow=1.):
    """Short bristles hugging the base of the bill."""
    r = np.random.default_rng(31)
    n = 2200
    S = 1 - .16 * r.random(n) ** 1.2
    A = r.uniform(-np.pi, np.pi, n)
    P, N, T = b.surface(np.minimum(S, .992), A)
    P = P - N * .015
    D = norm(bp + np.array([.06, 0, 0]) - P) * .75 + N * (.55 * (1 - S) / .16)[:, None] + r.normal(size=(n, 3)) * .10
    e = np.linalg.norm(P * (1, 1, 0) + np.abs(P) * (0, 0, 1) - EYE - (bp - np.array([.45, 1.545, 0])), axis=1)
    q = e > .100
    V, F, U = blades(P[q], D[q], N[q], (r.uniform(.07, .16, n) * grow)[q], .008, lift=.05, droop=.1, camber=.2, m=3, tip=2., root=.8)
    k = r.random((n, 1))[q]
    G.add(V, F, U, shade(GREEN * 1.1 * (1 - k) + GOLD * k, q.sum(), 3, 32, .45, 1.35))


def lores(G, bp, grow=1., flow=(-.75, -.45)):
    """Small feathers between eye and bill."""
    r = np.random.default_rng(41)
    n = 3600
    for sg in (-1, 1):
        u, w = r.random(n), r.normal(size=n)
        a = np.array([.02, .02, .085 * sg]); e = np.array([-.10, .005, .285 * sg])
        P = bp + a * (1 - u)[:, None] + e * u[:, None] + np.stack([0 * w, w * .075, 0 * w], 1)
        P[:, 2] -= sg * np.abs(w) ** 2 * .012
        P[:, 2] += sg * .012
        q = np.linalg.norm(P * (1, 1, 0) + np.abs(P) * (0, 0, 1) - EYE - (bp - np.array([.45, 1.545, 0])), axis=1) > .088
        N = norm(np.stack([.75 + 0 * w, .25 * w, sg * .65 + 0 * w], 1))
        D = np.array([flow[0], 0, sg * .8]) + np.stack([0 * w, w * .55 + flow[1], 0 * w], 1) + r.normal(size=(n, 3)) * .15
        V, F, U = blades(P[q], D[q], N[q], (r.uniform(.06, .12, n) * grow)[q], .010, lift=.10, droop=.12, camber=.25, m=3, tip=2.2, root=.7)
        k = r.random((n, 1))[q]
        G.add(V, F, U, shade(GREEN * (1 - k) + GOLD * .9 * k, q.sum(), 3, 42, .4, 1.3))


def eyelids(G, off=np.zeros(3), grow=1.):
    """Tiny feathers radiating from the rim of each eye; they seat the eyeball in the head."""
    r = np.random.default_rng(51)
    n = 1100
    for sg in (-1, 1):
        a, q = r.uniform(0, 2 * np.pi, n), r.random(n)
        d = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        P = EYE * (1, 1, sg) + off + d * (REYE * (.90 + .30 * q))[:, None] + np.array([0, 0, sg]) * (REYE * (.26 - .50 * q))[:, None]
        N = norm(d * .45 + np.array([0, 0, sg]) + r.normal(size=(n, 3)) * .08)
        D = d - np.array([0, 0, sg]) * .55 + np.array([-.55, -.15, 0]) + r.normal(size=(n, 3)) * .16
        V, F, U = blades(P, D, N, r.uniform(.045, .085, n) * grow, .0085, lift=.10, droop=.18, camber=.2, m=3, tip=2.2, root=.8)
        k = r.random((n, 1))
        G.add(V, F, U, shade(GREEN * .8 * (1 - k) + GOLD * .8 * k, n, 3, 52, .22, 1.25))


def throat(G, bp, flow, ctr, rad, grow=1., seed=33):
    """Throat volume: an ellipsoid covered with short feathers."""
    r = np.random.default_rng(seed)
    n = 3400
    d = norm(r.normal(size=(n, 3)))
    d = d[d[:, 0] * .8 - d[:, 1] * .3 > -.35]
    n = len(d)
    c, rad = bp + np.asarray(ctr), np.asarray(rad, float)
    P = c + d * rad
    N = norm(d / rad)
    fl = np.asarray(flow, float) + np.stack([0 * d[:, 0], 0 * d[:, 0], d[:, 2] * .25], 1)
    V, F, U = blades(P, fl + N * .12, N, r.uniform(.13, .20, n) * grow, .042 * (.2 + .8 * grow), lift=.04, droop=.10, camber=.3, m=4, tip=2.6)
    k = r.random((n, 1))
    G.add(V, F, U, shade(GREEN * (1 - k) + (GOLD * .5 + TEAL * .5) * k, n, 4, 34, .35, 1.35))
    V, F = sphere((0, 0, 0), 1, 40, 28)
    G.add(c + V * rad * .90 * max(grow, .01), F, np.zeros((len(V), 2)), GREEN * .06)


def folded_wings(b, G, K, grow=1.):
    r = np.random.default_rng(12)
    for sg in (-1, 1):
        # black remiges
        n = 10
        t = np.linspace(0, 1, n)
        S = .50 - .10 * t
        A = np.full(n, sg * (1.02 + .0)) + sg * .30 * t
        P, N, T = b.surface(S, A)
        P = P + N * (.05 + .008 * np.arange(n)[:, None])
        D = -T + N * (-.10) + np.array([-.16, 0, 0]) - np.array([0, 0, sg * .10])
        V, F, U = blades(P, D, N, (1.45 + .25 * t) * grow, .10, lift=0., droop=.02, camber=.25, m=8, tip=3.5)
        K.add(V, F, U, shade(np.ones((n, 3)) * np.array([.016, .018, .020]), n, 8, 3, .8, 1.1, .05))
        # rounded green shoulder coverts
        n = 420
        S = r.uniform(.44, .70, n)
        A = sg * r.uniform(.45, 1.75, n)
        P, N, T = b.surface(S, A)
        P = P + N * .055
        D = -T + N * .03
        V, F, U = blades(P, D, N, r.uniform(.24, .34, n) * grow, r.uniform(.060, .085, n) * (.2 + .8 * grow), lift=.05, droop=.10, camber=.35, m=5, tip=3.)
        k = r.random((n, 1))
        G.add(V, F, U, shade(GREEN * (1 - k) + GOLD * k, n, 5, 14, .30, 1.35))
        # long lanceolate plumes draped over the wing
        n = 74
        t = r.uniform(0, 1, n)
        S = .60 - .17 * t + .015 * r.normal(size=n)
        A = sg * (.80 + 1.05 * r.uniform(0, 1, n))
        P, N, T = b.surface(S, A)
        P = P + N * (.085 + .04 * r.random((n, 1)))
        fw = (np.abs(A) - .8) / 1.05
        D = -T + N * .05 + np.array([1., 0, 0]) * (.10 + .30 * fw[:, None])
        L = (.62 + .42 * (1 - fw)) * r.uniform(.8, 1.12, n)
        V, F, U = blades(P, D, N, L * grow, .052 * r.uniform(.85, 1.2, n) * (.2 + .8 * grow), lift=.06, droop=.13, camber=.30, m=8, tip=1.5, root=.5, curl=sg * .05 * r.normal(size=n))
        k = r.random((n, 1))
        G.add(V, F, U, shade(GREEN * (1 - k) + TEAL * k, n, 8, 15, .40, 1.45))


def bill(H=lambda P: P):
    """Short, stout yellow bill: hooked upper mandible, slimmer lower one, dark gape line."""
    parts = []
    t = 1 - (1 - np.linspace(0, 1, 40)) ** 1.6
    a = np.linspace(0, 2 * np.pi, 33)[:-1]
    for up in (1, 0):
        x = .40 + (.47 if up else .40) * t
        top = 1.545 + (.082 * np.sqrt(np.clip(1 - t ** 2.6, 0, 1)) - .100 * t ** 2.6 if up else .006 - .108 * (t * .40 / .47) ** 3.2)
        bot = 1.545 + (-.012 - .108 * t ** 3.2 if up else -.004 - .066 * np.sqrt(np.clip(1 - t ** 2.2, 0, 1)) - .108 * (t * .40 / .47) ** 3.2)
        w = (.098 if up else .082) * np.clip(1 - t ** (1.9 if up else 1.7), 0, 1) ** .62 + .003
        c, h = (top + bot) / 2, np.maximum((top - bot) / 2, .003)
        ca, sa = np.cos(a), np.sin(a)
        ridge = np.sign(ca) * np.abs(ca) ** (.92 if up else 1)
        V = np.stack([np.repeat(x, 32), (c[:, None] + h[:, None] * ridge[None]).ravel(), (w[:, None] * np.sign(sa) * np.abs(sa) ** .9).ravel()], 1)
        V = np.concatenate([V, [[x[0], c[0], 0], [x[-1], c[-1], 0]]])
        i, k = np.meshgrid(np.arange(39), np.arange(32), indexing="ij")
        A, B = (i * 32 + k).ravel(), (i * 32 + (k + 1) % 32).ravel()
        k = np.arange(32)
        F = np.concatenate([np.stack([A, B, A + 32], 1), np.stack([B, B + 32, A + 32], 1), np.stack([np.full(32, 1280), (k + 1) % 32, k], 1), np.stack([np.full(32, 1281), 1248 + k, 1248 + (k + 1) % 32], 1)])
        C = np.array([.78, .47, .030]) * np.ones((len(V), 1))
        C = C * (1 - .40 * ss(.62, .48, V[:, 0])[:, None] * np.array([.35, .6, 1]))
        edge = np.r_[(np.exp(-((ridge + (1 if up else -1)) / .22) ** 2)[None] * np.ones((40, 1))).ravel(), 0, 0]
        C = C * (1 - .55 * edge[:, None])
        parts.append((V, F, C))
    V, F, C = join(parts)
    return H(V), F, C


EYE = np.array([.375, 1.555, .250])
REYE = .088


def tail_rest(kind='percha'):
    """Rest curves of the long tail coverts."""
    out = []
    y = np.linspace(0, 1, 26)
    spec = [(6.4, .13, .050), (6.0, -.12, -.045), (3.6, .20, .10), (3.3, -.21, -.10), (2.3, .10, .03), (2.1, -.12, -.03), (1.6, .24, .12), (1.5, -.24, -.12)]
    for L, z, dz in spec:
        x = -.80 - .30 * np.sqrt(y) - .10 * L * y ** 2 * .55
        out.append(np.stack([x, -1.38 - L * y * .985, z * (1 + 1.2 * y) + dz * L * y ** 1.5 * .8], 1))
    return out


def perch_bird(turn=0., tilt=0., grow=None, g2=1., g3=1., tails=None, wind=0., detail=0):
    """Every part of the perched_body bird, plus its body surface."""
    b, hc = perched_body()
    H = lambda P: head_warp(P, turn, tilt)
    G, R = plumage(b, grow, wind=wind)
    K = Acc()
    crest(b, G, g2)
    bristles(b, G, np.array([.45, 1.545, 0]), g2)
    lores(G, np.array([.45, 1.545, 0]), g2)
    eyelids(G, grow=g2)
    throat(G, np.array([.45, 1.545, 0]), (-.12, -1, 0), (-.135, -.36, 0), (.235, .46, .335), g2)
    folded_wings(b, G, K, g3)
    # tail: black central and white outer rectrices
    n = 10
    t = np.linspace(-1, 1, n)
    P = np.stack([np.full(n, -.66) - .03 * np.abs(t), np.full(n, -1.45), t * .14], 1)
    D = np.stack([np.full(n, -.24), np.full(n, -1.), t * .10], 1)
    N = np.tile([-1., .2, 0], (n, 1))
    V, F, U = blades(P, D, N, 1.75 * g3, .15, lift=0., droop=-.02, camber=.15, m=8, tip=5.)
    K.add(V, F, U, shade(np.ones((n, 3)) * .014, n, 8, 3, .8, 1.1, .05))
    P2 = P + np.array([.10, -.02, 0])
    Wt = Acc()
    V, F, U = blades(P2, D + np.array([.05, 0, 0]), N, np.linspace(1.35, 1.6, n) * g3, .14, lift=0., droop=-.02, camber=.15, m=8, tip=5.)
    Wt.add(V, F, U, np.array([.78, .77, .74]))
    T = Acc()
    for k, C in enumerate(tails if tails is not None else tail_rest()):
        C = C[0] + (C - C[0]) * max(g3, .02)
        V, F, U, Cc = streamer(C, (.21, .20, .19, .19, .20, .20, .18, .18)[k], (900, 850, 520, 480, 340, 320, 240, 240)[k], k, ref=(0, .12, 1))
        T.add(V, F, U, Cc)
    bV, bF = b.mesh()
    core = Obj(H(bV), bF, C=np.tile([.010, .075, .030], (len(bV), 1)))
    VB, FB, CB = bill(H)
    ey = []
    for s in (1, -1):
        e = EYE * (1, 1, s)
        V, F = sphere(H(e[None])[0], REYE, 64, 48)
        ey.append((V, F, (.006, .004, .003)))
    VE, FE, CE = join(ey)
    return dict(green=G.obj(H, detail), red=R.obj(H, detail), black=K.obj(H, detail), white=Wt.obj(H, detail), core=core,
                bill=Obj(VB, FB, C=CB), eyes=Obj(VE, FE, C=CE), train=T.obj()), b
