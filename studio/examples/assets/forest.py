"""Procedural cloud-forest kit. One unit is 10 cm, like the bird.

Every builder returns (V, F, uv, colours) ready for `scene.mesh`; plants are instanced."""
from .common import *

LEAF = np.array([.045, .150, .022])
YOUNG = np.array([.150, .260, .035])
OLD = np.array([.030, .085, .025])
MOSS = np.array([.115, .185, .022])


def _merge(parts):
    return G.join(parts)


def leaf(L=1., W=.22, nx=6, ny=14, tip=1.5, base=.55, fold=.35, droop=.35, wave=.04, heart=0., seed=0, col=LEAF, vary=.25):
    """A leaf blade along +Z with its upper side towards +Y. u runs -1..1 across, v 0..1 along."""
    r = np.random.default_rng(seed)
    u, v = np.meshgrid(np.linspace(-1, 1, nx + 1), np.linspace(0, 1, ny + 1))
    w = np.sin(np.pi * np.clip(v, 0, 1) ** base) ** .85 * (1 - v ** 3 * .25)
    w = np.where(v > .55, w * (1 - np.clip((v - .55) / .45, 0, 1) ** tip * .55), w) + .012
    z = v * L
    if heart > 0:
        w = np.sqrt(np.clip(1 - (2 * np.clip(v, 0, 1) ** .72 - 1) ** 2, 0, 1)) * (1 - .55 * v ** 1.5) * 1.25 + .004
        z = z - heart * L * np.abs(u) ** 1.2 * np.exp(-(v / .22) ** 2)
    x = u * w * W
    ph = r.uniform(0, 6.28, 3)
    y = fold * np.abs(x) - droop * L * v ** 2 + wave * L * np.sin(v * 9 + ph[0]) * u * w + .3 * wave * L * np.sin(v * 17 + ph[1]) * np.abs(u)
    V = np.stack([x + .06 * L * np.sin(v * 2.5 + ph[2]), y, z], -1).reshape(-1, 3)
    F = grid(nx + 1, ny + 1)[:, ::-1]
    uv = np.stack([u, v], -1).reshape(-1, 2)[F].reshape(-1, 2)
    c = np.asarray(col) * (1 + vary * (r.random() - .5) * 2)
    C = c * (.80 + .35 * v.reshape(-1, 1)) * (1 + .5 * np.exp(-(u.reshape(-1, 1) / .07) ** 2))
    return V, F, uv, np.clip(C, 0, 1)


def place(part, R, t, s=1.):
    return (part[0] * s @ np.asarray(R).T + t,) + tuple(part[1:])


def basis(z, up=(0, 1, 0)):
    """Rotation whose third column is z and whose second column is as close to `up` as possible."""
    z = norm(z)
    x = np.cross(up, z)
    x = norm(x) if np.linalg.norm(x) > 1e-4 else np.array([1., 0, 0])
    return np.stack([x, np.cross(z, x), z], 1)


def stem(P, r, col, sides=7):
    V, F, uv = G.tube(P, r, sides)
    return V, F, uv, np.broadcast_to(np.asarray(col, float), V.shape)


def twig(seed=0, n=13, L=6., size=1.25, col=LEAF, lod=1):
    """Alternate leaves on an arching shoot along +Z."""
    r = np.random.default_rng(seed)
    t = np.linspace(0, 1, 16)
    P = np.stack([.10 * L * np.sin(t * 2.4 + r.uniform(0, 6)) * t, .16 * L * t - .30 * L * t ** 2, L * t], 1)
    cs = CubicSpline(t, P)
    o = [stem(P[::4] if lod < 1 else P, np.linspace(.055, .014, 4 if lod < 1 else 16), (.07, .06, .03), 3 if lod < 1 else 7)]
    for k in range(n):
        a = .10 + .90 * k / (n - 1)
        p, d = cs(a), norm(cs(a, 1))
        sd = 1 if k % 2 else -1
        side = norm(np.cross(d, [0, 1, 0]))
        z = d * r.uniform(.35, .7) + side * sd * (1 if k < n - 1 else .1) + np.array([0, r.uniform(-.25, .25), 0])
        s = size * r.uniform(.75, 1.2) * (1 - .35 * a)
        c = col * (1 - a) + (col * .5 + YOUNG * .5) * a
        lf = leaf(1.35, .30, 2 if lod < 1 else 4, 4 if lod < 1 else 9, seed=seed * 97 + k, col=c, droop=r.uniform(.15, .5))
        o.append(place(lf, basis(z, (0, 1, r.uniform(-.3, .3))), p + norm(z) * .12, s))
    return _merge(o)


def cluster(seed=0, n=7, **k):
    """Leafy mass used for canopy and mid-ground."""
    r = np.random.default_rng(seed)
    o = []
    for i in range(n):
        d = norm(r.normal(size=3) * (1, .55, 1) + (0, .15, 0))
        o.append(place(twig(seed * 31 + i, **k), basis(d), d * .3, r.uniform(.8, 1.15)))
    return _merge(o)


def frond(seed=0, L=8., pairs=30, col=LEAF, lod=1):
    """Fern frond along +Z with lobed pinnae."""
    r = np.random.default_rng(seed)
    t = np.linspace(0, 1, 24)
    P = np.stack([.05 * L * np.sin(t * 3 + seed), L * (.55 * t - .62 * t ** 2), L * t * (1 - .12 * t)], 1)
    cs = CubicSpline(t, P)
    k = 6 if lod < 1 else 1
    o = [stem(P[::k], np.linspace(.060, .010, len(P[::k])), (.10, .075, .03), 3 if lod < 1 else 6)]
    nx, ny = (2, 5) if lod < 1 else (3, 17)
    u, v = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(0, 1, ny))
    F = grid(nx, ny)[:, ::-1]
    uv = np.stack([u, v], -1).reshape(-1, 2)[F].reshape(-1, 2)
    for k in range(pairs):
        a = .12 + .87 * (k / (pairs - 1)) ** .92
        ln = L * .235 * np.sin(np.pi * (a * .94 + .06) ** .75) ** .8 + .04
        p, d = cs(a), norm(cs(a, 1))
        side = norm(np.cross(d, [0, 1, 0]))
        up = np.cross(side, d)
        for sg in (-1, 1):
            z = norm(side * sg + d * (.28 + .5 * a) + up * r.uniform(-.12, .12))
            w = ln * .115 * np.sqrt(np.clip(1 - v ** 2.4, 0, 1)) * (.62 + .38 * np.abs(np.sin(v * np.pi * 7.5))) + .002
            V = np.stack([u * w, -.22 * ln * v ** 2 - .15 * np.abs(u) * w, v * ln], -1).reshape(-1, 3)
            c = (col * (1 - a) + YOUNG * .8 * a) * r.uniform(.85, 1.15)
            o.append((V @ basis(z, up).T + p, F, uv, c * (.85 + .3 * v.reshape(-1, 1))))
    return _merge(o)


def fern(seed=0, n=11, L=8., col=LEAF, lod=1):
    r = np.random.default_rng(seed)
    f = [frond(seed * 7 + k, L, col=col, lod=lod) for k in range(3)]
    o = []
    for i in range(n):
        a = i / n * 2 * np.pi + r.uniform(-.2, .2)
        e = r.uniform(.15, .75)
        z = np.array([np.cos(a) * np.cos(e), np.sin(e), np.sin(a) * np.cos(e)])
        o.append(place(f[i % 3], basis(z), z * .1, r.uniform(.7, 1.1)))
    return _merge(o)


def bromeliad(seed=0, n=30, L=4.2, lod=1):
    r = np.random.default_rng(seed)
    o = []
    for i in range(n):
        q = i / n
        a = i * 2.39996
        e = .25 + 1.05 * q
        z = np.array([np.cos(a) * np.cos(e), np.sin(e), np.sin(a) * np.cos(e)])
        c = np.array([.070, .170, .030]) * (1 - q) + np.array([.42, .055, .022]) * q ** 1.6 + np.array([.03, .02, 0])
        o.append(place(leaf(L * (1 - .45 * q) * r.uniform(.85, 1.1), .24, 2 if lod < 1 else 4, 6 if lod < 1 else 16, base=.32, fold=.7, droop=r.uniform(.35, .75) * (1 - .5 * q), wave=.012, seed=seed * 50 + i, col=c, vary=.15), basis(z), z * .05))
    return _merge(o)


def aroid(seed=0, n=8, size=4.2, lod=1):
    """Heart-shaped understory leaves on long petioles."""
    r = np.random.default_rng(seed)
    o = []
    for i in range(n):
        a = i / n * 6.283 + r.uniform(-.3, .3)
        H, R = r.uniform(4, 9), r.uniform(1.5, 4.5)
        t = np.linspace(0, 1, 14)[:, None]
        e = np.array([np.cos(a) * R, H, np.sin(a) * R])
        P = np.array([0, H * .8, 0]) * 2 * t * (1 - t) + e * t ** 2
        o.append(stem(P, np.linspace(.11, .055, 14), (.06, .12, .03)))
        z = np.array([np.cos(a), -.75, np.sin(a)])
        o.append(place(leaf(size, 1.55, 6 if lod < 1 else 12, 8 if lod < 1 else 20, heart=.30, fold=.12, droop=.12, wave=.035, seed=seed * 20 + i, col=OLD * 1.35), basis(z, (np.cos(a), 1, np.sin(a))), e, r.uniform(.7, 1.15)))
    return _merge(o)


def tuft(seed=0, n=34, L=.17, col=MOSS):
    """A tiny cushion of moss (+Y up), a few centimetres wide."""
    from .bird import blades
    r = np.random.default_rng(seed)
    R = .15 * np.sqrt(r.random(n))
    a = r.uniform(0, 6.283, n)
    P = np.stack([R * np.cos(a), 0 * R - .02, R * np.sin(a)], 1)
    D = P * 3.2 + np.array([0, 1, 0]) + r.normal(size=(n, 3)) * .30
    V, F, uv = blades(P, D, r.normal(size=(n, 3)), L * r.uniform(.5, 1.2, n), .0085, lift=0., droop=.3 * r.normal(size=n), camber=0., m=2, tip=2., root=.8)
    k = r.random((n, 1))
    c = np.repeat(col * (1 - k) + np.array([.26, .30, .045]) * k, 9, 0) * np.tile(np.repeat(np.linspace(.35, 1.3, 3), 3), n)[:, None]
    return V, F, uv[F].reshape(-1, 2), c


def bark(P, r, seed=0, sides=160, rough=1., moss=.5):
    """Trunk or limb: displaced tube with moss and lichen in the vertex colours."""
    V, F, uv = G.tube(P, r, sides, cap=False)
    m = len(P)
    X = V.reshape(m, sides + 1, 3)
    ang = np.linspace(0, 2 * np.pi, sides + 1)
    ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    r = np.broadcast_to(r, m)
    A, S = np.meshgrid(ang, ln)
    R = r[:, None]
    ca, sa = np.cos(A), np.sin(A)
    n1 = G.fbm2(ca * 3 + S * .06 + seed, sa * 3 - S * .05, 4, seed)
    rid = 1 - np.abs(2 * G.fbm2(ca * 7 + S * .10 / np.mean(r), sa * 7 + S * .23 / np.mean(r) + seed, 5, seed + 9) - 1)
    # keep the seam closed: the noise is evaluated on a circle
    h = R * (.26 * (n1 - .5) + .11 * (rid - .6)) * rough
    N = vnormals(V, F).reshape(X.shape)
    N[:, 0] = N[:, -1] = norm(N[:, 0] + N[:, -1])
    X = X + N * h[..., None]
    X[:, -1] = X[:, 0]
    V = X.reshape(-1, 3)
    N = vnormals(V, F)
    w = np.clip((.55 + .45 * N[:, 1]) * .6 + 1.5 * (G.fbm3(V * np.array([.45, .22, .45]) / max(np.mean(r), .3) * 1.5, 5, seed + 3) - .5) + (moss - .5), 0, 1)
    w = ss(.22, .62, w)[:, None]
    c = np.array([.085, .062, .044]) * (.45 + 1.0 * rid.reshape(-1, 1))
    li = ss(.60, .70, G.fbm3(V * 1.6 / max(np.mean(r), .3), 4, seed + 5))[:, None] * .6
    c = c * (1 - li) + np.array([.26, .29, .22]) * li
    c = c * (1 - w) + MOSS * .75 * (.6 + .7 * rid.reshape(-1, 1)) * w
    return (V, F, uv, np.clip(c, .004, .9)), w[:, 0]


def liana(P, seed=0, r=.16):
    (V, F, uv, C), _ = bark(P, r, seed, 14, 1.4, .7)
    return V, F, uv, C


def perch(seed=0, z=(-26, 26), r=.30):
    """The mossy limb under the bird, passing through the origin of the perched pose."""
    t = np.linspace(z[0], z[1], 900)
    P = np.stack([.19 * np.sin(t * .30) - .18 + .0009 * t * t, -1.64 + .10 * np.sin(t * .67 + 1) - .013 * t - .0011 * t * t, t], 1)
    return bark(P, r * (1 + .012 * np.abs(t)) * (1 + .12 * np.sin(t * 1.7) + .07 * np.sin(t * 4.1)), seed, 72, .9, .62)


def cloud_forest(s, view=(0, 0, -1), seed=0, trunks=70, canopy=2600, mid=900, near=True, clear=30., gap=None, lod=0, baked=True, epiphytes=170., rim=True, avoid=None):
    """Fill the scene around the origin. `view` is the direction the camera looks in; the corridor in
    front of it stays open for `clear` units. gap(p) -> keep mask lets a shot open light wells."""
    r = np.random.default_rng(seed)
    M = materials(s)
    v = norm(np.asarray(view, float) * (1, 0, 1))
    sd = np.array([-v[2], 0, v[0]])
    mesh = lambda a: s.mesh(*a)
    CL, FE, BR, AR, TU = [cluster(k, lod=lod) for k in range(4)], [fern(k, lod=lod) for k in range(3)], [bromeliad(k, lod=lod) for k in range(2)], [aroid(k, lod=lod) for k in range(3)], [tuft(k) for k in range(4)]
    kind = {**{id(m): "leaf" for m in CL}, **{id(m): "fern" for m in FE}, **{id(m): "big" for m in BR + AR}, **{id(m): "moss" for m in TU}}
    part = {id(m): m for m in CL + FE + BR + AR + TU}
    tm = []
    for k in range(4):
        t = np.linspace(0, 1, 620)
        P = np.stack([6 * np.sin(t * 5 + k) + 1.5 * np.sin(t * 17 + k), t * 460 - 230, 6 * np.cos(t * 4 + 2 * k) - 6 * np.cos(2 * k)], 1)
        tm.append(bark(P, 3.4 * (1.25 - .5 * t) * (1 + .06 * np.sin(t * 60 + k)), k + 1, 96, 1., .55))
    TM = [mesh(a[0]) for a in tm]
    # trunks: jittered polar grid, open corridor towards the camera
    pos = []
    while len(pos) < trunks:
        d, a = 34 + 300 * r.random() ** .8, r.uniform(-1.25, 1.25)
        p = (v * np.cos(a) + sd * np.sin(a)) * d
        lat = abs(p @ sd)
        if (d < 80 and lat < 9) or any(np.linalg.norm(p - q) < 9 + d * .04 for q in pos):
            continue
        if avoid is not None and avoid(p[None])[0]:
            continue
        pos.append(p)
    pos = np.array(pos)
    k = r.integers(0, 4, trunks)
    sc = r.uniform(.35, 1.25, trunks)
    tilt = np.c_[r.normal(size=trunks) * .05, np.ones(trunks), r.normal(size=trunks) * .05]
    TX = G.frames(pos, tilt, r.uniform(0, 6.28, trunks), np.c_[sc, np.ones(trunks), sc])
    for j in range(4):
        if (k == j).any():
            s.add(TM[j], M["bark"], TX[k == j])
    # epiphytes on every trunk, moss only where it can be resolved
    bag = {}
    put = lambda m, X: bag.setdefault(id(m), []).append(X)
    for i in range(trunks):
        (V, F, _, _), w = tm[k[i]]
        d = np.linalg.norm(pos[i])
        if d > epiphytes:
            continue
        q = (np.abs(V[F[:, 0], 1]) < 90)
        ww = np.where(np.abs(V[:, 1]) < 85, .15 + w, 0)
        n = int(np.clip(26 * sc[i] + 6, 8, 40))
        for lst, c, siz in ((FE, n, (.45, 1.1)), (BR, n // 2, (.6, 1.3)), (AR, n // 3, (.5, 1.0)), (CL, n, (.5, 1.2))):
            X = on_surface(V, F, ww, max(c, 2), int(r.integers(1 << 30)), siz, bend=.55)
            g = r.integers(0, len(lst), len(X))
            for j in range(len(lst)):
                if (g == j).any():
                    Y = TX[i] @ X[g == j]
                    Y[:, :3, :3] = Y[:, :3, :3] / np.linalg.norm(Y[:, :3, :3], axis=1, keepdims=True) * np.linalg.norm(X[g == j][:, :3, :3], axis=1, keepdims=True)
                    put(lst[j], Y)
        if near and d < 75:
            wn = np.where(np.abs(V[:, 1]) < 45, w ** 2, 0)
            X = on_surface(V, F, wn, 14000, int(r.integers(1 << 30)), (1.2, 2.6))
            Y = TX[i] @ X
            g = r.integers(0, 4, len(X))
            for j in range(4):
                put(TU[j], Y[g == j])
    def cloud(n, lo, hi, y, size, amax=1.5):
        d, a = lo + (hi - lo) * r.random(n) ** .75, r.uniform(-amax, amax, n)
        p = (v[None] * np.cos(a)[:, None] + sd[None] * np.sin(a)[:, None]) * d[:, None]
        p[:, 1] = r.uniform(*y, n)
        # clump the foliage so that light finds its way through
        p = p[G.fbm3(p * .035, 3, seed + 40) > .44]
        if gap is not None:
            p = p[gap(p)]
        if avoid is not None:
            p = p[~avoid(p)]
        g = r.integers(0, 4, len(p))
        X = G.frames(p, np.array([0, 1, 0]) + r.normal(size=(len(p), 3)) * .35, r.uniform(0, 6.28, len(p)), r.uniform(*size, len(p)))
        for j in range(4):
            put(CL[j], X[g == j])
    cloud(int(canopy * 2.0), 12, 320, (48, 135), (1.6, 3.4), 3.14)
    cloud(int(mid * 2.0), clear, 260, (-95, 42), (.9, 2.0))
    # hanging lianas
    for j in range(22):
        a, d = r.uniform(-1.1, 1.1), r.uniform(26, 130)
        p = (v * np.cos(a) + sd * np.sin(a)) * d
        if (d < 60 and abs(p @ sd) < 7) or (avoid is not None and avoid(p[None])[0]):
            continue
        y = np.linspace(110, r.uniform(-90, -10), 160)
        s.add(mesh(liana(np.stack([p[0] + 2.5 * np.sin(y * .05 + j) + .4 * np.sin(y * .4), y, p[2] + 2.5 * np.cos(y * .043 + j)], 1), j, r.uniform(.12, .4))), M["bark"])
    done = {}
    for m, X in bag.items():
        X = np.concatenate(X)
        t = np.clip(r.normal(1, .16, (len(X), 1)) * (1 + r.normal(size=(len(X), 3)) * .06), .5, 1.6)
        if baked:
            done.setdefault(kind[m], []).append(G.bake(part[m], X, t))
        else:
            s.add(mesh(part[m]), M[kind[m]], X, tint=t)
    for m, a in done.items():
        s.add(mesh(G.join(a)), M[m])
    if rim:
        # the far side of the valley closes the horizon
        a, y = np.meshgrid(np.linspace(0, 2 * np.pi, 241), np.linspace(-260, 150, 60))
        n = G.fbm3(np.stack([np.cos(a.ravel()) * 9, y.ravel() * .03, np.sin(a.ravel()) * 9], 1), 5, seed).reshape(a.shape)
        n[:, -1] = n[:, 0]
        R = 430 + 90 * (n - .5) - .25 * y
        y = y * (1 + .5 * (n - .5))
        F = grid(241, 60)
        s.add(s.mesh(np.stack([R * np.cos(a), y, R * np.sin(a)], -1).reshape(-1, 3), F, None, np.array([.030, .055, .020]) * (.5 + n.reshape(-1, 1))), M["far"])
    return M, dict(fern=FE, brom=BR, aroid=AR, tuft=TU, cluster=CL)


def canopy_mask(s, sun, height=150., radius=330., cell=2.4, cover=.75, seed=0, wells=()):
    """Unseen upper canopy: a sheet with irregular holes that carves the sunlight into shafts.

    wells: [(point, radius)] keeps a shaft open through each point."""
    n = int(2 * radius / cell)
    x = np.linspace(-radius, radius, n + 1)
    X, Z = np.meshgrid(x, x)
    F = grid(n + 1, n + 1)
    P = np.stack([X, 0 * X + height, Z], -1).reshape(-1, 3)
    c = P[F].mean(1)
    k = G.fbm3(c * np.array([.045, 1, .045]), 4, seed)
    on = k < np.quantile(k, cover)
    for p, rad in wells:
        h = np.asarray(p, float) + np.asarray(sun) * (height - p[1]) / sun[1]
        on &= np.linalg.norm((c - h)[:, [0, 2]], axis=1) > rad
    return s.add(s.mesh(P, F[on]), s.material(base=.03, rough=1., spec=0.), camera=False)


def moss_on(limb, w, n=20000, size=(.5, 1.3), seed=0):
    """Tufts baked onto a limb, thicker on its upper side."""
    V, F = limb[0], limb[1]
    k = (w * (.4 + .6 * ss(-.2, .5, vnormals(V, F)[:, 1]))) ** 2
    r = np.random.default_rng(seed)
    X = [on_surface(V, F, k, n // 4, seed + j, size) for j in range(4)]
    return G.join([G.bake(tuft(j), x, np.clip(r.normal(1, .15, (len(x), 1)), .5, 1.6) * np.ones(3)) for j, x in enumerate(X)])


def on_surface(V, F, w, n, seed=0, size=(.7, 1.3), lift=0., bend=0.):
    """Instance matrices standing on a mesh, denser where the per-vertex weight w is high."""
    r = np.random.default_rng(seed)
    p, N, k, _ = G.scatter_on(V, F, n, seed, weight=w[F].mean(1) + 1e-6)
    N = norm(N + np.array([0, bend, 0]) + r.normal(size=N.shape) * .18)
    return G.frames(p + N * lift, N, r.uniform(0, 6.283, n), r.uniform(*size, n))


def materials(s):
    """Shared materials for a scene."""
    return dict(
        far=s.material(vcol=True, rough=1., spec=0.),
        leaf=s.material(vcol=True, rough=.38, spec=1., thin=.42, thin_col=(1.35, 1.15, .45), bump="leaf", bump_strength=.012, bump_freq=42.),
        big=s.material(vcol=True, rough=.30, spec=1., thin=.35, thin_col=(1.4, 1.2, .45), bump="leaf", bump_strength=.05, bump_freq=60.),
        fern=s.material(vcol=True, rough=.45, spec=.8, thin=.45, thin_col=(1.35, 1.15, .45)),
        moss=s.material(vcol=True, rough=.8, spec=.4, thin=.45, thin_col=(1.3, 1.15, .5), sheen=.25, sheen_col=(.6, .8, .2)),
        bark=s.material(vcol=True, rough=.85, spec=.6, bump="bark", bump_strength=.035, bump_freq=2.6, grime=.35, grime_freq=.8))
