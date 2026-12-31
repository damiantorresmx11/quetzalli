"""Skeletal flight: shoulder, elbow, wrist, keel, neck and pygostyle.

Feathers are anchored to the bone they grow from. The wing extends on the downstroke and folds on
the upstroke."""
from .common import *
from .bird import *

SHOULDER = np.array([.60, .27, .33])                 # shoulder
SEGMENTS = np.array([.66, .84, .60])                  # humerus, ulna, hand
JOINTS = np.array([0, .30, .70, 1.])                # joint positions along the arm
DOWN = .54                                      # share of the cycle spent on the downstroke
OFF = np.array([1.16, -1.36, 0.])
rad = np.radians


def phase(p):
    """Uniform phase to anatomical phase u: 0 is up, .5 is down."""
    p = p % 1.
    return np.where(p < DOWN, p / DOWN * .5, .5 + (p - DOWN) / (1 - DOWN) * .5)


def stroke(p, g=0.):
    """Wing angles at phase p. g blends from flapping (0) to gliding (1)."""
    u = float(phase(p))
    c = lambda d: np.cos(2 * np.pi * (u - d))
    el = np.array([14 + 44 * c(0), 13 + 47 * c(.035), 11 + 52 * c(.075)])          # elevation of each segment
    b = np.clip((u - .47) / .50, 0, 1)
    fold = np.sin(np.pi * b ** .85) ** 1.5                                         # upstroke fold
    tw = -np.sin(2 * np.pi * u) * np.array([5, 11, 19]) + np.sin(np.pi * b) * np.array([4, 9, 14])
    pr = 3 - 15 * c(0)                                                              # protraction on the downstroke
    load = np.clip(np.sin(2 * np.pi * u), -.35, 1)                                 # lift
    G = dict(el=np.array([9., 7, 3]), fold=.05, tw=np.array([2., 1, -2]), pr=4., load=.42)
    m = lambda a, k: a * (1 - g) + G[k] * g
    return dict(el=m(el, 'el'), fold=m(fold, 'fold'), tw=m(tw, 'tw'), pr=m(pr, 'pr'), load=m(load, 'load'), u=u)


def frame(el, tw, pr, sg):
    e, t, p = rad(el), rad(tw), rad(pr)
    o = norm(np.array([np.sin(p), np.sin(e), sg * np.cos(e) * np.cos(p)]))
    F = norm(np.array([1., 0, 0]) - o * o[0])
    n = np.cross(o, F) * sg                       # dorsal
    n = n * np.sign(n[1] * np.cos(e) + 1e-9) if abs(el) < 80 else n
    return o, F * np.cos(t) + n * np.sin(t), n * np.cos(t) - F * np.sin(t)


def wing_joints(c, sg):
    """Forward kinematics: joints and local frames."""
    k = c['fold']
    th = [rad(-22 - 46 * k), rad(20 + 34 * k), rad(-9 - 66 * k)]
    J = [SHOULDER * (1, 1, sg)]
    M = []
    for i in range(3):
        o, F, n = frame(c['el'][i], c['tw'][i], c['pr'] * (1, .8, .6)[i], sg)
        M.append((o, F, n))
        J.append(J[-1] + SEGMENTS[i] * (o * np.cos(th[i]) + F * np.sin(th[i])))
    return np.array(J), M, th


def wing_field(J, M):
    """Continuous position and frame along the arm, q in 0..1."""
    s = np.linspace(0, 1, 61)
    P = np.stack([np.interp(s, JOINTS, J[:, a]) for a in range(3)], 1)
    from scipy.ndimage import gaussian_filter1d
    Ps = gaussian_filter1d(P, 2.6, axis=0, mode='nearest')
    w = np.minimum(np.minimum(s, 1 - s) * 12, 1)[:, None]
    P = P * (1 - w) + Ps * w
    ce = np.array([.13, .50, .86])
    fr = [np.stack([np.interp(s, ce, [m[k][a] for m in M]) for a in range(3)], 1) for k in range(3)]
    f = lambda A: (lambda q: np.stack([np.interp(q, s, A[:, a]) for a in range(3)], 1))
    return f(P), lambda q: tuple(norm(f(A)(q)) for A in fr)


def flight_body():
    return Body([(-1.60, .06, 0), (-1.05, -.02, 0), (-.35, -.10, 0), (.40, -.04, 0), (.95, .10, 0), (1.38, .20, 0), (1.72, .15, 0)],
                  [.13, .32, .50, .53, .42, .41, .06], [.15, .35, .53, .55, .42, .41, .06], (0, 1, 0))


_cache = {}


def torso():
    """Contour plumage of the flight pose, built once."""
    if not _cache:
        b = flight_body()
        G, R = plumage(b, eyeoff=OFF)
        crest(b, G, .72, eyeoff=OFF)
        bp = np.array([.45, 1.545, 0]) + OFF
        bristles(b, G, bp)
        lores(G, bp)
        eyelids(G, OFF)
        throat(G, bp, (-1, -.30, 0), (-.22, -.20, 0), (.42, .22, .32))
        # tucked legs
        L = []
        for z in (-.17, .17):
            for d in (-.05, 0, .05):
                t = np.linspace(0, 1, 7)[:, None]
                L.append((*tube(np.array([-.55, -.58, z]) + t * np.array([-.42, .05, d]) + np.array([0, -.05, 0]) * np.sin(t * 3.1), np.linspace(.030, .012, 7), 8), (.12, .10, .08)))
        _cache.update(b=b, G=G, R=R, legs=join(L))
    return _cache


def remex_color(c, n, m):
    """Remex colour with a paler rachis."""
    C = shade(c, n, m, 4, .9, 1.1, .05).reshape(n, m + 1, 3, 3)
    C[:, :, 1] = C[:, :, 1] * 2.1 + .006
    return C.reshape(-1, 3)


NP, NS, NT = 10, 11, 5
LP = np.array([1.10, 1.18, 1.27, 1.36, 1.44, 1.50, 1.50, 1.42, 1.24, .92])


def wing_feathers(J, M, th, c, sg, G, K, raq=None):
    pos, fr = wing_field(J, M)
    r = np.random.default_rng(77)                    # same seed for both wings and every frame
    k, load = c['fold'], c['load']
    thm = th[2]
    def ang(q):
        """In-plane angle of a feather from where it is inserted."""
        t = np.clip((q - .70) / .30, 0, 1)
        base = rad(-93) + rad(9) * np.clip(q / .70, 0, 1)
        return base * (1 - t ** 1.15) + (thm - rad(7)) * t ** 1.15
    def dirs(q, a):
        o, F, n = fr(q)
        return o * np.cos(a)[:, None] + F * np.sin(a)[:, None], n
    flex = -(.19 * max(load, 0) + .10 * min(load, 0))   # load bends the tips upwards
    # remiges: tertials, secondaries, primaries
    q = np.r_[np.linspace(.03, .27, NT), np.linspace(.32, .69, NS), np.linspace(.725, .995, NP)]
    L = np.r_[np.linspace(.80, .96, NT), np.linspace(.99, 1.06, NS), LP]
    n = len(q)
    D, N = dirs(q, ang(q))
    prim = np.r_[np.zeros(NT + NS), np.linspace(.35, 1, NP)]
    P = pos(q) - N * (.012 + .0035 * np.arange(n))[:, None]
    Wd = np.r_[np.full(NT, .135), np.full(NS, .135), np.linspace(.130, .098, NP)]
    V, F, U = blades(P, D, N, L, Wd, lift=.0, droop=flex * (.35 + 1.0 * prim), camber=.16, m=12, tip=4.2, root=.35, curl=-sg * (.05 + .05 * prim) * np.ones(n))
    K.add(V, F, U, remex_color(np.ones((n, 3)) * np.array([.015, .017, .019]), n, 12))
    if raq is not None:
        t = np.linspace(0, 1, 9)
        for i in range(n):
            C = P[i] + D[i] * (L[i] * t)[:, None] + N[i] * (-L[i] * flex * (.35 + prim[i]) * t ** 2)[:, None]
            raq.append(C)
    # coverts: dorsal and ventral rows
    rows = ((.60, .100, .030, .080), (.44, .080, .052, .065), (.31, .062, .070, .040), (.22, .050, .082, .010), (.17, .044, .088, -.035))
    for side in (1, -1):
        for j, (lc, wc, h, bk) in enumerate(rows if side > 0 else rows[:4]):
            m2 = 40 + 8 * j
            q = np.clip(np.linspace(.0, .99, m2) + r.normal(size=m2) * .008, 0, 1)
            a = ang(q)
            a = a * (1 - .10 * j) + thm * .10 * j * (q > .7) + rad(-90) * .10 * j * (q <= .7)
            D, N = dirs(q, a + r.normal(size=m2) * .04)
            o, Fw, _ = fr(q)
            P = pos(q) - Fw * bk + N * (side * h * (1 if side > 0 else .75) * np.interp(q, [0, .8, 1], [1, .9, .45]))[:, None]
            Lq = lc * np.interp(q, [0, .5, .75, 1], [1.25, 1.12, .95, .70]) * r.uniform(.9, 1.1, m2)
            V, F, U = blades(P, D, N * side, Lq, wc, lift=.03, droop=.05, camber=.24, m=6, tip=2.6)
            if side > 0:
                x = r.random((m2, 1))
                G.add(V, F, U, shade(GREEN * (1 - x) + (GOLD if j > 2 else TEAL) * x, m2, 6, 40 + j, .38, 1.4))
            else:
                K.add(V, F, U, shade(np.ones((m2, 3)) * np.array([.040, .043, .045]), m2, 6, 50 + j, .8, 1.25))
    # propatagium: the taut leading edge between shoulder and wrist
    q = np.linspace(0, 1, 25)
    A = J[0] * (1 - q[:, None]) + J[2] * q[:, None]
    qa = q * .70
    o, Fw, N = fr(qa)
    B = pos(qa)
    front = np.maximum(np.sum((A - B) * Fw, 1), 0)[:, None] * Fw + B + Fw * .045
    back = B - Fw * .20
    m3 = 520
    u, v = r.random(m3), r.random(m3)
    ix = lambda X: np.stack([np.interp(u, q, X[:, a]) for a in range(3)], 1)
    P = ix(front) * (1 - v[:, None]) + ix(back) * v[:, None]
    Nn = norm(ix(N))
    D = -norm(ix(Fw)) + norm(ix(o)) * .15 + r.normal(size=(m3, 3)) * .06
    for side in (1, -1):
        V, F, U = blades(P + Nn * side * (.045 + .03 * np.sin(np.pi * np.clip(v, 0, 1)))[:, None], D, Nn * side, r.uniform(.13, .22, m3), .040, lift=.05, droop=.10, camber=.3, m=4, tip=2.6)
        if side > 0:
            x = r.random((m3, 1))
            G.add(V, F, U, shade(GREEN * (1 - x) + GOLD * x, m3, 4, 61, .4, 1.35))
        else:
            K.add(V, F, U, shade(np.ones((m3, 3)) * np.array([.045, .048, .046]), m3, 4, 62, .8, 1.2))
    S = np.concatenate([front, back])
    Fm = np.concatenate([grid(25, 2)])
    K.add(S, Fm, np.zeros((50, 2)), np.array([.02, .03, .022]))
    # alula
    D, N = dirs(np.array([.71, .73, .75]), np.array([thm + rad(4), thm - rad(3), thm - rad(10)]))
    P = pos(np.array([.71, .73, .75])) + fr(np.array([.71, .73, .75]))[1] * .05 + N * .03
    V, F, U = blades(P, D, N, np.array([.42, .38, .33]), .045, lift=.06, droop=.05, camber=.2, m=6, tip=3.)
    K.add(V, F, U, remex_color(np.ones((3, 3)) * .017, 3, 6))
    # long scapulars cover the joint with the body
    m4 = 90
    q = r.uniform(-.05, .24, m4)
    o, Fw, N = fr(np.clip(q, 0, 1))
    P = pos(np.clip(q, 0, 1)) + np.array([0, 0, -sg * .10]) * r.random((m4, 1)) + N * (.09 + .05 * r.random((m4, 1))) + np.array([.10, 0, 0]) * r.uniform(-.6, 1, (m4, 1))
    D = np.array([-1., -.02, sg * .10]) + r.normal(size=(m4, 3)) * .06 + o * .10
    V, F, U = blades(P, D, N, r.uniform(.45, .92, m4), .060, lift=.06, droop=.09, camber=.3, m=7, tip=1.8)
    x = r.random((m4, 1))
    G.add(V, F, U, shade(GREEN * (1 - x) + TEAL * x, m4, 7, 63, .4, 1.45))


# ---- flight ----
class Flight:
    """Timing in frames at 30 fps: flapping bouts, glides, banking and pitching."""
    def __init__(v, n, f=2.35, glides=(), bank=lambda t: 0., f0=0.):
        v.n = n
        T = np.arange(-120, n * 8 + 120) / 8.
        g = np.zeros(len(T))
        for a, b in glides:
            g = np.maximum(g, ss(a, a + 9, T) * ss(b, b - 7, T))
        v.T, v.g = T, g
        fr = f * (1 - .93 * g) * (1 + .10 * np.sin(T * .045))
        v.p = np.cumsum(fr) / 8 / 30
        v.p += f0 - np.interp(0, T, v.p)
        v.al = bank

    def at(v, t):
        p, g = np.interp(t, v.T, v.p), np.interp(t, v.T, v.g)
        c = stroke(p, g)
        u = c['u']
        A = 1 - g
        y = -.15 * A * np.cos(2 * np.pi * (u - .10)) - .16 * g
        pit = A * 3.2 * np.sin(2 * np.pi * (u - .02)) + 3.0 - 4.5 * g        # body pitch
        return c, dict(y=y, pit=pit, rol=v.al(t), g=g, p=p, u=u)

    def tail_root(v, t):
        """World position and direction of the tail base."""
        c, e = v.at(t)
        R = body_matrix(e)
        return R @ np.array([-1.50, .09, 0]) + (0, e['y'], 0), R @ np.array([-1., .02 + .05 * np.sin(2 * np.pi * e['u']) * (1 - e['g']), 0])


def body_matrix(e):
    return rot((1, 0, 0), rad(e['rol'])) @ rot((0, 0, 1), rad(e['pit']))


def simulate_train(v, n, speed=24., sub=6, seed=3, m=44, warm=90):
    """Long tail coverts: Verlet chains hanging from the moving pygostyle."""
    spec = [(6.4, .10), (6.0, -.10), (3.6, .17), (3.3, -.18), (2.3, .08), (2.1, -.10), (1.6, .20), (1.5, -.20)]
    L, z = np.array([a for a, _ in spec]), np.array([b for _, b in spec])
    l0 = (L / (m - 1))[:, None, None]
    s = np.linspace(0, 1, m)
    P = np.stack([-1.5 - L[:, None] * s, .08 - .4 * s * np.ones((8, 1)), z[:, None] * (1 + s)], -1)
    Q = P.copy()
    dt = 1 / 30 / sub
    ph = np.random.default_rng(seed).uniform(0, 6.28, (4, 3))
    out = []
    for f in range(-warm, n):
        for k in range(sub):
            tf = f + k / sub
            t = tf / 30
            vl = (P - Q) / dt
            w = np.stack([-speed * np.ones(P.shape[:2]), 1.6 * np.sin(.8 * P[..., 0] + 3.1 * t + ph[0, 0]) + .9 * np.sin(2.1 * P[..., 0] + 6.3 * t + ph[1, 0]),
                          1.5 * np.sin(.7 * P[..., 0] + 2.7 * t + ph[2, 0] + z[:, None] * 3) + .8 * np.sin(1.8 * P[..., 0] + 5.1 * t + ph[3, 0])], -1)
            tg = norm(np.gradient(P, axis=1))
            rel = w - vl
            al = np.sum(rel * tg, -1, keepdims=True) * tg
            acc = 1.0 * al + 5.2 * (rel - al) + np.array([0, -26., 0])
            acc *= np.minimum(1, 800 / (np.linalg.norm(acc, axis=-1, keepdims=True) + 1e-6))
            N = P + (P - Q) * .988 + acc * dt * dt
            Q, P = P, N
            r0, d0 = v.tail_root(max(tf, -14.9 * 8 / 8))
            root = r0 + np.array([0, 0, 1.]) * z[:, None]
            for _ in range(14):
                P[:, 0] = root
                P[:, 1] = root + d0 * l0[:, 0]
                P[:, 2] = P[:, 2] * .6 + .4 * (root + 2 * d0 * l0[:, 0])
                for par in (0, 1):
                    a, b = P[:, par:-1:2], P[:, par + 1::2]
                    a = a[:, :b.shape[1]]
                    d = b - a
                    cc = d * (.5 * (1 - l0 / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)))
                    a += cc
                    b -= cc
                P[:, 1:-1] += .16 * (1 - .8 * s[1:-1])[None, :, None] * (.5 * (P[:, :-2] + P[:, 2:]) - P[:, 1:-1])
        if f >= 0:
            out.append(P.copy())
    out.append(out[-1])
    return np.array(out)


def pose(v, t, tails, xray=False, detail=0):
    """Every part of the bird at time t (frames at 30 fps)."""
    c, e = v.at(t)
    T = torso()
    R = body_matrix(e)
    y = np.array([0, e['y'], 0])
    # the head is stabilised: the neck absorbs roll, pitch and bounce
    Rh = rot((1, 0, 0), rad(e['rol'] * .25)) @ rot((0, 0, 1), rad(1.5))
    piv = np.array([.85, .08, 0])
    yh = np.array([0, e['y'] * .22, 0])
    def skin(X):
        w = ss(.62, 1.42, X[:, 0])[:, None]
        a = X @ R.T + y
        b = (X - piv) @ Rh.T + (R @ piv) * .35 + piv * .65 + yh
        return a * (1 - w) + b * w
    trunk = lambda X: X @ R.T + y
    G, K, Wt = Acc(), Acc(), Acc()
    raq = [] if xray else None
    JJ = []
    for sg in (1, -1):
        J, M, th = wing_joints(c, sg)
        JJ.append(J)
        wing_feathers(J, M, th, c, sg, G, K, raq)
    # rectrices fan out on the downstroke and while gliding
    n = 12
    s = np.linspace(-1, 1, n)
    ab = .16 + .16 * max(c['load'], 0) * (1 - e['g']) + .34 * e['g']
    tl = rad(-3 + 7 * np.sin(2 * np.pi * (e['u'] - .15)) * (1 - e['g']) - 5 * e['g'])
    P = np.stack([np.full(n, -1.42), .05 - .02 * np.abs(s), s * .10], 1)
    D = np.stack([np.full(n, -np.cos(tl)), np.full(n, np.sin(tl)), s * ab * 1.6], 1)
    N = np.tile([0., 1, 0], (n, 1))
    V, F, U = blades(P, D, N, 1.62 - .10 * np.abs(s), .135, lift=0., droop=.03, camber=.08, m=10, tip=6.)
    K.add(V, F, U, remex_color(np.ones((n, 3)) * .015, n, 10))
    V, F, U = blades(P - (0, .035, 0), D * (1, 1, 1.12), N, 1.45 - .22 * np.abs(s), .135, lift=0., droop=.03, camber=.08, m=10, tip=6.)
    Wt.add(V, F, U, np.array([.74, .73, .70]))
    if xray:
        q = np.linspace(0, 1, 6)[:, None]
        raq += [P[i] + norm(D[i]) * 1.55 * q for i in range(n)]
    CT = Acc()
    for k, C in enumerate(tails):
        V, F, U, Cc = streamer(C, (.21, .20, .19, .19, .20, .20, .18, .18)[k], (700, 680, 420, 400, 300, 280, 220, 220)[k], k, ref=(0, .25, 1))
        CT.add(V, F, U, Cc)
    fj = lambda A, m, f: A.obj(f, detail)
    if 'uG' not in T:
        T['uG'], T['uR'] = fj(T['G'], 0, lambda X: X), fj(T['R'], 1, lambda X: X)
        T['core'] = T['b'].mesh()
        T['bill'] = bill(lambda P: P + OFF)
        T['eyes'] = join([(*sphere(EYE * (1, 1, q) + OFF, REYE, 32, 20), (.006, .004, .003)) for q in (1, -1)])
    mv = lambda o: Obj(skin(o.V), o.F, uv=o.uv, C=o.C, R=o.R)
    VB, FB, CB = T['bill']
    VE, FE, CE = T['eyes']
    PV, PF, PC = T['legs']
    bV, bF = T['core']
    d = dict(green=mv(T['uG']), red=mv(T['uR']), wing_green=fj(G, 0, trunk), black=fj(K, 2, trunk), white=fj(Wt, 3, trunk),
             core=Obj(skin(bV), bF, C=np.tile([.010, .075, .030], (len(bV), 1))), bill=Obj(skin(VB), FB, C=CB), eyes=Obj(skin(VE), FE, C=CE),
             legs=Obj(trunk(PV), PF, C=PC), train=CT.obj())
    if not xray:
        return d
    X = Acc()
    for C in raq:
        V, F = tube(trunk(C), np.linspace(.011, .003, len(C)), 5, False)
        X.add(V, F, np.zeros((len(V), 2)), np.array([.05, .20, .42]))
    for C in tails:
        V, F = tube(C[::2], np.linspace(.013, .003, 22), 5, False)
        X.add(V, F, np.zeros((len(V), 2)), np.array([.06, .34, .30]))
    d['rachis'] = X.obj()
    d['bones'] = bones(JJ, skin, trunk, tl)
    return d


def bone(a, b, r, n=14, bow=(0, 0, 0)):
    """A slim shaft with thicker ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, n)
    C = a + (b - a) * t[:, None] + np.asarray(bow, float) * np.sin(np.pi * t)[:, None]
    q = np.abs(t - .5) * 2
    return tube(C, r * (.72 + .75 * q ** 6 + .25 * q ** 2) * np.sqrt(np.clip(1.06 - q ** 14, .1, 1)), 12)


NH = [0]


def bones(JJ, skin, trunk, tl):
    """Complete skeleton: skull, spine, ribs, keel, furcula, wings, pelvis, legs and pygostyle."""
    col = np.array([.80, .72, .58])
    A, B = [], []                                     # A follows the skin (spine, head), B the trunk
    # spine
    b = flight_body()
    ns = 34
    s = np.linspace(.06, .80, ns)
    C, _, Tn = b.surface(s, np.zeros(ns))
    c0 = b.c(s)
    C = c0 + (C - c0) * .60
    for i in range(ns):
        r = .040 if s[i] < .62 else .046
        V, F = sphere((0, 0, 0), 1, 14, 10)
        A.append((C[i] + V * np.array([.030, r, r * 1.1]), F, col))
        up = norm(C[i] - c0[i])
        A.append((*bone(C[i], C[i] + up * (.085 if s[i] < .66 else .05), .010, 6), col))
        A.append((*bone(C[i] - (0, 0, .085), C[i] + (0, 0, .085), .010, 6), col))
    # skull
    V, F = sphere((0, 0, 0), 1, 40, 28)
    cr = np.array([1.40, .235, 0])
    q = V * np.array([.265, .225, .215])
    q[:, 1] *= 1 - .25 * ss(.0, .25, q[:, 0])
    for sg in (1, -1):                                # orbits
        e = EYE * (1, 1, sg) + OFF - cr
        w = np.exp(-(np.linalg.norm((q - e * (1, 1, .74)) * (1, 1, .8), axis=1) / .10) ** 2)
        q[:, 2] -= sg * w * .085
    A.append((q + cr, F, col * 1.05))
    VB, FB, _ = bill(lambda P: P * (1, 1, .85) + OFF + np.array([0, (1.545 + OFF[1]) * 0, 0]))
    A.append((VB, FB, np.array([.78, .58, .26])))
    for sg in (1, -1):
        a = np.linspace(0, 2 * np.pi, 25)
        e = EYE * (1, 1, sg * .80) + OFF
        A.append((*tube(e + .098 * np.stack([np.cos(a), np.sin(a), 0 * a], 1), .012, 8, False), col))
        A.append((*bone(cr + (-.02, -.15, .10 * sg), np.array([1.66, .10, .03 * sg]), .013), col))
    # rib cage and keeled sternum
    for i, x in enumerate(np.linspace(-.30, .52, 7)):
        t = np.linspace(.10, .95, 16) * np.pi
        for sg in (1, -1):
            R = np.stack([x + .10 * np.sin(t) - .12 * (1 - np.cos(t)) * .5, .02 + .27 * np.cos(t), sg * .30 * np.sin(t)], 1)
            B.append((*tube(R, .0135, 7), col))
    kx = np.linspace(-.55, .62, 26)
    top = -.25 - .02 * np.sin((kx + .55) * 2)
    kp = -.10 - .23 * np.sin(np.pi * np.clip((kx + .60) / 1.35, 0, 1)) ** .8
    for dz in (.0,):
        Vk = np.concatenate([np.stack([kx, top, 0 * kx + .012], 1), np.stack([kx, top + kp, 0 * kx + .004], 1), np.stack([kx, top + kp, 0 * kx - .004], 1), np.stack([kx, top, 0 * kx - .012], 1)])
        Fk = np.concatenate([grid(26, 2) + 26 * k for k in range(3)])
        B.append((Vk, Fk, col))
    V, F = sphere((0, 0, 0), 1, 30, 12)
    B.append((np.array([.05, -.25, 0]) + V * np.array([.58, .028, .17]), F, col))
    # furcula, coracoid, scapula
    for sg in (1, -1):
        h = SHOULDER * (1, 1, sg)
        t = np.linspace(0, 1, 14)[:, None]
        B.append((*tube(h * (1 - t) ** 2 + 2 * np.array([.86, .02, .20 * sg]) * t * (1 - t) + np.array([.72, -.24, 0]) * t ** 2, .017, 8), col))
        B.append((*bone(h, (.46, -.24, .07 * sg), .032), col))
        B.append((*bone(h, (-.22, .30, .17 * sg), .020, bow=(0, .04, 0)), col))
        # pelvis and legs
        B.append((*bone((-.46, .17, .09 * sg), (-1.12, .07, .11 * sg), .050, bow=(0, .02, .03 * sg)), col))
        k, a = np.array([-.42, -.26, .23 * sg]), np.array([-.98, -.30, .17 * sg])
        B.append((*bone((-.72, .06, .17 * sg), k, .030), col))
        B.append((*bone(k, a, .024), col))
        B.append((*bone(a, (-.60, -.52, .17 * sg), .018), col))
        for d in (-.05, 0, .05):
            B.append((*bone((-.60, -.52, .17 * sg), (-.92, -.54, .17 * sg + d), .011), col))
    # pygostyle
    B.append((*bone((-1.30, .08, 0), np.array([-1.30, .08, 0]) + .26 * np.array([-np.cos(tl), np.sin(tl), 0]), .040), col))
    # wings
    for J, sg in zip(JJ, (1, -1)):
        h, c, w, m = J
        d1, d2 = norm(w - c), norm(m - w)
        nrm = norm(np.cross(c - h, w - c)) * sg
        nrm = nrm if np.isfinite(nrm).all() else np.array([0, 1., 0])
        lat = norm(np.cross(nrm, d1))
        B.append((*bone(h, c, .044), col))
        B.append((*bone(c - lat * .030, w - lat * .022, .033, bow=-lat * .055), col))      # ulna
        B.append((*bone(c + lat * .034, w + lat * .024, .019, bow=lat * .012), col))       # radius
        V, F = sphere(w, .043, 16, 12)
        B.append((V, F, col))
        l2 = norm(np.cross(nrm, d2))
        mid = w + (m - w) * .62
        B.append((*bone(w + l2 * .018, mid + l2 * .012, .026), col))                        # carpometacarpus
        B.append((*bone(w - l2 * .035, mid - l2 * .018, .013, bow=-l2 * .02), col))
        B.append((*bone(mid, m, .020), col))                                                  # major digit
        B.append((*bone(w + l2 * .045, w + l2 * .075 + d2 * .20, .013), col))               # alula
        for q in (h, c):
            V, F = sphere(q, .056, 16, 12)
            B.append((V, F, col))
    NH[0] = len(A) + len(B)
    V1, F1, C1 = join(A)
    V2, F2, C2 = join(B)
    return Obj(np.concatenate([skin(V1), trunk(V2)]), np.concatenate([F1, F2 + len(V1)]), C=np.concatenate([C1, C2]))
