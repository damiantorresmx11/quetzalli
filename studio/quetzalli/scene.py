"""Public scene description. Everything here is host-side; the renderer uploads it on demand."""
import math
import numpy as np
import warp as wp
from .core import types as T
from .core import build
from . import sky as _sky


def _v(x, n=3):
    a = np.asarray(x, dtype=np.float32)
    return np.full(n, float(a), np.float32) if a.ndim == 0 else a


def srgb(*c):
    """sRGB 0-255 triple or '#rrggbb' to linear."""
    if len(c) == 1 and isinstance(c[0], str):
        h = c[0].lstrip("#")
        c = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    a = np.asarray(c, float).reshape(-1) / 255
    return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)


BUMPS = dict(none=0, skin=1, cloth=2, feather=3, bark=4, noise=5, leaf=6, hammered=7, brushed=8)
_MDEF = dict(base=.8, back=None, vcol=False, metallic=0., rough=.5, ior=1.5, spec=1., coat=0., coat_rough=.05, sheen=0., sheen_rough=.4,
             sheen_col=1., trans=0., abbe=0., atten=0., thin=0., thin_col=1., sss=0., sss_r=(.01, .004, .002), emit=0., irid=0., film_nm=400., film_ior=1.4,
             film_var=0., emit_vcol=False, xray=0., tex=None, tex_rough=None, tex_normal=None, tex_emit=None, normal_scale=1., bump="none", bump_strength=0., bump_freq=1.,
             grime=0., grime_freq=1.)


class Material:
    """Principled material. Keyword arguments are documented in docs/materials.md"""

    def __init__(self, **k):
        bad = set(k) - set(_MDEF)
        if bad:
            raise TypeError(f"unknown material parameter(s): {', '.join(sorted(bad))}")
        self.__dict__.update(_MDEF)
        self.__dict__.update(k)

    def copy(self, **k):
        d = {a: getattr(self, a) for a in _MDEF}
        d.update(k)
        return Material(**d)


class Mesh:
    """Triangle mesh. Call `move(points)` to deform it; the BVH is refitted, not rebuilt."""

    def __init__(self, V, F, uv=None, normals=None, colors=None, rest=None, smooth=True):
        self.V = np.ascontiguousarray(V, dtype=np.float32).reshape(-1, 3)
        self.F = np.ascontiguousarray(F, dtype=np.int32).reshape(-1, 3)
        if len(self.F) == 0:
            raise ValueError("mesh has no faces")
        if self.F.min() < 0 or self.F.max() >= len(self.V):
            raise ValueError("face index out of range")
        n = len(self.F)
        if uv is None:
            uv = np.zeros((n * 3, 2), np.float32)
        uv = np.asarray(uv, np.float32)
        if uv.shape == (len(self.V), 2) and len(self.V) != n * 3:
            uv = uv[self.F.ravel()]
        elif uv.shape == (len(self.V), 2):
            uv = uv[self.F.ravel()] if not np.array_equal(self.F.ravel(), np.arange(n * 3)) else uv
        self.uv = np.ascontiguousarray(uv.reshape(n * 3, 2))
        self.normals = None if normals is None else np.ascontiguousarray(normals, np.float32).reshape(-1, 3)
        self.colors = None if colors is None else np.ascontiguousarray(np.broadcast_to(np.asarray(colors, np.float32), self.V.shape))
        self.rest = self.V if rest is None else np.ascontiguousarray(rest, np.float32)
        self.smooth = smooth
        self.dirty = False
        self.w = None
        self.lo, self.hi = self.V.min(0), self.V.max(0)

    @property
    def triangles(self):
        return len(self.F)

    def move(self, V, normals=None):
        V = np.ascontiguousarray(V, np.float32).reshape(-1, 3)
        if V.shape != self.V.shape:
            raise ValueError("move() cannot change the vertex count")
        if self.rest is self.V:
            self.rest = self.V.copy()
        self.V = V
        if normals is not None:
            self.normals = np.ascontiguousarray(normals, np.float32)
        self.lo, self.hi = V.min(0), V.max(0)
        self.dirty = True


class Scene:
    def __init__(self, device=None):
        wp.init()
        self.device = wp.get_device(device)
        self.meshes, self.mats, self.objs, self.lights, self.textures = [], [], [], [], []
        self.env = None
        self.bg = None
        self.fog_p = None
        self.vol = None
        self.cam = None
        self.clamp = 0.0
        self.bvh = "cubql" if self.device.is_cuda else "sah"      # GPU build, and the fastest to trace in our tests
        self._geo = self._mat = self._env = self._volg = None

    # ---- content -------------------------------------------------------------------------
    def material(self, **k):
        m = Material(**k)
        self.mats.append(m)
        self._mat = None
        return m

    def mesh(self, V, F, uv=None, colors=None, **k):
        m = Mesh(V, F, uv=uv, colors=colors, **k)
        self.meshes.append(m)
        self._geo = None
        return m

    def add(self, mesh, material, transform=None, tint=None, camera=True, shadow=True, moving=False):
        """Place one instance (4x4 or 3x4 transform) or many (Nx4x4) of a mesh."""
        if isinstance(mesh, tuple):
            mesh = self.mesh(*mesh)
        if mesh not in self.meshes:
            self.meshes.append(mesh)
            self._geo = None
        if material not in self.mats:
            self.mats.append(material)
            self._mat = None
        M = np.eye(4)[None] if transform is None else np.asarray(transform, float)
        M = M[None] if M.ndim == 2 else M
        n = len(M)
        t = np.broadcast_to(np.ones(3) if tint is None else np.asarray(tint, float), (n, 3)).copy()
        o = dict(mesh=mesh, mat=material, M=M[:, :3, :4].copy(), tint=t, flags=(1 if camera else 0) | (2 if shadow else 0) | (4 if mesh.smooth else 0) | (8 if moving else 0))
        self.objs.append(o)
        return o

    def rect_light(self, center, target, size=(1, 1), color=10., visible=False, up=(0, 1, 0), weight=1.):
        c, t = np.asarray(center, float), np.asarray(target, float)
        n = (t - c) / np.linalg.norm(t - c)
        u = np.cross(up, n)
        if np.linalg.norm(u) < 1e-4:
            u = np.cross((1, 0, 0), n)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        l = dict(kind=0, p=c, u=u * size[0] / 2, v=v * size[1] / 2, n=n, col=_v(color), vis=visible, w=weight, r=0.)
        self.lights.append(l)
        return l

    def sphere_light(self, center, radius, color=10., visible=False, weight=1.):
        l = dict(kind=1, p=np.asarray(center, float), u=np.zeros(3), v=np.zeros(3), n=np.zeros(3), col=_v(color), vis=visible, w=weight, r=radius)
        self.lights.append(l)
        return l

    def sun(self, direction, irradiance=10., angle=.53, visible=True, weight=1.):
        d = np.asarray(direction, float)
        c = math.cos(math.radians(angle / 2))
        l = dict(kind=2, p=np.zeros(3), u=np.zeros(3), v=np.zeros(3), n=d / np.linalg.norm(d), col=_v(irradiance) / (2 * math.pi * (1 - c)), vis=visible, w=weight, r=c)
        self.lights.append(l)
        return l

    def environment(self, image, rotation=0., scale=1.):
        """HxWx3 linear lat-long radiance, or a constant colour."""
        a = np.asarray(image, np.float32)
        if a.ndim < 2:
            a = np.broadcast_to(_v(a), (4, 8, 3))
        self.env = dict(img=np.ascontiguousarray(a), rot=rotation / 360., scale=scale)
        self._env = None

    def sun_sky(self, elevation=35., azimuth=0., turbidity=1., exposure=1., sun_scale=1., sun_angle=.53, ground=(.2, .2, .18), size=(1024, 512), sun_visible=True):
        L, d, rad = _sky.bake(elevation, azimuth, turbidity, ground, size, exposure)
        self.environment(L)
        if elevation > -.5 and sun_scale > 0:
            om = 2 * math.pi * (1 - _sky.SUN_COS)
            self.sun(d, rad * om * sun_scale, sun_angle, sun_visible)
        return d

    def background(self, center, edge=None):
        """Camera-only backdrop (radial gradient); lighting is unaffected."""
        self.bg = (_v(center), _v(center if edge is None else edge))

    def fog(self, density, falloff=0., height=0., albedo=.98, g=.6, noise=0., noise_freq=1., drift=(0, 0, 0), max_distance=1e4):
        self.fog_p = dict(sigma=density, falloff=falloff, y0=height, albedo=_v(albedo), g=g, noise=noise, nfreq=noise_freq, drift=_v(drift), tmax=max_distance)

    def volume(self, density, lo, hi, scale=1., albedo=.9, g=.3, emission=0.):
        """Dense grid, array indexed [z, y, x], normalised to its maximum internally."""
        d = np.ascontiguousarray(density, np.float32)
        m = max(float(d.max()), 1e-8)
        self.vol = dict(d=d / m, lo=_v(lo), hi=_v(hi), sigma=scale * m, albedo=_v(albedo), g=g, emit=_v(emission))
        self._volg = None

    def camera(self, eye, target, fov=35., up=(0, 1, 0), aperture=0., focus=None, blades=0, blade_rot=0., shift=(0, 0), roll=0.):
        """fov is vertical, in degrees. aperture is the lens radius in scene units."""
        e, t = np.asarray(eye, float), np.asarray(target, float)
        f = t - e
        d = np.linalg.norm(f)
        f /= d
        r = np.cross(f, up)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        a = math.radians(roll)
        r, u = r * math.cos(a) + u * math.sin(a), u * math.cos(a) - r * math.sin(a)
        self.cam = dict(fov=fov, o=e, f=f, r=r, u=u, tan=math.tan(math.radians(fov) / 2), lens=aperture, focus=d if focus is None else focus, blades=blades, rot=blade_rot, shift=shift, target=t)

    # ---- upload --------------------------------------------------------------------------
    def _geometry(self):
        dev = self.device
        if self._geo is None:
            vo = fo = 0
            for m in self.meshes:
                m.voff, m.foff = vo, fo
                vo += len(m.V)
                fo += len(m.F)
            cat = lambda f, d: wp.array(np.concatenate([f(m) for m in self.meshes]) if self.meshes else np.zeros((1, 3), np.float32), dtype=d, device=dev)
            g = {}
            g["C"] = cat(lambda m: np.ones_like(m.V) if m.colors is None else m.colors, wp.vec3)
            g["P0"] = cat(lambda m: m.rest, wp.vec3)
            g["F"] = wp.array(np.concatenate([m.F for m in self.meshes]) if self.meshes else np.zeros((1, 3), np.int32), dtype=wp.vec3i, device=dev)
            g["UV"] = wp.array(np.concatenate([m.uv for m in self.meshes]) if self.meshes else np.zeros((3, 2), np.float32), dtype=wp.vec2, device=dev)
            g["N"] = wp.zeros(max(vo, 1), dtype=wp.vec3, device=dev)
            for m in self.meshes:
                if m.w is None or m.w.device != dev:
                    m.w = wp.Mesh(wp.array(m.V, dtype=wp.vec3, device=dev), wp.array(m.F.ravel(), dtype=wp.int32, device=dev), bvh_constructor=self.bvh)
                    m.dirty = False
                m.nready = False
            self._geo = g
        g = self._geo
        for m in self.meshes:
            if m.dirty:
                m.w.points.assign(m.V)
                m.w.refit()
                m.dirty = False
                m.nready = False
            if not m.nready:
                if m.normals is not None:
                    wp.copy(g["N"], wp.array(m.normals, dtype=wp.vec3, device=dev), dest_offset=m.voff)
                else:
                    build.smooth_normals(m.w.points, g["F"], g["N"], m.voff, len(m.V), m.foff, len(m.F), dev)
                m.nready = True
        return g

    def _instances(self):
        ix = {id(m): i for i, m in enumerate(self.mats)}
        n = sum(len(o["M"]) for o in self.objs)
        dt = T.Instance.numpy_dtype()
        A = np.zeros(max(n, 1), dtype=dt)
        lo, hi = np.zeros((max(n, 1), 3), np.float32), np.zeros((max(n, 1), 3), np.float32)
        k = 0
        for o in self.objs:
            m, M = o["mesh"], o["M"]
            s = slice(k, k + len(M))
            R = M[:, :, :3]
            A["mesh"][s] = m.w.id
            A["voff"][s], A["foff"][s], A["mat"][s], A["flags"][s] = m.voff, m.foff, ix[id(o["mat"])], o["flags"]
            A["R"][s], A["t"][s], A["Ri"][s], A["tint"][s] = R, M[:, :, 3], np.linalg.inv(R), o["tint"]
            if len(M) == 1 and len(m.V) < 400000:
                W = m.V @ R[0].T.astype(np.float32) + M[0, :, 3].astype(np.float32)
                lo[k], hi[k] = W.min(0), W.max(0)
            else:
                c, e = (m.lo + m.hi) * .5, (m.hi - m.lo) * .5
                cw, ew = R @ c + M[:, :, 3], np.abs(R) @ e
                lo[s], hi[s] = cw - ew, cw + ew
            k += len(M)
        e = 1e-5 * (1 + np.maximum(np.abs(lo), np.abs(hi)))
        dev = self.device
        self._lo, self._hi = wp.array(lo - e, dtype=wp.vec3, device=dev), wp.array(hi + e, dtype=wp.vec3, device=dev)
        self._tlas = wp.Bvh(self._lo, self._hi, constructor="sah")
        self.bounds = (lo[:n].min(0), hi[:n].max(0)) if n else (np.zeros(3), np.ones(3))
        return wp.array(A, dtype=T.Instance, device=dev), n

    def texture(self, image, linear=False):
        """HxWx3/4 array, uint8 (sRGB unless linear=True) or float."""
        a = np.asarray(image)
        if a.dtype == np.uint8:
            a = a.astype(np.float32) / 255
            if not linear:
                a[..., :3] = np.where(a[..., :3] <= .04045, a[..., :3] / 12.92, ((a[..., :3] + .055) / 1.055) ** 2.4)
        a = a.astype(np.float32)
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, 2)
        if a.shape[2] == 3:
            a = np.concatenate([a, np.ones(a.shape[:2] + (1,), np.float32)], 2)
        self.textures.append(np.ascontiguousarray(a))
        self._mat = None
        return len(self.textures) - 1

    def _materials(self):
        dev = self.device
        if self._mat is None:
            tx = np.zeros(max(len(self.textures), 1), T.Texture.numpy_dtype())
            o = 0
            for i, a in enumerate(self.textures):
                tx[i] = (o, a.shape[1], a.shape[0])
                o += a.shape[0] * a.shape[1]
            d = np.concatenate([a.reshape(-1, 4) for a in self.textures]) if self.textures else np.zeros((1, 4), np.float32)
            self._mat = (wp.array(tx, dtype=T.Texture, device=dev), wp.array(d, dtype=wp.vec4, device=dev))
        A = np.zeros(max(len(self.mats), 1), T.Material.numpy_dtype())
        for i, m in enumerate(self.mats):
            a = A[i]
            a["base"], a["use_vcol"] = _v(m.base), int(m.vcol)
            a["emit_vcol"] = int(m.emit_vcol)
            a["use_back"], a["back"] = int(m.back is not None), _v(0. if m.back is None else m.back)
            for k in ("metallic", "rough", "ior", "spec", "coat", "coat_rough", "sheen", "sheen_rough", "trans", "thin", "sss", "irid", "film_nm", "film_ior", "film_var", "xray", "grime"):
                a[k] = getattr(m, k)
            for k in ("sheen_col", "atten", "thin_col", "sss_r", "emit"):
                a[k] = _v(getattr(m, k))
            for k, t in (("t_base", m.tex), ("t_rough", m.tex_rough), ("t_norm", m.tex_normal), ("t_emit", m.tex_emit)):
                a[k] = -1 if t is None else t
            a["disp"] = (m.ior - 1) / m.abbe / 1.9104 if m.abbe > 0 else 0.
            a["nscale"], a["bump"], a["bump_s"], a["bump_f"], a["grime_f"] = m.normal_scale, BUMPS[m.bump], m.bump_strength, m.bump_freq, m.grime_freq
        return wp.array(A, dtype=T.Material, device=dev), self._mat

    def _environment(self):
        dev = self.device
        if self._env is None:
            if self.env is None:
                z = wp.zeros(1, dtype=wp.float32, device=dev)
                self._env = (0, 0, wp.zeros(1, dtype=wp.vec3, device=dev), z, z, 0.)
            else:
                a = self.env["img"]
                h, w = a.shape[:2]
                Y = a @ np.array([.2126, .7152, .0722], np.float32)
                Y = np.maximum(Y, .25 * (np.roll(Y, 1, 1) + np.roll(Y, -1, 1) + np.vstack([Y[:1], Y[:-1]]) + np.vstack([Y[1:], Y[-1:]])))
                Y = Y + 1e-3 * Y.mean() + 1e-12
                st = np.sin((np.arange(h) + .5) / h * np.pi)
                P = (Y * st[:, None]).astype(np.float64)
                r = P.sum(1)
                C = np.cumsum(P, 1) / r[:, None]
                Mg = np.cumsum(r) / r.sum()
                C[:, -1] = 1
                Mg[-1] = 1
                mean = float((a @ np.array([.2126, .7152, .0722]) * st[:, None]).sum() / (st.sum() * w))
                f = lambda x: wp.array(x.astype(np.float32).ravel(), dtype=wp.float32, device=dev)
                self._env = (w, h, wp.array(a.reshape(-1, 3), dtype=wp.vec3, device=dev), f(Mg), f(C), mean)
        return self._env

    def data(self):
        """Assemble the GPU scene struct."""
        dev = self.device
        S = T.SceneData()
        g = self._geometry()
        S.inst, S.n_inst = self._instances()
        S.tlas = self._tlas.id
        for k in ("N", "C", "P0", "F", "UV"):
            setattr(S, k, g[k])
        S.mats, (S.texs, S.texd) = self._materials()
        S.env_w, S.env_h, S.env, S.env_marg, S.env_cond, mean = self._environment()
        S.env_light = -1
        S.env_scale = self.env["scale"] if self.env else 0.
        S.env_rot = self.env["rot"] if self.env else 0.
        L = list(self.lights)
        lum = lambda c: float(np.dot(c, (.2126, .7152, .0722)))
        w = []
        tg = self.cam["target"] if self.cam else np.zeros(3)
        for l in L:
            if l["kind"] == 2:
                e = lum(l["col"]) * 2 * math.pi * (1 - l["r"])
            else:
                ar = 4 * np.linalg.norm(l["u"]) * np.linalg.norm(l["v"]) if l["kind"] == 0 else math.pi * l["r"] ** 2
                e = lum(l["col"]) * ar / max(float(np.sum((l["p"] - tg) ** 2)), ar * .25)
            w.append(e * l["w"])
        if self.env and mean > 0:
            S.env_light = len(L)
            L.append(dict(kind=3, p=np.zeros(3), u=np.zeros(3), v=np.zeros(3), n=np.zeros(3), col=np.zeros(3), vis=True, r=0.))
            w.append(mean * S.env_scale * math.pi)
        A = np.zeros(max(len(L), 1), T.Light.numpy_dtype())
        if L:
            w = np.asarray(w, float) + 1e-20
            w = w / w.sum()
            w = w * .8 + .2 / len(w)
            c = np.cumsum(w)
            for i, l in enumerate(L):
                A[i]["kind"], A[i]["vis"], A[i]["r"], A[i]["pmf"], A[i]["cdf"] = l["kind"], int(l["vis"]), l["r"], w[i], c[i]
                for k in "puvn":
                    A[i][k] = l[k]
                A[i]["col"] = l["col"]
                A[i]["area"] = 4 * np.linalg.norm(l["u"]) * np.linalg.norm(l["v"])
        S.lights, S.n_light = wp.array(A, dtype=T.Light, device=dev), len(L)
        S.bg_on = int(self.bg is not None)
        if self.bg:
            S.bg1, S.bg0 = wp.vec3(*map(float, self.bg[0])), wp.vec3(*map(float, self.bg[1]))
        M = T.Medium()
        M.tmax = 1e4
        if self.fog_p and self.fog_p["sigma"] > 0:
            p = self.fog_p
            M.on, M.sigma, M.falloff, M.y0, M.g, M.noise, M.nfreq, M.tmax = 1, p["sigma"], p["falloff"], p["y0"], p["g"], p["noise"], p["nfreq"], p["tmax"]
            M.albedo, M.drift = wp.vec3(*map(float, p["albedo"])), wp.vec3(*map(float, p["drift"]))
        if self.vol:
            v = self.vol
            if self._volg is None:
                self._volg = wp.array(v["d"].ravel(), dtype=wp.float32, device=dev)
            M.grid_on, M.gsigma, M.gg = 1, v["sigma"], v["g"]
            M.glo, M.ghi, M.galbedo, M.gemit = (wp.vec3(*map(float, v[k])) for k in ("lo", "hi", "albedo", "emit"))
            nz, ny, nx = v["d"].shape
            M.gn = wp.vec3i(nx, ny, nz)
            S.grid = self._volg
        else:
            S.grid = wp.zeros(1, dtype=wp.float32, device=dev)
        S.med = M
        S.lut, S.lutd = build.luts(dev)
        S.clamp = self.clamp
        return S

    def camera_data(self, w, h):
        if self.cam is None:
            raise ValueError("call scene.camera(...) before rendering")
        c = self.cam
        C = T.Camera()
        C.o, C.r, C.u, C.f = (wp.vec3(*map(float, c[k])) for k in "oruf")
        C.tan, C.aspect, C.lens, C.focus, C.blades, C.rot = c["tan"], w / h, c["lens"], c["focus"], c["blades"], c["rot"]
        C.shift = wp.vec2(*map(float, c["shift"]))
        return C

    @property
    def triangles(self):
        return sum(len(o["M"]) * o["mesh"].triangles for o in self.objs)

    def render(self, width=960, height=540, spp=64, **k):
        from .render import Renderer
        return Renderer(self, width, height).render(spp, **k)
