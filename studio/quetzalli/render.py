"""Wavefront path-tracing driver with adaptive sampling."""
import time
import numpy as np
import warp as wp
from .core import types as T
from .core import kernels as K
from .film import Image


class Renderer:
    """Progressive renderer. `sample()` accumulates, `image()` resolves."""

    def __init__(self, scene, width, height, max_depth=10, pool=1 << 20, seed=0, filter_width=1.0, sss_steps=128):
        self.s, self.W, self.H = scene, int(width), int(height)
        self.depth, self.seed, self.fw, self.sss = max_depth, seed, filter_width, sss_steps
        self.dev = scene.device
        self.n = min(self.W * self.H, pool)
        n, dev = self.n, self.dev
        P = T.Paths()
        z = lambda k, t: wp.zeros(k, dtype=t, device=dev)
        for a in ("o", "d", "T", "L", "alb", "nrm"):
            setattr(P, a, z(n, wp.vec3))
        for a in ("pix", "depth", "hi", "hf", "done"):
            setattr(P, a, z(n, wp.int32))
        for a in ("rng", "seed", "idx"):
            setattr(P, a, z(n, wp.uint32))
        for a in ("pdf", "t", "dep", "lam", "dyn"):
            setattr(P, a, z(n, wp.float32))
        P.hb = z(n, wp.vec2)
        P.so, P.sd, P.st, P.sc, P.si = z(2 * n, wp.vec3), z(2 * n, wp.vec3), z(2 * n, wp.float32), z(3 * n, wp.vec3), z(2 * n, wp.int32)
        self.P = P
        self.q = [z(n, wp.int32) for _ in range(7)]
        self.cnt = z(8, wp.int32)
        self.reset()

    def reset(self):
        m, dev = self.W * self.H, self.dev
        z = lambda t: wp.zeros(m, dtype=t, device=dev)
        self.rgb, self.rgbh, self.alb, self.nrm = (z(wp.vec3) for _ in range(4))
        self.dep, self.dyn, self.num = (z(wp.float32) for _ in range(3))
        self.done = 0
        self.active = None
        self.rays = 0
        self.S = None

    def update(self):
        """Pick up scene changes (moved meshes, transforms, lights, camera)."""
        self.S = self.s.data()
        self.C = self.s.camera_data(self.W, self.H)

    def _pass(self, pixels, base, n, sample, half):
        dev, P, S, cnt = self.dev, self.P, self.S, self.cnt
        q0, q1, qm, qs, qv, qx, _ = self.q
        wp.launch(K.k_raygen, n, inputs=[self.C, self.W, self.H, pixels, base, sample, self.seed, self.fw, P, q0], device=dev)
        med = S.med.on or S.med.grid_on
        sss = any(m.sss > 0 for m in self.s.mats)
        b = 0
        while n > 0 and b < self.depth:
            cnt.zero_()
            wp.launch(K.k_trace, n, inputs=[S, P, q0, cnt, qm, qs, qv], device=dev)
            c = cnt.numpy()
            self.rays += n
            nm, ns, nv = int(c[K.C_MISS]), int(c[K.C_SURF]), int(c[K.C_MED])
            if nm:
                wp.launch(K.k_miss, nm, inputs=[S, P, qm, self.W, self.H], device=dev)
            if med and nv:
                wp.launch(K.k_medium, nv, inputs=[S, P, qv, cnt, q1, self.depth], device=dev)
            if ns:
                wp.launch(K.k_surface, ns, inputs=[S, P, qs, cnt, q1, qx, self.depth], device=dev)
                if sss:
                    nx = int(cnt.numpy()[K.C_SSS])
                    if nx:
                        wp.launch(K.k_sss, nx, inputs=[S, P, qx, cnt, q1, self.depth, self.sss], device=dev)
            c = cnt.numpy()
            nsh = int(c[K.C_SHADOW])
            if nsh:
                wp.launch(K.k_shadow, nsh, inputs=[S, P, b * 7919 + 1], device=dev)
                self.rays += nsh
            n = int(c[K.C_NEXT])
            q0, q1 = q1, q0
            b += 1
        return

    def sample(self, count=1, pixels=None):
        if self.S is None:
            self.update()
        if pixels is None:
            if self.active is None:
                self.active = wp.array(np.arange(self.W * self.H, dtype=np.int32), dtype=wp.int32, device=self.dev)
            pixels = self.active
        m = pixels.shape[0]
        for _ in range(count):
            for base in range(0, m, self.n):
                k = min(self.n, m - base)
                self._pass(pixels, base, k, self.done, 0)
                wp.launch(K.k_film, k, inputs=[self.P, self.done & 1, self.rgb, self.rgbh, self.alb, self.nrm, self.dep, self.dyn, self.num], device=self.dev)
            self.done += 1
        return self

    def _adapt(self, thr, tile=8):
        """Drop tiles whose two half-buffers already agree."""
        n = self.num.numpy()[:, None]
        a, h = self.rgb.numpy(), self.rgbh.numpy()
        nh = np.maximum(n * .5, 1)
        ma, mh = a / np.maximum(n, 1), h / nh
        e = np.abs(ma - mh).sum(1) / np.sqrt(ma.sum(1) + .02)
        e = e.reshape(self.H, self.W)
        H, W = -(-self.H // tile), -(-self.W // tile)
        E = np.zeros((H * tile, W * tile), np.float32)
        E[:self.H, :self.W] = e
        t = E.reshape(H, tile, W, tile).mean((1, 3))
        on = t > thr
        p = np.pad(on, 1)
        on = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        px = np.repeat(np.repeat(on, tile, 0), tile, 1)[:self.H, :self.W]
        ix = np.flatnonzero(px.ravel()).astype(np.int32)
        self.active = wp.array(ix, dtype=wp.int32, device=self.dev) if len(ix) else None
        return len(ix)

    def render(self, spp=64, noise=0., min_spp=32, step=16, shutter=None, substeps=8, verbose=False, **post):
        """noise > 0 turns on adaptive sampling. shutter(t), t in [0,1), animates the scene."""
        self.reset()
        if shutter is None:
            self.update()
        wp.synchronize_device(self.dev)
        t0 = time.time()
        if shutter is not None:
            per = max(1, round(spp / substeps))
            # visit sub-intervals in van der Corput order so both half-buffers see the whole shutter
            for k in range(substeps):
                shutter((k + .5) / substeps)
                self.update()
                self.sample(per)
        else:
            if noise <= 0:
                self.sample(spp)
            else:
                self.sample(min(min_spp, spp))
                while self.done < spp:
                    if self._adapt(noise) == 0:
                        break
                    self.sample(min(step, spp - self.done))
        im = self.image()
        im.meta.update(seconds=time.time() - t0, rays=self.rays, spp=float(self.num.numpy().mean()))
        if verbose:
            print(f"{self.W}x{self.H} {im.meta['spp']:.0f} spp  {im.meta['seconds']:.2f}s  {self.rays / im.meta['seconds'] / 1e6:.0f} Mrays/s", flush=True)
        return im

    def image(self):
        n = np.maximum(self.num.numpy(), 1)[:, None]
        r = lambda a: (a.numpy() / n).reshape(self.H, self.W, 3)
        return Image(r(self.rgb), albedo=r(self.alb), normal=r(self.nrm), depth=(self.dep.numpy() / n[:, 0]).reshape(self.H, self.W), moving=(self.dyn.numpy() / n[:, 0]).reshape(self.H, self.W))
