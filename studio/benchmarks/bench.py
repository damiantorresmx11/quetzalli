"""Throughput on a few standard workloads: python benchmarks/bench.py [--size 1920x1080] [--spp 64]"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import quetzalli as qz                      # noqa: E402
from quetzalli import geometry as G         # noqa: E402


def cornell(s):
    w, r, g = s.material(base=.73, spec=0), s.material(base=(.63, .06, .05), spec=0), s.material(base=(.14, .45, .09), spec=0)
    for m, *q in ((w, (-1, 0, 1), (1, 0, 1), (1, 0, -1), (-1, 0, -1)), (w, (-1, 2, -1), (1, 2, -1), (1, 2, 1), (-1, 2, 1)), (w, (-1, 0, -1), (1, 0, -1), (1, 2, -1), (-1, 2, -1)),
                  (r, (-1, 0, 1), (-1, 0, -1), (-1, 2, -1), (-1, 2, 1)), (g, (1, 0, -1), (1, 0, 1), (1, 2, 1), (1, 2, -1))):
        s.add(s.mesh(*G.quad(*q), smooth=False), m)
    b = s.mesh(*G.sphere(.4))
    s.add(b, s.material(base=1., trans=1., rough=.02), G.transform((.4, .4, .3)))
    s.add(b, s.material(base=(.95, .7, .3), metallic=1., rough=.2), G.transform((-.4, .4, -.2)))
    s.rect_light((0, 1.99, 0), (0, 0, 0), (.6, .6), 18, visible=True, up=(0, 0, 1))
    s.camera((0, 1, 5), (0, 1, 0), fov=24)


def field(s, n=20000):
    s.sun_sky(30, 40, 1.5, size=(512, 256))
    s.add(s.mesh(*G.plane((200, 200))), s.material(base=(.3, .25, .15), rough=1))
    V, F, uv = G.icosphere(.45, 5)
    V = V * (1 + .25 * (G.fbm2(V[:, 0] * 6 + V[:, 1] * 4, V[:, 2] * 6 - V[:, 1] * 3)[:, None] - .5))
    m = s.mesh(V, F)
    rng = np.random.default_rng(1)
    p = np.c_[rng.uniform(-60, 60, n), rng.uniform(.2, .5, n), rng.uniform(-100, 10, n)]
    s.add(m, s.material(base=.8, rough=.4), G.frames(p, np.tile([0, 1., 0], (n, 1)), rng.uniform(0, 6.3, n), rng.uniform(.3, 1.2, n)), tint=rng.uniform(.1, .9, (n, 3)))
    s.camera((0, 4, 16), (0, 0, -6), fov=40)


def skin(s):
    s.add(s.mesh(*G.sphere(1, segments=256, rings=128)), s.material(base=(.8, .5, .4), rough=.4, sss=1., sss_r=(.05, .02, .01)))
    s.add(s.mesh(*G.plane((20, 20), center=(0, -1, 0))), s.material(base=.3))
    s.rect_light((3, 4, 3), (0, 0, 0), (2, 2), 12)
    s.camera((0, .6, 6), (0, 0, 0), fov=28)


def fog(s):
    field(s, 4000)
    s.fog(.03, falloff=.15, noise=.6, noise_freq=.2)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--size", default="1920x1080")
    a.add_argument("--spp", type=int, default=64)
    a.add_argument("--out")
    a = a.parse_args()
    w, h = map(int, a.size.split("x"))
    for f in (cornell, field, skin, fog):
        s = qz.Scene()
        t = time.time()
        f(s)
        r = qz.Renderer(s, w, h)
        r.update()
        r.sample(1)
        t1 = time.time() - t
        im = r.render(a.spp)
        print(f"{f.__name__:8s} {s.triangles / 1e6:8.2f} Mtri  setup {t1:5.1f}s  {im.meta['seconds']:6.2f}s  {im.meta['rays'] / im.meta['seconds'] / 1e6:6.0f} Mrays/s", flush=True)
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            t = time.time()
            d = im.denoise()
            print(f"         denoise {time.time() - t:.2f}s ({qz.denoise.device()})", flush=True)
            d.save(f"{a.out}/{f.__name__}.png", exposure=-1 if f in (field, fog) else 0)
