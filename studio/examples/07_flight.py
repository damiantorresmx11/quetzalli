"""Skeletal flight with motion blur and temporal stabilisation. Writes numbered PNG frames.

python examples/07_flight.py [frames] && ffmpeg -framerate 24 -i flight/%04d.png -pix_fmt yuv420p flight.mp4"""
import sys
from pathlib import Path

import numpy as np
import quetzalli as qz
from quetzalli import geometry as G

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.assets import quetzal, skeleton               # noqa: E402
from examples.assets.common import Obj                      # noqa: E402

n = int(sys.argv[1]) if len(sys.argv) > 1 else 72
flight = skeleton.Flight(int(n * 30 / 24) + 4, f=2.6, bank=lambda t: 9 * np.sin(t * .05))
train = skeleton.simulate_train(flight, int(n * 30 / 24) + 5)
s = qz.Scene()
s.sun_sky(35, 200, 1.6, size=(512, 256))
s.rect_light((6, 8, 20), (0, 0, 0), (12, 12), 16)
s.camera((14, 4, 21), (-.9, 0, 0), fov=30)
bird, history = quetzal.Bird(s), qz.Temporal()
r = qz.Renderer(s, 720, 1280, max_depth=6)
Path("flight").mkdir(exist_ok=True)
at = lambda t: train[int(t)] * (1 - t % 1) + train[int(t) + 1] * (t % 1)
for i in range(n):
    t = i * 30 / 24
    A, B = (skeleton.pose(flight, x, at(x), detail=12) for x in (t, t + .6))

    def shutter(k):
        bird.set({p: Obj(A[p].V * (1 - k) + B[p].V * k, A[p].F, A[p].uv, A[p].C, A[p].R) for p in A})
    r.seed = i
    im = history.push(r.render(60, shutter=shutter, substeps=6).denoise(), s)
    im.save(f"flight/{i:04d}.png", exposure=-1.5)
    print(i, f"{im.meta['seconds']:.1f}s", flush=True)
