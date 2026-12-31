"""Incense: a particle plume splatted into a density grid, lit from behind."""
import sys
from pathlib import Path

import quetzalli as qz
from quetzalli import geometry as G

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.assets.smoke import Plume      # noqa: E402

s = qz.Scene()
s.add(s.mesh(*G.plane((40, 40))), s.material(base=.05, rough=.35))
s.add(s.mesh(*G.lathe([(0, 0), (.45, 0), (.62, .25), (.55, .5), (.48, .5), (.5, .27), (0, .2)])), s.material(base=(.25, .10, .05), rough=.7))
s.add(s.mesh(*G.icosphere(.2, 3)), s.material(base=.02, emit=(30, 6, .8)), G.transform((0, .35, 0)))
plume = Plume((0, .55, 0), rate=9000, rise=1.7, radius=.05)
for _ in range(150):
    plume.step(1 / 24, 1)
lo, hi = (-2.5, .5, -2.5), (2.5, 8, 2.5)
s.volume(plume.grid(lo, hi, (300, 200, 200)), lo, hi, scale=.6, albedo=.96, g=.5)
s.environment(.01)
s.rect_light((-5, 6, -5), (0, 3, 0), (2, 5), (18, 22, 30))
s.rect_light((5, 5, 2), (0, 2, 0), (1, 4), (14, 10, 7))
s.camera((0, 3.2, 13), (0, 3.0, 0), fov=32)
s.render(720, 1280, 256, noise=.02, verbose=True).denoise().bloom(.08, .03).save("smoke.png")
