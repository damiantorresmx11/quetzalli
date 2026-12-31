"""A resplendent quetzal in a cloud forest: about 30 million triangles, volumetric light, thin-film feathers."""
import sys
from pathlib import Path

import numpy as np
import quetzalli as qz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.assets import forest, quetzal                 # noqa: E402

direction = lambda az, el: np.array([np.sin(np.radians(az)) * np.cos(np.radians(el)), np.sin(np.radians(el)), np.cos(np.radians(az)) * np.cos(np.radians(el))])
eye, sun = direction(52, 1.5), direction(250, 42)

s = qz.Scene()
s.clamp = 10
mats, _ = forest.cloud_forest(s, view=-eye, seed=3, canopy=1500, mid=1500, clear=45, near=False, gap=lambda p: np.linalg.norm(p - np.outer(p @ sun, sun), axis=1) > 20)
forest.canopy_mask(s, sun, cover=.85, wells=[((0, 0, 0), 9)])
limb, moss = forest.perch(3)
s.add(s.mesh(*limb), mats["bark"])
s.add(s.mesh(*forest.moss_on(limb, moss, 26000)), mats["moss"])
quetzal.Bird(s).set(quetzal.perched(turn=14, tilt=2))
s.environment(qz.sky.bake(48, turbidity=2., size=(512, 256))[0], scale=.6)
s.sun(sun, (520, 400, 250), angle=.8)
s.rect_light(eye * 20 + (4, 11, 0), (0, 0, 0), (8, 8), 20)
s.fog(.0035, falloff=.03, height=45, albedo=.97, g=.72, noise=.7, noise_freq=.035, max_distance=700)
s.camera((0, -.2, 0) + eye * 22, (0, -.2, 0), fov=20, aperture=.15, focus=21.3)
im = qz.Renderer(s, 1080, 1920, max_depth=6).render(256, verbose=True)
im.denoise().bloom(.07, .03).save("quetzal.png", exposure=-1, contrast=1.08, saturation=1.08)
