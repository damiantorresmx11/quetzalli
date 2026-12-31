"""Eighty thousand instances (2.6 billion triangles) under the physical sky."""
import numpy as np
import quetzalli as qz
from quetzalli import geometry as G

rng, n = np.random.default_rng(1), 80000
s = qz.Scene()
s.sun_sky(elevation=12, azimuth=55, turbidity=2.)
x, z = np.meshgrid(np.linspace(-150, 150, 700), np.linspace(-280, 20, 700))
hill = lambda x, z: 9 * (G.fbm2(x * .018, z * .018, 6, 3) - .5) * np.clip((6 - z) / 60, 0, 1)
s.add(s.mesh(np.stack([x, hill(x, z), z], -1).reshape(-1, 3), G.grid_faces(700, 700)[:, ::-1]), s.material(base=(.20, .13, .075), rough=1., grime=.4, grime_freq=.3))
rocks = []
for k in range(4):
    V, F, _ = G.icosphere(.5, 5)
    rocks.append(s.mesh(V * (.65 + .8 * G.fbm3(V * 2.6 + 9 * k, 6, k)[:, None]), F))
p = np.c_[rng.uniform(-110, 110, n), np.zeros(n), 14 - 270 * rng.random(n) ** 1.4]
p[:, 1] = hill(p[:, 0], p[:, 2])
size = .12 + .9 * rng.random(n) ** 7
X = G.frames(p, np.array([0, 1, 0]) + rng.normal(size=(n, 3)) * .5, rng.uniform(0, 6.28, n), size)
stone = s.material(base=(.42, .33, .25), rough=.8, bump="noise", bump_strength=.01, bump_freq=18.)
for k, m in enumerate(rocks):
    s.add(m, stone, X[k::4], tint=np.clip(rng.normal(1, .22, (len(X[k::4]), 1)), .4, 1.6))
s.fog(.0016, falloff=.06, g=.75)
s.camera((0, 3.2, 20), (0, 1.6, 0), fov=34, aperture=.02, focus=14)
print(f"{s.triangles / 1e9:.2f} billion triangles")
s.render(1600, 900, 192, noise=.03, verbose=True).denoise().save("desert.png", exposure=-1.6)
