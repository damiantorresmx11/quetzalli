"""A shelf of swatches covering every lobe of the principled material."""
import numpy as np
import quetzalli as qz
from quetzalli import geometry as G

ROWS = [
    ("gold", [dict(base=(1., .72, .30), metallic=1., rough=r) for r in (.05, .2, .35, .5, .8)]),
    ("plastic", [dict(base=(.05, .20, .50), rough=r) for r in (.05, .2, .35, .5, .8)]),
    ("glass", [dict(base=1., trans=1., rough=0.), dict(base=1., trans=1., rough=.25), dict(base=1., trans=1., rough=0., abbe=12),
               dict(base=1., trans=1., rough=0., atten=(.2, 1.4, 2.6)), dict(base=1., trans=1., rough=0., ior=2.4, abbe=20)]),
    ("film", [dict(base=.35, metallic=1., rough=.18, irid=1., film_nm=n, film_ior=1.45) for n in (180, 270, 360, 450, 540)]),
    ("organic", [dict(base=(.92, .66, .54), rough=.4, sss=1., sss_r=(.10, .035, .017)), dict(base=(.30, .70, .42), rough=.15, coat=.6, sss=1., sss_r=(.10, .22, .14)),
                 dict(base=(.35, .02, .05), rough=.9, sheen=1., sheen_col=(1., .35, .45), sheen_rough=.35, bump="cloth", bump_strength=.006, bump_freq=500.),
                 dict(base=(.95, .60, .32), metallic=1., rough=.16, bump="hammered", bump_strength=.05, bump_freq=5.), dict(base=(.30, .012, .010), rough=.45, coat=1., coat_rough=.02)]),
]
s = qz.Scene()
s.clamp = 30
s.add(s.mesh(*G.plane((60, 60))), s.material(base=.18, rough=.55))
ball = s.mesh(*G.sphere(1, segments=192, rings=96))
for j, (_, row) in enumerate(ROWS):
    for i, m in enumerate(row):
        s.add(ball, s.material(**m), G.transform(((i - 2) * 2.35, 1, 4.6 - j * 2.5)))
s.environment(.35)
s.rect_light((-7, 9, 6), (0, 0, 0), (5, 5), 9)
s.rect_light((9, 6, -6), (0, 1, 0), (3, 7), 11)
s.camera((0, 14, 20), (0, .4, -.1), fov=36)
s.render(1200, 1200, 512, noise=.02, verbose=True).denoise().save("materials.png", contrast=1.1)
