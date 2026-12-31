"""Cornell box with a glass and a gold sphere."""
import quetzalli as qz
from quetzalli import geometry as G

s = qz.Scene()
white, red, green = (s.material(base=c, spec=0) for c in ((.73, .73, .73), (.63, .06, .05), (.14, .45, .09)))
walls = [(white, (-1, 0, 1), (1, 0, 1), (1, 0, -1), (-1, 0, -1)), (white, (-1, 2, -1), (1, 2, -1), (1, 2, 1), (-1, 2, 1)),
         (white, (-1, 0, -1), (1, 0, -1), (1, 2, -1), (-1, 2, -1)), (red, (-1, 0, 1), (-1, 0, -1), (-1, 2, -1), (-1, 2, 1)),
         (green, (1, 0, -1), (1, 0, 1), (1, 2, 1), (1, 2, -1))]
for m, *corners in walls:
    s.add(s.mesh(*G.quad(*corners), smooth=False), m)
ball = s.mesh(*G.sphere(.4))
s.add(ball, s.material(base=1., trans=1., rough=0.), G.transform((.42, .4, .3)))
s.add(ball, s.material(base=(.95, .7, .3), metallic=1., rough=.2), G.transform((-.42, .4, -.25)))
s.rect_light((0, 1.999, 0), (0, 0, 0), (.6, .6), 18, visible=True, up=(0, 0, 1))
s.camera((0, 1, 5), (0, 1, 0), fov=28)
s.render(800, 800, 1024, noise=.015, verbose=True).denoise().save("cornell.png")
