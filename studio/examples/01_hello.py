"""The shortest useful scene: three spheres, one light."""
import quetzalli as qz
from quetzalli import geometry as G

s = qz.Scene()
s.add(s.mesh(*G.plane((40, 40))), s.material(base=.35, rough=.4))
ball = s.mesh(*G.sphere(1))
s.add(ball, s.material(base=(.9, .55, .25), metallic=1, rough=.15), G.transform((-2.2, 1, 0)))
s.add(ball, s.material(base=1., trans=1., rough=0., abbe=25), G.transform((0, 1, 0)))
s.add(ball, s.material(base=(.1, .35, .2), rough=.3, coat=1), G.transform((2.2, 1, 0)))
s.environment(.25)
s.rect_light((3, 6, 4), (0, 0, 0), (3, 3), 18)
s.camera((0, 2.2, 10), (0, .9, 0), fov=30)
s.render(960, 540, 256, noise=.02, verbose=True).denoise().save("hello.png")
