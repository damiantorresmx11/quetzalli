"""The complete bird: plumage materials plus scene placement."""
import numpy as np
from . import bird, skeleton
from .common import norm


def materials(s):
    """Structural green comes from a 275 nm film over a metallic base: green face on, blue at grazing angles."""
    g = s.material(vcol=True, metallic=.85, rough=.42, irid=.75, film_nm=275, film_ior=1.5, film_var=.12, bump_freq=2.)
    return dict(green=g, train=g, wing_green=g,
                red=s.material(vcol=True, rough=.6, spec=.5, thin=.35, sheen=.1),
                black=s.material(vcol=True, rough=.42, spec=.8, thin=.08),
                white=s.material(vcol=True, rough=.6, spec=.5, thin=.35),
                core=s.material(vcol=True, rough=.9, spec=.1), legs=s.material(vcol=True, rough=.6),
                bill=s.material(vcol=True, rough=.35, coat=.25, coat_rough=.15, sss=.35, sss_r=(.03, .018, .006)),
                eyes=s.material(vcol=True, rough=.05, spec=0., coat=.7, coat_rough=.01))


class Bird:
    """Keeps the meshes alive between frames so that only the vertices are uploaded again."""

    def __init__(self, scene):
        self.s, self.m, self.o = scene, materials(scene), {}

    def set(self, parts, transform=None):
        for k, p in parts.items():
            if k in self.o:
                self.o[k]["mesh"].move(p.V)
            else:
                self.o[k] = self.s.add(self.s.mesh(p.V, p.F, p.uv, p.C, rest=p.R), self.m[k], moving=True)
            if transform is not None:
                self.o[k]["M"] = np.asarray(transform, float)[None, :3, :4]
        return self


def perched(turn=0., tilt=0., detail=40, tails=None):
    return bird.perch_bird(turn=turn, tilt=tilt, detail=detail, tails=tails)[0]


def tail_sway(t, k=1.):
    """Rest pose of the long tail coverts moved by a light breeze. t in seconds."""
    out = []
    for j, C in enumerate(bird.tail_rest()):
        y = np.linspace(0, 1, len(C))
        C = C.copy()
        L = -C[-1, 1]
        C[:, 2] += k * L * .030 * y ** 2 * np.sin(1.7 * t - 2.6 * y + j * .7)
        C[:, 0] += k * L * .022 * y ** 2 * np.sin(1.3 * t - 2.2 * y + j * 1.1 + 1)
        out.append(C)
    return out
