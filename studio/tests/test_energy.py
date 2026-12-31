"""White furnace: a non-absorbing object inside a uniform environment must disappear."""
import numpy as np
import pytest
import quetzalli as qz
from quetzalli import geometry as G


def furnace(spp=256, depth=64, **mat):
    s = qz.Scene("cpu")
    s.environment(1.0)
    s.add(s.mesh(*G.sphere(1, segments=128, rings=64)), s.material(**mat))
    s.camera((0, 0, 8), (0, 0, 0), fov=9)
    im = qz.Renderer(s, 32, 32, max_depth=depth).render(spp)
    return im.rgb.mean((0, 1))


CASES = {
    "diffuse": (dict(base=1., spec=0), .01),
    "metal smooth": (dict(base=1., metallic=1., rough=.05), .015),
    "metal mid": (dict(base=1., metallic=1., rough=.5), .02),
    "metal rough": (dict(base=1., metallic=1., rough=1.), .03),
    "plastic smooth": (dict(base=1., rough=.1), .03),
    "plastic rough": (dict(base=1., rough=.7), .03),
    "coated": (dict(base=1., rough=.6, coat=1., coat_rough=.1), .06),
    "glass smooth": (dict(base=1., trans=1., rough=0.), .015),
    "glass rough": (dict(base=1., trans=1., rough=.4), .08),   # single-scattering microfacets lose a few percent
    "leaf": (dict(base=1., thin=.5, spec=0), .01),
}


@pytest.mark.parametrize("name", CASES)
def test_white_furnace(name):
    mat, tol = CASES[name]
    v = furnace(**mat)
    assert np.all(np.abs(v - 1) < tol), f"{name}: {v}"


def test_never_gains_energy():
    for r in (.0, .3, .6, 1.):
        for m in (0., .5, 1.):
            assert furnace(64, base=.9, rough=r, metallic=m, coat=.5, sheen=.3).max() < 1.05


def test_subsurface_albedo_matches_base():
    """On a slab much larger than the mean free path, SSS reflects `base`."""
    for b in (.3, .8):
        s = qz.Scene("cpu")
        s.environment(1.0)
        s.add(s.mesh(*G.sphere(1, segments=128, rings=64)), s.material(base=b, spec=0, sss=1., sss_r=(.01, .01, .01)))
        s.camera((0, 0, 8), (0, 0, 0), fov=4)
        im = qz.Renderer(s, 16, 16, max_depth=16, sss_steps=512).render(256)
        assert abs(im.rgb.mean() - b) < .06, im.rgb.mean()


def test_dispersion_keeps_white_balance():
    v = furnace(4096, base=1., trans=1., rough=0., abbe=30.)
    assert np.all(np.abs(v - 1) < .03), v
