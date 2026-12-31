"""Cross-check against Mitsuba 3 (skipped when it is not installed).

Each scene is described twice, once per renderer. The images are compared after block averaging,
which removes Monte Carlo noise but keeps any systematic difference in light transport."""
import numpy as np
import pytest
import quetzalli as qz
from quetzalli import geometry as G

mi = pytest.importorskip("mitsuba")
mi.set_variant("scalar_rgb")
T = mi.ScalarTransform4f
R = 48


def rgb(*c):
    return {"type": "rgb", "value": list(map(float, c))}


def quad(s, m, *p):
    s.add(s.mesh(*G.quad(*p), smooth=False), m)


def mquad(p, b):
    """A Mitsuba rectangle through four corners a, b, c, d."""
    a, b1, c, d = (np.array(x, float) for x in p)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 3] = (b1 - a) / 2, (d - a) / 2, (a + c) / 2
    n = np.cross(M[:3, 0], M[:3, 1])
    M[:3, 2] = n / np.linalg.norm(n)
    return {"type": "rectangle", "to_world": T(M.tolist()), "bsdf": b}


ROOM = [((-1, 0, 1), (1, 0, 1), (1, 0, -1), (-1, 0, -1)), ((-1, 2, -1), (1, 2, -1), (1, 2, 1), (-1, 2, 1)), ((-1, 0, -1), (1, 0, -1), (1, 2, -1), (-1, 2, -1)),
        ((-1, 0, 1), (-1, 0, -1), (-1, 2, -1), (-1, 2, 1)), ((1, 0, -1), (1, 0, 1), (1, 2, 1), (1, 2, -1))]
COL = [(.73, .73, .73)] * 3 + [(.63, .06, .05), (.14, .45, .09)]


def msensor(eye, at, fov):
    return {"type": "perspective", "fov": fov, "fov_axis": "y", "to_world": T().look_at(origin=list(eye), target=list(at), up=[0, 1, 0]),
            "film": {"type": "hdrfilm", "width": R, "height": R, "rfilter": {"type": "tent"}, "pixel_format": "rgb"}, "sampler": {"type": "independent"}}


def blocks(a, k=6):
    return a.reshape(R // k, k, R // k, k, 3).mean((1, 3))


def compare(qs, md, spp=(1024, 512), integ=None, tol=.02, worst=.10, depth=12):
    md = {"type": "scene", "integrator": integ or {"type": "path", "max_depth": depth + 1, "rr_depth": 100}, **md}
    ref = blocks(np.array(mi.render(mi.load_dict(md), spp=spp[1])))
    im = qz.Renderer(qs, R, R, max_depth=depth).render(spp[0])
    got = blocks(im.rgb)
    e = np.abs(got - ref) / (ref + .05 * ref.mean())
    bias = got.mean() / ref.mean() - 1
    print(f"\n  bias {bias:+.4f}  mean |rel| {e.mean():.4f}  worst block {e.max():.4f}")
    assert abs(bias) < tol and e.mean() < tol * 1.5 and e.max() < worst


def cornell(extra=lambda s: None):
    s = qz.Scene("cpu")
    for p, c in zip(ROOM, COL):
        quad(s, s.material(base=c, spec=0), *p)
    s.rect_light((0, 1.9999, 0), (0, 0, 0), (.6, .6), 18, visible=True, up=(0, 0, 1))
    s.camera((0, 1, 5), (0, 1, 0), fov=32)
    d = {f"w{i}": mquad(p, {"type": "diffuse", "reflectance": rgb(*c)}) for i, (p, c) in enumerate(zip(ROOM, COL))}
    # our area lights are pure emitters that do not occlude, so give Mitsuba's the ceiling colour
    d["l"] = {**mquad(((-.3, 1.9999, -.3), (.3, 1.9999, -.3), (.3, 1.9999, .3), (-.3, 1.9999, .3)), {"type": "diffuse", "reflectance": rgb(*COL[1])}), "emitter": {"type": "area", "radiance": rgb(18, 18, 18)}}
    d["sensor"] = msensor((0, 1, 5), (0, 1, 0), 32)
    return s, d


def test_cornell_diffuse():
    s, d = cornell()
    s.add(s.mesh(*G.box((.6, 1.2, .6)), smooth=False), s.material(base=.73, spec=0), G.transform((-.33, .6, -.3), G.rotation((0, 1, 0), 18)))
    d["b"] = {"type": "cube", "to_world": T().translate([-.33, .6, -.3]).rotate([0, 1, 0], 18).scale([.3, .6, .3]), "bsdf": {"type": "diffuse", "reflectance": rgb(.73, .73, .73)}}
    compare(s, d)


def test_cornell_glass_caustic():
    s, d = cornell()
    s.add(s.mesh(*G.sphere(.45, segments=192, rings=96)), s.material(base=1., trans=1., rough=.3), G.transform((.3, .45, .2)))
    d["b"] = {"type": "sphere", "center": [.3, .45, .2], "radius": .45, "bsdf": {"type": "roughdielectric", "distribution": "ggx", "alpha": .09, "int_ior": 1.5, "ext_ior": 1.0}}
    compare(s, d, spp=(4096, 2048), worst=.2, tol=.025)


def test_metal_environment():
    """GGX conductor lit only by an importance-sampled lat-long map with a small bright spot."""
    h, w = 512, 1024      # fine enough for the two texel-centre conventions to agree
    e = np.full((h, w, 3), .3, np.float32)
    e[96:144, 640:704] = (60, 50, 40)
    s = qz.Scene("cpu")
    s.environment(e)
    s.add(s.mesh(*G.sphere(1, segments=192, rings=96)), s.material(base=1., metallic=1., rough=.2))
    s.add(s.mesh(*G.plane((40, 40), center=(0, -1, 0))), s.material(base=.5, spec=0))
    s.camera((0, 1, 6), (0, 0, 0), fov=30)
    # Mitsuba puts u = 0 where we put u = 0.5
    m = np.roll(e, w // 2, 1)
    d = {"env": {"type": "envmap", "bitmap": mi.Bitmap(m)},
         "b": {"type": "sphere", "radius": 1.0, "bsdf": {"type": "roughconductor", "distribution": "ggx", "alpha": .2 ** 2, "material": "none", "specular_reflectance": rgb(1, 1, 1)}},
         "g": {**mquad(((-20, -1, 20), (20, -1, 20), (20, -1, -20), (-20, -1, -20)), {"type": "diffuse", "reflectance": rgb(.5, .5, .5)})},
         "sensor": msensor((0, 1, 6), (0, 0, 0), 30)}
    compare(s, d, spp=(2048, 2048), tol=.02, worst=.2)


def test_homogeneous_fog():
    """Multiple scattering in a uniform medium with a sphere light."""
    s = qz.Scene("cpu")
    s.add(s.mesh(*G.sphere(.5, segments=128, rings=64)), s.material(base=.6, spec=0))
    s.add(s.mesh(*G.plane((60, 60), center=(0, -.5, 0))), s.material(base=.4, spec=0))
    s.sphere_light((1.5, 2, 1), .2, 60, visible=True)
    s.fog(.15, albedo=.9, g=.5, max_distance=1e6)
    s.camera((0, .5, 5), (0, .3, 0), fov=40)
    med = {"type": "homogeneous", "albedo": .9, "sigma_t": .15, "phase": {"type": "hg", "g": .5}}
    d = {"b": {"type": "sphere", "radius": .5, "bsdf": {"type": "diffuse", "reflectance": rgb(.6, .6, .6)}, "exterior": {"type": "ref", "id": "fog"}},
         "g": {**mquad(((-30, -.5, 30), (30, -.5, 30), (30, -.5, -30), (-30, -.5, -30)), {"type": "diffuse", "reflectance": rgb(.4, .4, .4)}), "exterior": {"type": "ref", "id": "fog"}},
         "l": {"type": "sphere", "center": [1.5, 2, 1], "radius": .2, "emitter": {"type": "area", "radiance": rgb(60, 60, 60)}, "bsdf": {"type": "diffuse", "reflectance": rgb(0, 0, 0)}, "exterior": {"type": "ref", "id": "fog"}}}
    sn = msensor((0, .5, 5), (0, .3, 0), 40)
    sn["medium"] = {"type": "ref", "id": "fog"}
    compare(s, {"fog": med, **d, "sensor": sn}, integ={"type": "volpathmis", "max_depth": 13, "rr_depth": 100}, tol=.03, worst=.2)
