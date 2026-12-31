import numpy as np
import pytest
import quetzalli as qz
from quetzalli import geometry as G


def ball(**k):
    s = qz.Scene("cpu")
    o = s.add(s.mesh(*G.sphere(1)), s.material(base=.6, **k))
    s.add(s.mesh(*G.plane((30, 30), center=(0, -1, 0))), s.material(base=.4))
    s.environment(.3)
    s.rect_light((3, 4, 3), (0, 0, 0), (2, 2), 15)
    s.camera((0, 1, 6), (0, 0, 0), fov=30)
    return s, o


def test_seed_makes_renders_reproducible():
    s, _ = ball()
    a, b = s.render(40, 40, 4).rgb, s.render(40, 40, 4).rgb
    assert np.array_equal(a, b)
    assert not np.array_equal(a, qz.Renderer(s, 40, 40, seed=1).render(4).rgb)


def test_instances_match_baked_geometry():
    r = np.random.default_rng(0)
    X = G.frames(np.c_[r.uniform(-2, 2, 30), r.uniform(-.5, 1, 30), r.uniform(-2, 1, 30)], np.tile([0, 1., 0], (30, 1)), r.uniform(0, 6, 30), r.uniform(.2, .5, 30))
    part = G.icosphere(1, 2) + (np.array([[.3, .6, .4]]),)
    out = []
    for baked in (False, True):
        s, _ = ball()
        m = s.material(vcol=True)
        if baked:
            s.add(s.mesh(*G.bake(part, X)), m)
        else:
            s.add(s.mesh(part[0], part[1], None, np.broadcast_to(part[3], part[0].shape)), m, X)
        out.append(s.render(48, 48, 32).rgb)
    assert np.abs(out[0] - out[1]).mean() < 2e-3


def test_moving_a_mesh_equals_building_it_there():
    s, o = ball()
    V = o["mesh"].V.copy()
    s.render(16, 16, 1)
    o["mesh"].move(V * .7 + (.4, .2, 0))
    a = s.render(40, 40, 16).rgb
    s2, o2 = ball()
    o2["mesh"].move(V * .7 + (.4, .2, 0))
    assert np.abs(a - s2.render(40, 40, 16).rgb).mean() < 1e-3


def test_adaptive_sampling_is_unbiased_and_cheaper():
    s, _ = ball()
    ref = s.render(64, 64, 512).rgb
    im = qz.Renderer(s, 64, 64).render(512, noise=.02)
    assert im.meta["spp"] < 480
    assert abs(im.rgb.mean() / ref.mean() - 1) < .01


def test_temporal_history_reduces_noise():
    s, _ = ball()
    ref = s.render(48, 48, 1024).rgb
    h, e = qz.Temporal(), []
    for i in range(10):
        im = h.push(qz.Renderer(s, 48, 48, seed=i).render(4), s)
        e.append(np.abs(im.rgb - ref).mean())
    assert e[-1] < .6 * e[0]
    assert im.meta["history"] > 6


def test_smoke_volume_absorbs_and_scatters():
    s, _ = ball()
    a = s.render(32, 32, 64).rgb.mean()
    s.volume(np.ones((8, 8, 8)), (-1.5, -1, 1.2), (1.5, 1.5, 2.5), scale=1.5, albedo=.0)
    assert s.render(32, 32, 64).rgb.mean() < a * .8


def test_closed_form_fog_equals_ratio_tracking():
    v = []
    for n in (0., 1e-6):
        s, _ = ball()
        s.fog(.08, falloff=.4, height=-1, noise=n, albedo=.9, max_distance=200)
        v.append(qz.Renderer(s, 32, 32).render(1024).rgb.mean())
    assert abs(v[0] / v[1] - 1) < .015


def test_denoiser():
    pytest.importorskip("pyoidn")
    s, _ = ball()
    ref = s.render(96, 96, 1024).rgb
    im = s.render(96, 96, 8)
    assert np.abs(im.denoise().rgb - ref).mean() < .5 * np.abs(im.rgb - ref).mean()


def test_exr_roundtrip(tmp_path):
    exr = pytest.importorskip("OpenEXR")
    s, _ = ball()
    im = s.render(37, 21, 2)
    p = str(tmp_path / "a.exr")
    im.save(p)
    with exr.File(p, separate_channels=True) as f:
        assert np.array_equal(f.channels()["R"].pixels, im.rgb[..., 0])
        assert np.array_equal(f.channels()["normal.Y"].pixels, im.normal[..., 1].astype(np.float32))


def test_sky_is_physical():
    noon, _, sun = qz.sky.bake(60, size=(128, 64))
    assert noon[2, :, 2].mean() > 2 * noon[2, :, 0].mean()          # blue zenith
    low = qz.sky.bake(1, size=(128, 64))[2]
    assert low[2] / low[0] < .1 * sun[2] / sun[0]                    # red sun near the horizon
    assert np.isfinite(noon).all() and (noon >= 0).all()


def test_errors_are_helpful():
    s = qz.Scene("cpu")
    with pytest.raises(TypeError, match="unknown material"):
        s.material(roughnes=.2)
    with pytest.raises(ValueError, match="camera"):
        s.render(8, 8, 1)
    with pytest.raises(ValueError, match="out of range"):
        s.mesh([[0, 0, 0]], [[0, 1, 2]])


def test_subdivision_converges_and_keeps_topology():
    V, F, _ = G.box((1, 1, 1))
    ix, F, _ = G.weld(V, F)
    V2, F2 = G.subdivide(V[ix], F, 3)
    assert len(F2) == len(F) * 64
    assert len(V2) - len(F2) * 3 // 2 + len(F2) == 2                  # Euler characteristic
    assert np.abs(V2).max() < .5


def test_xray_shell_shows_what_is_inside_and_glows_at_the_outline():
    from quetzalli import geometry as G
    s = qz.Scene("cpu")
    V, F, uv = G.sphere(1., segments=48, rings=24)[:3]
    s.add(s.mesh(V * .4, F), s.material(base=0., spec=0., emit=(1, 0, 0)))
    s.add(s.mesh(V, F), s.material(base=(0, 0, 1), xray=1.), shadow=False)
    s.camera((0, 0, 6), (0, 0, 0), 25)
    r = qz.Renderer(s, 64, 64, max_depth=6).render(16).rgb
    assert r[32, 32, 0] > .9 and r[32, 32, 2] < .1                  # the core is visible through the shell
    x = np.arange(64)
    assert r[32, :, 2].max() > .5 and abs(int(r[32, :, 2].argmax()) - 32) > 18


def test_vertex_colours_can_drive_emission():
    s = qz.Scene("cpu")
    V = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    s.add(s.mesh(V, [[0, 1, 2], [0, 2, 3]], colors=np.tile([.2, .5, .1], (4, 1))), s.material(base=0., spec=0., emit=2., emit_vcol=True))
    s.camera((0, 0, 4), (0, 0, 0), 20)
    np.testing.assert_allclose(qz.Renderer(s, 16, 16).render(4).rgb[8, 8], [.4, 1., .2], rtol=1e-3)
