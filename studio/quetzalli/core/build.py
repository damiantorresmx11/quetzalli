"""Small precomputation kernels: energy LUTs and smooth normals."""
import numpy as np
import warp as wp
from .maths import *
from .bsdf import D_ggx, G1, G2, vndf, fresnel_d

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "fast_math": True})


@wp.kernel
def _k_lut(n: int, spp: int, diel: int, out: wp.array(dtype=wp.float32)):
    k = wp.tid()
    c = wp.max(float(k % n) / float(n - 1), 0.004)
    r = float(k // n) / float(n - 1)
    a = wp.max(r * r, 0.0004)
    wo = vec3(wp.sqrt(1.0 - c * c), 0.0, c)
    s = float(0.0)
    for i in range(spp):
        u = sobol2(wp.uint32(i), wp.uint32(k * 7919 + 13), 0)
        h = vndf(wo, a, u)
        oh = wp.dot(wo, h)
        wi = h * (2.0 * oh) - wo
        if wi[2] > 0.0:
            f = 1.0
            if diel == 1:
                f = fresnel_d(wp.clamp(oh, 0.0, 1.0), 1.0 / 1.5)
            s = s + f * G2(wi[2], c, a) / G1(c, a)
    out[k] = s / float(spp)


_cache = {}


def luts(device):
    key = str(device)
    if key not in _cache:
        r = []
        for d in (0, 1):
            a = wp.zeros(1024, dtype=wp.float32, device=device)
            wp.launch(_k_lut, 1024, inputs=[32, 2048, d, a], device=device)
            r.append(a)
        _cache[key] = r
    return _cache[key]


@wp.kernel
def _k_nzero(n: wp.array(dtype=wp.vec3), o: int):
    n[o + wp.tid()] = vec3(0.0, 0.0, 0.0)


@wp.kernel
def _k_nadd(v: wp.array(dtype=wp.vec3), f: wp.array(dtype=wp.vec3i), n: wp.array(dtype=wp.vec3), voff: int, foff: int):
    t = f[foff + wp.tid()]
    a = v[t[0]]
    c = wp.cross(v[t[1]] - a, v[t[2]] - a)
    wp.atomic_add(n, voff + t[0], c)
    wp.atomic_add(n, voff + t[1], c)
    wp.atomic_add(n, voff + t[2], c)


@wp.kernel
def _k_nnorm(n: wp.array(dtype=wp.vec3), o: int):
    i = o + wp.tid()
    n[i] = wp.normalize(n[i])


def smooth_normals(points, F, N, voff, nv, foff, nf, device):
    wp.launch(_k_nzero, nv, inputs=[N, voff], device=device)
    wp.launch(_k_nadd, nf, inputs=[points, F, N, voff, foff], device=device)
    wp.launch(_k_nnorm, nv, inputs=[N, voff], device=device)
