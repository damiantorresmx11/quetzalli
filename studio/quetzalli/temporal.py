"""Temporal stabilisation for animations. Denoise each frame first, then push it here:
reprojection correlates the noise of neighbouring pixels, which image denoisers cannot undo.

The previous frame is reprojected with depth and both cameras, clipped to the local statistics of
the new one and blended in. Static parts of a shot therefore keep gaining samples from frame to
frame, and pixels that belong to moving objects start over."""
import numpy as np
import warp as wp
from .core.types import Camera
from .core.maths import *

wp.set_module_options({"enable_backward": False, "fast_math": True})


@wp.kernel
def _k_blend(W: int, H: int, cur: wp.array(dtype=wp.vec3), dep: wp.array(dtype=wp.float32), dyn: wp.array(dtype=wp.float32),
             hist: wp.array(dtype=wp.vec4), hdep: wp.array(dtype=wp.float32), c: Camera, q: Camera, amin: float, clip: float, out: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    x = i % W
    y = i // W
    col = cur[i]
    # luminance-compressed local statistics
    m = vec3(0.0, 0.0, 0.0)
    s = vec3(0.0, 0.0, 0.0)
    n = float(0.0)
    for b in range(-2, 3):
        for a in range(-2, 3):
            v = cur[wp.clamp(y + b, 0, H - 1) * W + wp.clamp(x + a, 0, W - 1)]
            m = m + v
            s = s + mul(v, v)
            n = n + 1.0
    m = m / n
    s = s / n - mul(m, m)
    sd = vec3(wp.sqrt(wp.max(s[0], 0.0)), wp.sqrt(wp.max(s[1], 0.0)), wp.sqrt(wp.max(s[2], 0.0)))
    sx = (2.0 * (float(x) + 0.5) / float(W) - 1.0) * c.aspect + c.shift[0]
    sy = 1.0 - 2.0 * (float(y) + 0.5) / float(H) + c.shift[1]
    d = wp.normalize(c.f + c.r * (sx * c.tan) + c.u * (sy * c.tan))
    p = c.o + d * dep[i] - q.o
    z = wp.dot(p, q.f)
    k = float(1.0)
    h = vec3(0.0, 0.0, 0.0)
    if z > 0.0 and dyn[i] < 0.5:
        fx = ((wp.dot(p, q.r) / (z * q.tan) - q.shift[0]) / q.aspect + 1.0) * 0.5 * float(W) - 0.5
        fy = (1.0 - (wp.dot(p, q.u) / (z * q.tan) - q.shift[1])) * 0.5 * float(H) - 0.5
        ix = int(wp.floor(fx))
        iy = int(wp.floor(fy))
        if ix >= 0 and iy >= 0 and ix < W - 1 and iy < H - 1:
            fx = fx - float(ix)
            fy = fy - float(iy)
            j = iy * W + ix
            hv = wp.lerp(wp.lerp(hist[j], hist[j + 1], fx), wp.lerp(hist[j + W], hist[j + W + 1], fx), fy)
            hd = wp.lerp(wp.lerp(hdep[j], hdep[j + 1], fx), wp.lerp(hdep[j + W], hdep[j + W + 1], fx), fy)
            pd = wp.length(p)
            if wp.abs(pd - hd) < 0.15 * pd + 0.02 and hv[3] > 0.0:
                w = sd * clip + m * 0.06
                lo = m - w
                hi = m + w
                h = vec3(wp.clamp(hv[0], lo[0], hi[0]), wp.clamp(hv[1], lo[1], hi[1]), wp.clamp(hv[2], lo[2], hi[2]))
                k = wp.max(1.0 / (hv[3] + 1.0), amin)
                k = k + (1.0 - k) * wp.clamp(dyn[i] * 2.0, 0.0, 1.0)
    r = h * (1.0 - k) + col * k
    out[i] = wp.vec4(r[0], r[1], r[2], 1.0 / k)


class Temporal:
    """Feed frames in order: `img = history.push(frame.denoise(), scene)`."""

    def __init__(self, min_alpha=.15, clip=2.5):
        self.a, self.k = min_alpha, clip
        self.h = None

    def push(self, im, scene):
        H, W = im.rgb.shape[:2]
        dev = scene.device
        f = lambda a, t: wp.array(np.ascontiguousarray(a, np.float32).reshape((-1, 3) if t is wp.vec3 else -1), dtype=t, device=dev)
        cam = scene.camera_data(W, H)
        cur, dep, dyn = f(im.rgb, wp.vec3), f(im.depth, wp.float32), f(im.moving, wp.float32)
        if self.h is None or self.h.shape[0] != W * H:
            self.h, self.hd, self.cam = wp.zeros(W * H, dtype=wp.vec4, device=dev), dep, cam
        out = wp.zeros(W * H, dtype=wp.vec4, device=dev)
        wp.launch(_k_blend, W * H, inputs=[W, H, cur, dep, dyn, self.h, self.hd, cam, self.cam, self.a, self.k, out], device=dev)
        self.h, self.hd, self.cam = out, dep, cam
        a = out.numpy().reshape(H, W, 4)
        r = im.copy(a[..., :3])
        r.meta["history"] = float(a[..., 3].mean())
        return r
