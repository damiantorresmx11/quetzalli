"""Intel Open Image Denoise front end (optional dependency: pyoidn).

Runs on the GPU when the bundled CUDA backend is usable and on the CPU otherwise. Albedo and
normal are prefiltered so that depth of field and motion blur stay sharp."""
import numpy as np

_ctx = None


class _Ctx:
    def __init__(self):
        import pyoidn as o
        self.o = o
        self.dev = None
        for kind in (o.OIDN_DEVICE_TYPE_CUDA, o.OIDN_DEVICE_TYPE_CPU):
            if kind == o.OIDN_DEVICE_TYPE_CUDA and not o.Device.is_cuda_available(0):
                continue
            d = o.Device(kind)
            d.commit()
            if d.get_error() is None:
                self.dev, self.kind = d, "cuda" if kind == o.OIDN_DEVICE_TYPE_CUDA else "cpu"
                break
        if self.dev is None:
            raise RuntimeError("Open Image Denoise found no usable device")
        self.buf, self.flt, self.shape = {}, {}, None

    def setup(self, h, w):
        if self.shape == (h, w):
            return
        for f in self.flt.values():
            f.release()
        for b in self.buf.values():
            b.release()
        o, d = self.o, self.dev
        self.buf = {k: o.Buffer(d, h * w * 12) for k in ("color", "albedo", "normal", "output")}
        self.flt = {}
        F = o.OIDN_FORMAT_FLOAT3
        for k in ("albedo", "normal"):
            f = o.Filter(d, "RT")
            f.set_image(k, self.buf[k], F, w, h)
            f.set_image("output", self.buf[k], F, w, h)
            f.commit()
            self.flt[k] = f
        f = o.Filter(d, "RT")
        for k in ("color", "albedo", "normal", "output"):
            f.set_image(k, self.buf[k], F, w, h)
        f.set_bool("hdr", True)
        f.set_bool("cleanAux", True)
        f.commit()
        self.flt["color"] = f
        self.shape = (h, w)
        self.check()

    def check(self):
        e = self.dev.get_error()
        if e:
            raise RuntimeError(f"Open Image Denoise: {e}")


def denoise(rgb, albedo, normal):
    global _ctx
    if _ctx is None:
        try:
            _ctx = _Ctx()
        except ImportError as e:
            raise RuntimeError("denoising needs Open Image Denoise: pip install pyoidn") from e
    c = _ctx
    h, w = rgb.shape[:2]
    c.setup(h, w)
    n = h * w * 12
    for k, a in (("color", np.maximum(rgb, 0)), ("albedo", np.clip(albedo, 0, 1)), ("normal", np.clip(normal, -1, 1))):
        c.buf[k].write(0, n, np.ascontiguousarray(a, np.float32))
    for k in ("albedo", "normal", "color"):
        c.flt[k].execute()
    out = np.empty((h, w, 3), np.float32)
    c.buf["output"].read(0, n, out)
    c.check()
    return out


def device():
    return _ctx.kind if _ctx else None
