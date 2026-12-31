"""Image container: denoising, bloom, tone mapping and OpenEXR/PNG output."""
import struct
import zlib
import numpy as np


class Image:
    def __init__(self, rgb, albedo=None, normal=None, depth=None, moving=None):
        self.rgb, self.albedo, self.normal, self.depth = np.asarray(rgb, np.float32), albedo, normal, depth
        self.moving = moving
        self.meta = {}

    def copy(self, rgb):
        i = Image(rgb, self.albedo, self.normal, self.depth, self.moving)
        i.meta = dict(self.meta)
        return i

    def denoise(self, strength=1.0):
        from .denoise import denoise
        out = denoise(self.rgb, self.albedo, self.normal)
        return self.copy(out if strength >= 1 else self.rgb * (1 - strength) + out * strength)

    def bloom(self, amount=.05, radius=.02, threshold=0.):
        """Energy-preserving multi-scale glare."""
        from scipy.ndimage import gaussian_filter
        src = np.maximum(self.rgb - threshold, 0) if threshold > 0 else self.rgb
        h, w = src.shape[:2]
        acc = np.zeros_like(src)
        k = 3
        for i in range(k):
            s = radius * h * (2.2 ** i) / 2.2
            f = max(1, int(s / 4))
            a = src[:h // f * f, :w // f * f].reshape(h // f, f, w // f, f, 3).mean((1, 3)) if f > 1 else src
            a = gaussian_filter(a, (s / f, s / f, 0), mode="nearest")
            if f > 1:
                a = _resize(a, h, w)
            acc += a / k
        return self.copy(self.rgb + acc * amount if threshold > 0 else self.rgb * (1 - amount) + acc * amount)

    def vignette(self, amount=.2):
        h, w = self.rgb.shape[:2]
        y, x = np.mgrid[0:h, 0:w]
        r = ((x / w - .5) ** 2 + (y / h - .5) ** 2) * 2
        return self.copy(self.rgb * (1 - amount * r[..., None] ** 1.2 * 1.6).astype(np.float32))

    def display(self, exposure=0., look="agx", contrast=1., saturation=1., grain=0., seed=0):
        """Tone-mapped sRGB in 0..1"""
        c = self.rgb * 2. ** exposure
        if look == "agx":
            c = agx(c)
        elif look == "aces":
            c = aces(c)
        elif look != "linear":
            raise ValueError(f"unknown look '{look}'")
        c = np.clip(c, 0, 1)
        if look != "agx":
            c = np.where(c <= .0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-9), 1 / 2.4) - .055)
        if contrast != 1:
            p = .42
            c = np.clip(np.where(c < p, p * np.power(c / p, contrast), 1 - (1 - p) * np.power((1 - c) / (1 - p), contrast)), 0, 1)
        if saturation != 1:
            y = (c @ np.array([.2126, .7152, .0722]))[..., None]
            c = np.clip(y + (c - y) * saturation, 0, 1)
        if grain > 0:
            n = np.random.default_rng(seed).normal(0, 1, c.shape[:2] + (1,))
            c = np.clip(c + n * grain * (.35 + 1 - np.abs(2 * c - 1)) * .5, 0, 1)
        return c.astype(np.float32)

    def u8(self, **k):
        c = self.display(**k)
        d = np.random.default_rng(1).random(c.shape[:2] + (1,)) - .5
        return np.clip(c * 255 + .5 + d, 0, 255).astype(np.uint8)

    def save(self, path, **k):
        """.exr keeps linear radiance plus albedo/normal/depth; .png/.jpg are tone mapped."""
        p = str(path)
        if p.lower().endswith(".exr"):
            ch = {"R": self.rgb[..., 0], "G": self.rgb[..., 1], "B": self.rgb[..., 2]}
            for n, a in (("albedo", self.albedo), ("normal", self.normal)):
                if a is not None:
                    ch.update({f"{n}.{c}": a[..., i] for i, c in enumerate("RGB" if n == "albedo" else "XYZ")})
            if self.depth is not None:
                ch["Z"] = self.depth
            write_exr(p, ch)
        else:
            from PIL import Image as I
            I.fromarray(self.u8(**k)).save(p, **({"quality": 95} if p.lower().endswith(("jpg", "jpeg")) else {}))
        return self


def _resize(a, h, w):
    y = np.clip((np.arange(h) + .5) * a.shape[0] / h - .5, 0, a.shape[0] - 1)
    x = np.clip((np.arange(w) + .5) * a.shape[1] / w - .5, 0, a.shape[1] - 1)
    y0, x0 = np.minimum(y.astype(int), max(a.shape[0] - 2, 0)), np.minimum(x.astype(int), max(a.shape[1] - 2, 0))
    y1, x1 = np.minimum(y0 + 1, a.shape[0] - 1), np.minimum(x0 + 1, a.shape[1] - 1)
    fy, fx = (y - y0)[:, None, None].astype(np.float32), (x - x0)[None, :, None].astype(np.float32)
    return (a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx) * (1 - fy) + (a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx) * fy


def agx(c):
    """AgX base curve (Troy Sobotka's transform, polynomial fit by Benjamin Wrensch). Returns display-encoded values."""
    A = np.array([[.842479062253094, .0423282422610123, .0423756549057051], [.0784335999999992, .878468636469772, .0784336], [.0792237451477643, .0791661274605434, .879142973793104]])
    B = np.array([[1.19687900512017, -.0528968517574562, -.0529716355144438], [-.0980208811401368, 1.15190312990417, -.0980434501171241], [-.0990297440797205, -.0989611768448433, 1.15107367264116]])
    x = np.maximum(c, 0) @ A
    x = np.clip((np.log2(np.maximum(x, 1e-10)) + 12.47393) / (4.026069 + 12.47393), 0, 1)
    x2 = x * x
    x4 = x2 * x2
    x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + .4298 * x2 + .1191 * x - .00232
    return np.clip(x @ B, 0, 1)


def aces(c):
    """ACES RRT+ODT fit (Stephen Hill)."""
    A = np.array([[.59719, .35458, .04823], [.07600, .90834, .01566], [.02840, .13383, .83777]])
    B = np.array([[1.60475, -.53108, -.07367], [-.10208, 1.10813, -.00605], [-.00327, -.07276, 1.07602]])
    v = c @ A.T
    v = (v * (v + .0245786) - .000090537) / (v * (.983729 * v + .4329510) + .238081)
    return v @ B.T


def write_exr(path, channels):
    """Minimal scanline OpenEXR writer (32-bit float, ZIP compression)."""
    names = sorted(channels)
    h, w = channels[names[0]].shape
    s = lambda x: x.encode() + b"\0"
    at = lambda n, t, d: s(n) + s(t) + struct.pack("<i", len(d)) + d
    cl = b"".join(s(n) + struct.pack("<iBBBBii", 2, 0, 0, 0, 0, 1, 1) for n in names) + b"\0"
    box = struct.pack("<4i", 0, 0, w - 1, h - 1)
    hd = struct.pack("<ii", 20000630, 2) + at("channels", "chlist", cl) + at("compression", "compression", b"\3") + at("dataWindow", "box2i", box) + at("displayWindow", "box2i", box)
    hd += at("lineOrder", "lineOrder", b"\0") + at("pixelAspectRatio", "float", struct.pack("<f", 1)) + at("screenWindowCenter", "v2f", struct.pack("<2f", 0, 0)) + at("screenWindowWidth", "float", struct.pack("<f", 1)) + b"\0"
    A = np.stack([np.asarray(channels[n], "<f4") for n in names], 1)       # h, c, w
    blocks = []
    for y in range(0, h, 16):
        raw = np.frombuffer(A[y:y + 16].tobytes(), np.uint8)
        b = np.concatenate([raw[0::2], raw[1::2]]).astype(np.int16)
        d = b.copy()
        d[1:] = (b[1:] - b[:-1] + 128 + 256) & 255
        z = zlib.compress(d.astype(np.uint8).tobytes(), 4)
        if len(z) >= len(raw):
            z = raw.tobytes()
        blocks.append(struct.pack("<ii", y, len(z)) + z)
    off, o = [], len(hd) + 8 * len(blocks)
    for b in blocks:
        off.append(o)
        o += len(b)
    with open(path, "wb") as f:
        f.write(hd + struct.pack(f"<{len(off)}Q", *off) + b"".join(blocks))
