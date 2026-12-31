"""Vector maths, noise and the padded Owen-scrambled Sobol sampler."""
import warp as wp

vec2, vec3 = wp.vec2, wp.vec3
PI = 3.14159265359
INV_PI = 0.31830988618


@wp.func
def mul(a: wp.vec3, b: wp.vec3):
    return wp.cw_mul(a, b)


@wp.func
def maxc(a: wp.vec3):
    return wp.max(a[0], wp.max(a[1], a[2]))


@wp.func
def lum(a: wp.vec3):
    return 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2]


@wp.func
def one():
    return vec3(1.0, 1.0, 1.0)


@wp.func
def expv(a: wp.vec3):
    return vec3(wp.exp(a[0]), wp.exp(a[1]), wp.exp(a[2]))


@wp.func
def sqr(x: float):
    return x * x


@wp.func
def sstep(a: float, b: float, x: float):
    t = wp.clamp((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@wp.func
def tangent(n: wp.vec3):
    # Duff et al. 2017, "Building an Orthonormal Basis, Revisited"
    s = wp.where(n[2] >= 0.0, 1.0, -1.0)
    a = -1.0 / (s + n[2])
    return vec3(1.0 + s * n[0] * n[0] * a, s * n[0] * n[1] * a, -s * n[0])


@wp.func
def to_world(v: wp.vec3, n: wp.vec3):
    t = tangent(n)
    return t * v[0] + wp.cross(n, t) * v[1] + n * v[2]


@wp.func
def to_local(v: wp.vec3, n: wp.vec3):
    t = tangent(n)
    return vec3(wp.dot(v, t), wp.dot(v, wp.cross(n, t)), wp.dot(v, n))


@wp.func
def cos_hemi(u: wp.vec2):
    r = wp.sqrt(u[0])
    a = 2.0 * PI * u[1]
    return vec3(r * wp.cos(a), r * wp.sin(a), wp.sqrt(wp.max(0.0, 1.0 - u[0])))


@wp.func
def sphere_dir(u: wp.vec2):
    z = 1.0 - 2.0 * u[0]
    r = wp.sqrt(wp.max(0.0, 1.0 - z * z))
    a = 2.0 * PI * u[1]
    return vec3(r * wp.cos(a), r * wp.sin(a), z)


# ---------------------------------------------------------------- hashing
@wp.func
def hash_u(x: wp.uint32):
    h = x
    h = (h ^ (h >> wp.uint32(16))) * wp.uint32(0x7feb352d)
    h = (h ^ (h >> wp.uint32(15))) * wp.uint32(0x846ca68b)
    return h ^ (h >> wp.uint32(16))


@wp.func
def hash_c(a: wp.uint32, b: wp.uint32):
    return hash_u(a ^ (b * wp.uint32(0x9e3779b9) + wp.uint32(0x7f4a7c15)))


@wp.func
def u2f(x: wp.uint32):
    return wp.min(float(x >> wp.uint32(8)) * 5.9604645e-08, 0.99999994)


@wp.func
def rand(state: wp.uint32):
    """PCG step for unstructured dimensions (random walks, delta tracking)."""
    s = state * wp.uint32(747796405) + wp.uint32(2891336453)
    w = ((s >> ((s >> wp.uint32(28)) + wp.uint32(4))) ^ s) * wp.uint32(277803737)
    return u2f((w >> wp.uint32(22)) ^ w), s


@wp.func
def rev_bits(v: wp.uint32):
    x = v
    x = ((x >> wp.uint32(1)) & wp.uint32(0x55555555)) | ((x & wp.uint32(0x55555555)) << wp.uint32(1))
    x = ((x >> wp.uint32(2)) & wp.uint32(0x33333333)) | ((x & wp.uint32(0x33333333)) << wp.uint32(2))
    x = ((x >> wp.uint32(4)) & wp.uint32(0x0F0F0F0F)) | ((x & wp.uint32(0x0F0F0F0F)) << wp.uint32(4))
    x = ((x >> wp.uint32(8)) & wp.uint32(0x00FF00FF)) | ((x & wp.uint32(0x00FF00FF)) << wp.uint32(8))
    return (x >> wp.uint32(16)) | (x << wp.uint32(16))


@wp.func
def owen(v: wp.uint32, seed: wp.uint32):
    """Hash-based Owen scrambling (Burley 2020, Laine-Karras permutation)."""
    x = rev_bits(v)
    x = x ^ (x * wp.uint32(0x3d20adea))
    x = x + seed
    x = x * ((seed >> wp.uint32(16)) | wp.uint32(1))
    x = x ^ (x * wp.uint32(0x05526c56))
    x = x ^ (x * wp.uint32(0x53a22864))
    return rev_bits(x)


@wp.func
def sobol2(idx: wp.uint32, seed: wp.uint32, dim: int):
    """2D Sobol point, independently shuffled and scrambled per dimension pair."""
    s = hash_c(seed, wp.uint32(dim))
    i = owen(idx, s)
    x = rev_bits(i)
    y = wp.uint32(0)
    v = wp.uint32(0x80000000)
    k = i
    while k != wp.uint32(0):
        if (k & wp.uint32(1)) != wp.uint32(0):
            y = y ^ v
        k = k >> wp.uint32(1)
        v = v ^ (v >> wp.uint32(1))
    return vec2(u2f(owen(x, hash_c(s, wp.uint32(1)))), u2f(owen(y, hash_c(s, wp.uint32(2)))))


# ---------------------------------------------------------------- noise
@wp.func
def h3(x: int, y: int, z: int):
    return u2f(hash_u(wp.uint32(x) * wp.uint32(374761393) + wp.uint32(y) * wp.uint32(668265263) + wp.uint32(z) * wp.uint32(1274126177)))


@wp.func
def vnoise(p: wp.vec3):
    ix = int(wp.floor(p[0]))
    iy = int(wp.floor(p[1]))
    iz = int(wp.floor(p[2]))
    fx = p[0] - wp.floor(p[0])
    fy = p[1] - wp.floor(p[1])
    fz = p[2] - wp.floor(p[2])
    fx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    fy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    fz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0)
    a = wp.lerp(wp.lerp(h3(ix, iy, iz), h3(ix + 1, iy, iz), fx), wp.lerp(h3(ix, iy + 1, iz), h3(ix + 1, iy + 1, iz), fx), fy)
    b = wp.lerp(wp.lerp(h3(ix, iy, iz + 1), h3(ix + 1, iy, iz + 1), fx), wp.lerp(h3(ix, iy + 1, iz + 1), h3(ix + 1, iy + 1, iz + 1), fx), fy)
    return wp.lerp(a, b, fz)


@wp.func
def fbm(p: wp.vec3):
    return vnoise(p) * 0.5 + vnoise(p * 2.03 + vec3(7.1, 3.3, 1.7)) * 0.25 + vnoise(p * 4.07 + vec3(1.9, 8.1, 5.3)) * 0.125 + vnoise(p * 8.21) * 0.0625


@wp.func
def worley(p: wp.vec3):
    ix = int(wp.floor(p[0]))
    iy = int(wp.floor(p[1]))
    iz = int(wp.floor(p[2]))
    f = p - vec3(float(ix), float(iy), float(iz))
    best = float(9.0)
    for x in range(-1, 2):
        for y in range(-1, 2):
            for z in range(-1, 2):
                a = ix + x
                b = iy + y
                c = iz + z
                q = vec3(float(x) + h3(a, b, c), float(y) + h3(a + 57, b, c), float(z) + h3(a, b + 113, c)) - f
                best = wp.min(best, wp.dot(q, q))
    return wp.sqrt(best)
