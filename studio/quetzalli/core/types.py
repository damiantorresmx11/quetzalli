"""GPU-side data layout shared by every kernel."""
import warp as wp


@wp.struct
class Instance:
    mesh: wp.uint64
    voff: wp.int32          # offset into the global vertex arrays
    foff: wp.int32          # offset into the global face arrays
    mat: wp.int32
    flags: wp.int32         # 1 camera-visible, 2 casts shadows, 4 smooth normals, 8 moving
    R: wp.mat33             # object -> world
    t: wp.vec3
    Ri: wp.mat33            # world -> object
    tint: wp.vec3


@wp.struct
class Material:
    base: wp.vec3
    back: wp.vec3
    use_back: wp.int32
    use_vcol: wp.int32
    metallic: wp.float32
    rough: wp.float32
    ior: wp.float32
    spec: wp.float32        # multiplier on the dielectric specular lobe
    coat: wp.float32
    coat_rough: wp.float32
    sheen: wp.float32
    sheen_rough: wp.float32
    sheen_col: wp.vec3
    trans: wp.float32       # refractive transmission
    atten: wp.vec3          # Beer-Lambert absorption (1/unit) inside the solid
    thin: wp.float32        # diffuse transmission through thin sheets
    thin_col: wp.vec3
    sss: wp.float32
    sss_r: wp.vec3          # mean free path per channel
    emit: wp.vec3
    irid: wp.float32
    film_nm: wp.float32
    film_ior: wp.float32
    film_var: wp.float32
    emit_vcol: wp.int32     # emission multiplied by the vertex colour
    xray: wp.float32        # weight of a see-through shell that only glows at its outline
    t_base: wp.int32
    t_rough: wp.int32
    t_norm: wp.int32
    t_emit: wp.int32
    nscale: wp.float32
    bump: wp.int32
    bump_s: wp.float32
    bump_f: wp.float32
    disp: wp.float32        # Cauchy B coefficient (um^2)
    grime: wp.float32       # procedural base-colour variation
    grime_f: wp.float32


@wp.struct
class Light:
    kind: wp.int32          # 0 rect, 1 sphere, 2 sun, 3 environment
    p: wp.vec3
    u: wp.vec3
    v: wp.vec3
    n: wp.vec3
    col: wp.vec3
    r: wp.float32           # radius (sphere) or cos(half angle) (sun)
    area: wp.float32
    pmf: wp.float32
    cdf: wp.float32
    vis: wp.int32


@wp.struct
class Texture:
    off: wp.int32
    w: wp.int32
    h: wp.int32


@wp.struct
class Camera:
    o: wp.vec3
    r: wp.vec3
    u: wp.vec3
    f: wp.vec3
    tan: wp.float32
    aspect: wp.float32
    lens: wp.float32
    focus: wp.float32
    blades: wp.int32
    rot: wp.float32
    shift: wp.vec2


@wp.struct
class Medium:
    on: wp.int32
    sigma: wp.float32       # extinction at height y0
    falloff: wp.float32
    y0: wp.float32
    albedo: wp.vec3
    g: wp.float32
    noise: wp.float32
    nfreq: wp.float32
    drift: wp.vec3
    tmax: wp.float32
    grid_on: wp.int32
    glo: wp.vec3
    ghi: wp.vec3
    gn: wp.vec3i
    gsigma: wp.float32
    galbedo: wp.vec3
    gg: wp.float32
    gemit: wp.vec3


@wp.struct
class SceneData:
    tlas: wp.uint64
    n_inst: wp.int32
    n_light: wp.int32
    inst: wp.array(dtype=Instance)
    mats: wp.array(dtype=Material)
    lights: wp.array(dtype=Light)
    N: wp.array(dtype=wp.vec3)
    C: wp.array(dtype=wp.vec3)
    P0: wp.array(dtype=wp.vec3)     # rest position, anchors procedural detail on deforming meshes
    F: wp.array(dtype=wp.vec3i)
    UV: wp.array(dtype=wp.vec2)     # three per face
    texs: wp.array(dtype=Texture)
    texd: wp.array(dtype=wp.vec4)
    env_w: wp.int32
    env_h: wp.int32
    env_rot: wp.float32
    env_scale: wp.float32
    env_pdf_k: wp.float32
    env: wp.array(dtype=wp.vec3)
    env_marg: wp.array(dtype=wp.float32)
    env_cond: wp.array(dtype=wp.float32)
    env_light: wp.int32             # index of the environment light, or -1
    bg_on: wp.int32
    bg0: wp.vec3
    bg1: wp.vec3
    med: Medium
    grid: wp.array(dtype=wp.float32)
    lut: wp.array(dtype=wp.float32)     # GGX directional albedo E(mu, roughness), 32x32
    lutd: wp.array(dtype=wp.float32)    # same with dielectric Fresnel (ior 1.5)
    clamp: wp.float32


@wp.struct
class Paths:
    o: wp.array(dtype=wp.vec3)
    d: wp.array(dtype=wp.vec3)
    T: wp.array(dtype=wp.vec3)
    L: wp.array(dtype=wp.vec3)
    pix: wp.array(dtype=wp.int32)
    rng: wp.array(dtype=wp.uint32)
    seed: wp.array(dtype=wp.uint32)
    idx: wp.array(dtype=wp.uint32)
    pdf: wp.array(dtype=wp.float32)     # solid-angle pdf of the last scattering event, <0: camera
    depth: wp.array(dtype=wp.int32)
    lam: wp.array(dtype=wp.float32)     # hero wavelength in um, negative once it has been applied
    # hit record
    t: wp.array(dtype=wp.float32)
    hi: wp.array(dtype=wp.int32)
    hf: wp.array(dtype=wp.int32)
    hb: wp.array(dtype=wp.vec2)
    # first-hit features
    alb: wp.array(dtype=wp.vec3)
    nrm: wp.array(dtype=wp.vec3)
    dep: wp.array(dtype=wp.float32)
    done: wp.array(dtype=wp.int32)
    dyn: wp.array(dtype=wp.float32)     # 1 when the first hit belongs to a moving object
    # shadow rays
    so: wp.array(dtype=wp.vec3)
    sd: wp.array(dtype=wp.vec3)
    st: wp.array(dtype=wp.float32)
    sc: wp.array(dtype=wp.vec3)
    si: wp.array(dtype=wp.int32)
