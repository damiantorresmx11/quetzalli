// Quetzalli web path tracer. Quantised 8-wide BVH, glTF materials, next-event estimation with MIS.
struct Cfg {
  lo: vec3f, step: f32, eye: vec3f, frame: u32, r: vec3f, w: u32, u: vec3f, h: u32, f: vec3f, tan: f32,
  y0: u32, bounces: u32, lens: f32, focus: f32, stride: u32, uvAt: u32, colAt: u32, preset: u32,
  center: vec3f, radius: f32, floorY: f32, floorOn: u32, lights: u32, eps: f32,
  L: array<vec4f, 6>,          // direction + cos(half angle), radiance
};
struct Mat {
  base: vec3f, alpha: f32, emit: vec3f, metal: f32, rough: f32, ior: f32, trans: f32, cutoff: f32,
  coat: f32, coatRough: f32, irid: f32, film: f32, sigma: vec3f, dt: f32, tBase: i32, tOrm: i32, tNorm: i32, tEmit: i32,
  uv: vec4f, dtCol: vec3f, nScale: f32, flags: u32, filmIor: f32, p0: f32, p1: f32, sheen: vec3f, sheenRough: f32,   // flags: 1 needs an any-hit test, 2 unlit, 4 solid glass
};
@group(0) @binding(0) var<uniform> C: Cfg;
@group(0) @binding(1) var<storage, read> N: array<u32>;
@group(0) @binding(2) var<storage, read> T: array<u32>;
@group(0) @binding(3) var<storage, read> A: array<u32>;
@group(0) @binding(4) var<storage, read> M: array<Mat>;
@group(0) @binding(5) var<storage, read_write> O: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> G: array<vec4f>;
@group(0) @binding(7) var TX: texture_2d_array<f32>;
@group(0) @binding(8) var SM: sampler;
const PI = 3.14159265;
fn lin(c: vec3f) -> vec3f { return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)); }
fn uvOf(i: u32, m: u32, u: f32, v: f32) -> vec2f {
  let k = i * C.stride + C.uvAt; let r = M[m].uv;
  return r.xy + r.zw * (unpack2x16unorm(A[k]) * (1.0 - u - v) + unpack2x16unorm(A[k + 1u]) * u + unpack2x16unorm(A[k + 2u]) * v);
}
// alpha masks and glass: decides whether a ray stops here
fn solid(i: u32, u: f32, v: f32, any: bool) -> bool {
  let m = T[i * 5u + 4u] >> 16u; var a = M[m].alpha;
  if (M[m].cutoff != 0.0) {
    if (M[m].tBase >= 0 && C.uvAt > 0u) { a *= textureSampleLevel(TX, SM, uvOf(i, m, u, v), M[m].tBase, 0.0).a; }
    if (M[m].cutoff > 0.0) { if (a < M[m].cutoff) { return false; } } else if (rnd() >= a) { return false; }
  }
  return !(any && rnd() < M[m].trans * 0.85);
}
struct Hit { t: f32, id: u32, u: f32, v: f32 };
var<private> seed: u32;
fn rnd() -> f32 { seed = seed * 747796405u + 2891336453u; let w = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u; return f32((w >> 22u) ^ w) * 2.3283064e-10; }
fn by(w: u32, i: u32) -> u32 { return (N[w + (i >> 2u)] >> ((i & 3u) * 8u)) & 255u; }
fn vtx(i: u32, k: u32) -> vec3f {
  let b = i * 5u; let h = k * 3u;
  var q: vec3u;
  for (var a = 0u; a < 3u; a++) { let j = h + a; q[a] = (T[b + (j >> 1u)] >> ((j & 1u) * 16u)) & 65535u; }
  return C.lo + vec3f(q) * C.step;
}
fn trace(o: vec3f, d: vec3f, tmax: f32, any: bool) -> Hit {
  let sd = select(d, vec3f(1e-12), abs(d) < vec3f(1e-12));
  let id = 1.0 / sd;
  var hit = Hit(tmax, 0xffffffffu, 0.0, 0.0);
  var st: array<u32, 48>; var sn: array<f32, 48>;
  var sp = 1i; st[0] = 0u; sn[0] = 0.0;
  while (sp > 0) {
    sp--;
    if (sn[sp] > hit.t) { continue; }
    let b = st[sp] * 20u;
    let p = vec3f(bitcast<f32>(N[b]), bitcast<f32>(N[b + 1u]), bitcast<f32>(N[b + 2u]));
    let e = vec3i(extractBits(i32(N[b + 3u]), 0u, 8u), extractBits(i32(N[b + 3u]), 8u, 8u), extractBits(i32(N[b + 3u]), 16u, 8u));
    let s = bitcast<vec3f>(vec3u(e + 127) << vec3u(23u)) * id;
    let c = (p - o) * id;
    let child = N[b + 4u]; let tb = N[b + 5u];
    let base = sp;
    for (var i = 0u; i < 8u; i++) {
      let m = by(b + 6u, i);
      if (m == 0u) { continue; }
      let l = vec3f(vec3u(by(b + 8u, i), by(b + 10u, i), by(b + 12u, i))) * s + c;
      let g = vec3f(vec3u(by(b + 14u, i), by(b + 16u, i), by(b + 18u, i))) * s + c;
      let a0 = min(l, g); let a1 = max(l, g);
      let t0 = max(max(a0.x, a0.y), max(a0.z, 0.0)); let t1 = min(min(a1.x, a1.y), min(a1.z, hit.t)) * 1.0000004;
      if (t0 > t1) { continue; }
      if ((m & 128u) != 0u) {
        var j = sp;
        while (j > base && sn[j - 1] < t0) { st[j] = st[j - 1]; sn[j] = sn[j - 1]; j--; }
        st[j] = child + (m & 127u); sn[j] = t0; sp++;
      } else {
        let f = tb + (m & 31u);
        for (var k = f; k < f + (m >> 5u); k++) {
          let v0 = vtx(k, 0u); let e1 = vtx(k, 1u) - v0; let e2 = vtx(k, 2u) - v0;
          let pv = cross(d, e2); let det = dot(e1, pv);
          if (det == 0.0) { continue; }
          let q = o - v0; let u = dot(q, pv) / det;
          if (u < 0.0 || u > 1.0) { continue; }
          let qv = cross(q, e1); let v = dot(d, qv) / det;
          if (v < 0.0 || u + v > 1.0) { continue; }
          let t = dot(e2, qv) / det;
          if (t > 0.0 && t < hit.t && ((M[T[k * 5u + 4u] >> 16u].flags & 1u) == 0u || solid(k, u, v, any))) { hit = Hit(t, k, u, v); if (any) { return hit; } }
        }
      }
    }
  }
  return hit;
}

fn oct(w: u32) -> vec3f {
  let p = vec2f(f32(w & 65535u), f32(w >> 16u)) / 4095.0 * 2.0 - 1.0; let z = 1.0 - abs(p.x) - abs(p.y); let t = max(-z, 0.0);
  return normalize(vec3f(p.x - select(-t, t, p.x >= 0.0), p.y - select(-t, t, p.y >= 0.0), z));
}
fn rgb(c: u32) -> vec3f { let v = vec3f(f32((c >> 11u) & 31u) / 31.0, f32((c >> 5u) & 63u) / 63.0, f32(c & 31u) / 31.0); return v * v; }
fn h2(p: vec2f) -> f32 { let q = fract(p * vec2f(0.1031, 0.1030)); let r = q + dot(q, q.yx + 33.33); return fract((r.x + r.y) * r.x * 7.13); }
fn ns(p: vec2f) -> f32 { let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f); return mix(mix(h2(i), h2(i + vec2f(1, 0)), u.x), mix(h2(i + vec2f(0, 1)), h2(i + vec2f(1, 1)), u.x), u.y); }

// Smooth part of each lighting preset; the bright sources are the cones in C.L. `cam` is the backdrop.
fn env(d: vec3f, cam: bool) -> vec3f {
  let e = d.y;
  if (C.preset == 9u) { return vec3f(1.0); }      // white furnace, used by the tests
  if (C.preset == 0u) {          // studio
    if (cam) { return mix(vec3f(0.50, 0.51, 0.525), vec3f(0.17, 0.18, 0.20), smoothstep(-0.05, 0.75, e)); }
    return mix(vec3f(0.42, 0.41, 0.40), vec3f(0.95, 0.97, 1.0), smoothstep(-0.4, 0.9, e)) * 0.42;
  }
  if (C.preset == 1u) {          // day
    let s = max(dot(d, C.L[0].xyz), 0.0);
    let sky = mix(vec3f(1.05, 1.15, 1.25), vec3f(0.20, 0.42, 0.90), pow(max(e, 0.0), 0.55)) + vec3f(1.0, 0.8, 0.5) * (0.35 * pow(s, 24.0));
    return mix(vec3f(0.86, 0.85, 0.82), sky, smoothstep(-0.03, 0.03, e));
  }
  if (C.preset == 2u) {          // dark studio
    if (cam) { return mix(vec3f(0.030, 0.032, 0.036), vec3f(0.006, 0.006, 0.008), smoothstep(-0.1, 0.6, e)); }
    return vec3f(0.030, 0.034, 0.042) * (1.0 + e);
  }
  // cloud forest, out of focus
  if (!cam) { let up = smoothstep(-0.35, 0.95, e); return mix(vec3f(0.055, 0.080, 0.035), vec3f(0.80, 0.92, 0.85), up * up); }
  let a = atan2(d.x, d.z); let q = vec2f(a * 5.0, e * 5.5);
  let mist = 0.55 * ns(q * 0.7 + 3.0) + 0.3 * ns(q * 1.7) + 0.15 * ns(q * 3.6 + 9.0);
  var c = mix(vec3f(0.050, 0.075, 0.028), vec3f(0.50, 0.49, 0.38), smoothstep(0.30, 0.78, mist));
  c = mix(c, vec3f(0.045, 0.042, 0.026), smoothstep(0.62, 0.80, ns(vec2f(a * 7.0 + 0.5 * sin(e * 3.0), 2.5))) * 0.75);
  c += vec3f(0.10, 0.20, 0.02) * smoothstep(0.62, 0.82, ns(q * 2.3 + 40.0));
  let g = floor(q * 2.6); let k = length(fract(q * 2.6) - 0.3 - 0.4 * vec2f(h2(g + 1.7), h2(g + 8.3)));
  return c + vec3f(0.75, 0.72, 0.52) * smoothstep(0.21, 0.17, k) * step(0.86, h2(g + 4.4)) * 0.8;
}
fn onb(n: vec3f) -> mat3x3f { let s = select(-1.0, 1.0, n.z >= 0.0); let a = -1.0 / (s + n.z); let b = n.x * n.y * a; return mat3x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y), n); }
fn fd(c: f32, e: f32) -> f32 { let s = e * e * (1.0 - c * c); if (s >= 1.0) { return 1.0; } let t = sqrt(1.0 - s); let a = (e * c - t) / (e * c + t); let b = (c - e * t) / (c + e * t); return 0.5 * (a * a + b * b); }
// Thin film over a base of reflectance F0, integrated over the visible spectrum with the Gaussian fit of
// Belcour and Barla (2017) that KHR_materials_iridescence specifies.
fn sens(opd: f32, sh: vec3f) -> vec3f {
  let p = 2.0 * PI * opd * 1e-3; let q = p * p;                          // micrometres, to stay within f32
  let c = vec3f(9.04576e-8, 1.06874e-7, 1.06972e-7) * cos(vec3f(1.6810, 1.7953, 2.2084) * p + sh) * exp(-q * vec3f(4.3278e-3, 9.3046e-3, 6.6121e-3));
  let x = (c + vec3f(1.644065e-8 * cos(2.2399 * p + sh.x) * exp(-4.5282e-3 * q), 0.0, 0.0)) / 1.0685e-7;
  return mat3x3f(3.2404542, -0.9692660, 0.0556434, -1.5371385, 1.8760108, -0.2040259, -0.4985314, 0.0415560, 1.0572252) * x;
}
fn airy(c: f32, F0: vec3f, nm: f32, nf: f32) -> vec3f {
  let n = mix(1.0, nf, smoothstep(0.0, 30.0, nm)); let c2 = sqrt(max(0.0, 1.0 - (1.0 - c * c) / (n * n)));
  let a = (n - 1.0) / (n + 1.0); let r12 = a * a + (1.0 - a * a) * pow(1.0 - c, 5.0); let t = 1.0 - r12;
  let f = sqrt(clamp(F0, vec3f(0.0), vec3f(0.9999))); let nb = (1.0 + f) / (1.0 - f); let b = (nb - n) / (nb + n);
  let r23 = b * b + (1.0 - b * b) * pow(1.0 - c2, 5.0); let sh = PI + select(vec3f(0.0), vec3f(PI), nb < vec3f(n));
  let R = clamp(r12 * r23, vec3f(1e-5), vec3f(0.9999)); let r = sqrt(R); let rs = t * t * r23 / (1.0 - R);
  let opd = 2.0 * n * nm * c2; let k = (rs - t) * r;
  return clamp(r12 + rs + 2.0 * k * sens(opd, sh) + 2.0 * k * r * sens(2.0 * opd, 2.0 * sh), vec3f(0.0), vec3f(1.0));
}
struct S { base: vec3f, metal: f32, a: f32, ior: f32, coat: f32, ca: f32, irid: f32, film: f32, nf: f32, dt: f32, dtc: vec3f, ps: f32, pc: f32, sh: vec3f, sa: f32 };
fn F(s: S, c: f32) -> vec3f {
  let d0 = (s.ior - 1.0) / (s.ior + 1.0); let d = vec3f(fd(c, 1.0 / s.ior)); let k = pow(1.0 - c, 5.0);
  var f = mix(d, s.base + (1.0 - s.base) * k, s.metal);
  if (s.irid > 0.0) { f = mix(f, airy(c, mix(vec3f(d0 * d0), s.base, s.metal), s.film, s.nf), s.irid); }
  return f;
}
fn lam(c: f32, a: f32) -> f32 { return 0.5 * (sqrt(1.0 + a * a * (1.0 - c * c) / max(c * c, 1e-6)) - 1.0); }
// Directional albedo of the GGX lobe, by roughness and cosine; restores the energy of multiple bounces (Turquin 2019)
var<private> EA: array<f32, 64> = array<f32, 64>(0.9991, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 0.8921, 0.9876, 0.9969, 0.9986, 0.9991, 0.9994, 0.9995, 0.9996, 0.9497, 0.8995, 0.9503, 0.9740, 0.9836, 0.9883, 0.9907, 0.9926, 0.9671, 0.8711, 0.8682, 0.8948, 0.9185, 0.9363, 0.9485, 0.9566, 0.9654, 0.8587, 0.8099, 0.8010, 0.8092, 0.8243, 0.8407, 0.8543, 0.9552, 0.8227, 0.7469, 0.7050, 0.6831, 0.6742, 0.6739, 0.6768, 0.9399, 0.7683, 0.6645, 0.5976, 0.5506, 0.5175, 0.4941, 0.4768, 0.9214, 0.7024, 0.5702, 0.4844, 0.4216, 0.3752, 0.3372, 0.3074);
fn albedo(c: f32, a: f32) -> f32 {
  let p = vec2f(c, sqrt(a)) * 7.0; let i = min(vec2u(p), vec2u(6u)); let t = p - vec2f(i); let k = i.y * 8u + i.x;
  return mix(mix(EA[k], EA[k + 1u], t.x), mix(EA[k + 8u], EA[k + 9u], t.x), t.y);
}
// The same for cloth: Charlie distribution (Estevez and Kulla 2017) with Neubelt visibility
var<private> ES: array<f32, 64> = array<f32, 64>(1.0000, 0.3160, 0.0135, 0.0002, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000, 0.6460, 0.1697, 0.0370, 0.0058, 0.0005, 0.0000, 0.0000, 1.0000, 0.6683, 0.3536, 0.1818, 0.0859, 0.0347, 0.0102, 0.0009, 0.9295, 0.5982, 0.3924, 0.2574, 0.1628, 0.0955, 0.0481, 0.0160, 0.7709, 0.5429, 0.3943, 0.2895, 0.2089, 0.1445, 0.0921, 0.0490, 0.6809, 0.5047, 0.3883, 0.3036, 0.2358, 0.1787, 0.1291, 0.0851, 0.6251, 0.4785, 0.3816, 0.3104, 0.2523, 0.2023, 0.1576, 0.1164, 0.5884, 0.4601, 0.3758, 0.3138, 0.2630, 0.2188, 0.1788, 0.1414);
fn salbedo(c: f32, a: f32) -> f32 {
  let p = vec2f(c, sqrt(a)) * 7.0; let i = min(vec2u(p), vec2u(6u)); let t = p - vec2f(i); let k = i.y * 8u + i.x;
  return mix(mix(ES[k], ES[k + 1u], t.x), mix(ES[k + 8u], ES[k + 9u], t.x), t.y);
}
fn dggx(z: f32, a: f32) -> f32 { let a2 = a * a; let q = z * z * (a2 - 1.0) + 1.0; return a2 / (PI * q * q); }
fn mx(v: vec3f) -> f32 { return max(v.x, max(v.y, v.z)); }
fn under(s: S, z: f32) -> f32 { return 1.0 - s.coat * fd(z, 1.0 / 1.5); }
// f * |cos| in rgb, pdf in w
fn evalb(s: S, o: vec3f, i: vec3f) -> vec4f {
  let sm = mx(s.sh); let u = under(s, o.z) * select(1.0, 1.0 - sm * salbedo(o.z, s.sa), sm > 0.0); let kd = s.base * ((1.0 - s.metal) * (1.0 - fd(o.z, 1.0 / s.ior)) * u / PI); let pd = 1.0 - s.ps - s.pc;
  if (i.z <= 0.0) { return vec4f(kd * s.dtc * (s.dt * -i.z), pd * s.dt * -i.z / PI); }
  let h = normalize(o + i); let oh = max(dot(o, h), 0.0);
  let D = dggx(h.z, s.a); let lo = lam(o.z, s.a);
  let E = albedo(o.z, s.a); let f0 = mix(vec3f(0.04), s.base, s.metal);
  var f = F(s, oh) * (1.0 + f0 * (1.0 - E) / E) * (u * D / (1.0 + lo + lam(i.z, s.a)) / (4.0 * o.z)) + kd * ((1.0 - s.dt) * i.z);
  var p = s.ps * D / (1.0 + lo) / (4.0 * o.z) + pd * (1.0 - s.dt) * i.z / PI;
  if (sm > 0.0) { let sn = sqrt(max(0.0, 1.0 - h.z * h.z)); f += s.sh * ((2.0 + 1.0 / s.sa) * pow(sn, 1.0 / s.sa) / (2.0 * PI) * i.z / (4.0 * (i.z + o.z - i.z * o.z)) * (1.0 - s.coat * fd(o.z, 1.0 / 1.5))); }
  if (s.coat > 0.0) { let Dc = dggx(h.z, s.ca); let lc = lam(o.z, s.ca); f += vec3f(s.coat * fd(oh, 1.0 / 1.5) * Dc / (1.0 + lc + lam(i.z, s.ca)) / (4.0 * o.z)); p += s.pc * Dc / (1.0 + lc) / (4.0 * o.z); }
  return vec4f(f, p);
}
fn vndf(o: vec3f, a: f32) -> vec3f {
  let ph = rnd() * 2.0 * PI; let v = normalize(vec3f(o.xy * a, o.z)); let z = (1.0 - rnd()) * (1.0 + v.z) - v.z; let q = vec3f(sqrt(max(0.0, 1.0 - z * z)) * vec2f(cos(ph), sin(ph)), z) + v;
  return normalize(vec3f(q.xy * a, max(q.z, 1e-6)));
}
fn cones(d: vec3f, pb: f32) -> vec3f {
  var l = vec3f(0.0);
  for (var k = 0u; k < C.lights; k++) { let c = C.L[k * 2u]; if (dot(d, c.xyz) > c.w) { var w = 1.0; if (pb > 0.0) { let pl = 1.0 / (2.0 * PI * (1.0 - c.w) * f32(C.lights)); w = pb * pb / (pb * pb + pl * pl); } l += C.L[k * 2u + 1u].rgb * w; } }
  return l;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g0: vec3u) {
  let g = vec2u(g0.x, g0.y + C.y0);
  if (g.x >= C.w || g.y >= C.h) { return; }
  let i = g.y * C.w + g.x;
  seed = (i * 1973u) ^ (C.frame * 26699u + 9277u); rnd(); rnd();
  let x = f32(g.x) + rnd(); let y = f32(g.y) + rnd();
  var d = normalize(C.f + C.r * ((2.0 * x / f32(C.w) - 1.0) * f32(C.w) / f32(C.h) * C.tan) + C.u * ((1.0 - 2.0 * y / f32(C.h)) * C.tan));
  let fp = C.eye + d * (C.focus / dot(d, C.f)); let lr = sqrt(rnd()) * C.lens; let la = rnd() * 2.0 * PI;
  var o = C.eye + (C.r * cos(la) + C.u * sin(la)) * lr; d = normalize(fp - o);
  var t = vec3f(1.0); var l = vec3f(0.0); var alb = vec3f(1.0); var nr = -d; var dep = C.radius * 12.0;
  var pb = -1.0;            // pdf of the last scattering event, negative after mirrors and glass
  var seen = true;          // false once a diffuse path has gone through glass: lamps are then left to shadow rays
  var first = true; var dif = false;
  for (var b = 0u; b < C.bounces; b++) {
    var h = trace(o, d, 1e30, false);
    var s: S; var n: vec3f; var gn: vec3f; var p: vec3f; var em = vec3f(0.0); var front = true; var glass = 0.0; var mi = 0u; var unlit = false;
    let tf = (C.floorY - o.y) / d.y; var onFloor = false;
    if (C.floorOn == 1u && d.y < 0.0 && tf > 0.0 && tf < h.t) {
      let q = o + d * tf; let far = length(q.xz - C.center.xz) / C.radius;
      let fade = smoothstep(1.6, 5.0, far);          // the floor melts into the backdrop
      if (first && fade < 0.999) { l += t * env(d, true) * fade; t *= 1.0 - fade; onFloor = true; h.t = tf; }
      else if (!first && rnd() >= fade) { onFloor = true; h.t = tf; }
    }
    if (h.id == 0xffffffffu && !onFloor) {
      var e = env(d, first);
      if (!first || C.preset == 1u) { if (seen) { e += cones(d, pb); } }
      if (dif) { e = min(e, vec3f(20.0)); }
      l += t * e; break;
    }
    p = o + d * h.t;
    if (onFloor) {
      gn = vec3f(0.0, 1.0, 0.0); n = gn;
      let c = select(select(vec3f(0.56, 0.57, 0.58), vec3f(0.50, 0.49, 0.47), C.preset == 1u), vec3f(0.030), C.preset == 2u);
      s = S(c, 0.0, select(0.30, 0.09, C.preset == 2u), 1.5, 0.0, 0.01, 0.0, 0.0, 1.3, 0.0, vec3f(1.0), 0.0, 0.0, vec3f(0.0), 1.0);
    } else {
      let v0 = vtx(h.id, 0u); let e1 = vtx(h.id, 1u) - v0; let e2 = vtx(h.id, 2u) - v0;
      gn = normalize(cross(e1, e2)); if (dot(gn, d) > 0.0) { gn = -gn; front = false; }
      mi = T[h.id * 5u + 4u] >> 16u; let m = M[mi]; let k = h.id * C.stride; let w = 1.0 - h.u - h.v;
      n = normalize(oct(A[k]) * w + oct(A[k + 1u]) * h.u + oct(A[k + 2u]) * h.v); if (dot(n, gn) < 0.0) { n = -n; }
      s = S(m.base, m.metal, m.rough, m.ior, m.coat, max(m.coatRough * m.coatRough, 0.0008), m.irid, m.film, m.filmIor, m.dt, m.dtCol, 0.0, 0.0, m.sheen, max(m.sheenRough * m.sheenRough, 0.0049));
      em = m.emit; glass = m.trans * (1.0 - m.metal); unlit = (m.flags & 2u) != 0u;
      if (C.colAt > 0u) { let c = k + C.colAt; s.base *= rgb(A[c]) * w + rgb(A[c] >> 16u) * h.u + rgb(A[c + 1u]) * h.v; }
      if (C.uvAt > 0u) {
        let uv = uvOf(h.id, mi, h.u, h.v);
        if (m.tBase >= 0) { s.base *= lin(textureSampleLevel(TX, SM, uv, m.tBase, 0.0).rgb); }
        if (m.tOrm >= 0) { let q = textureSampleLevel(TX, SM, uv, m.tOrm, 0.0); s.a *= q.g; s.metal *= q.b; }
        if (m.tEmit >= 0) { em *= lin(textureSampleLevel(TX, SM, uv, m.tEmit, 0.0).rgb); }
        if (m.tNorm >= 0) {
          let a = uvOf(h.id, mi, 0.0, 0.0); let d1 = uvOf(h.id, mi, 1.0, 0.0) - a; let d2 = uvOf(h.id, mi, 0.0, 1.0) - a; let D = d1.x * d2.y - d2.x * d1.y;
          if (abs(D) > 1e-14) {
            var tg = (e1 * d2.y - e2 * d1.y) / D; tg -= n * dot(n, tg);
            if (dot(tg, tg) > 1e-20) { tg = normalize(tg); let q = textureSampleLevel(TX, SM, uv, m.tNorm, 0.0).xyz * 2.0 - 1.0; let sg = select(-1.0, 1.0, front); n = normalize(tg * (q.x * m.nScale) - cross(n * sg, tg) * (sign(D) * q.y * m.nScale) + n * max(q.z, 0.05)); }
          }
        }
      }
      s.a = max(s.a * s.a, 0.0008);
    }
    if (dif) { s.a = max(s.a, 0.02); s.ca = max(s.ca, 0.02); }
    let cz = -dot(n, d); if (cz < 0.02) { n = normalize(n - d * (0.02 - cz)); }
    if (dot(n, gn) <= 0.0) { n = gn; }
    if (first) { alb = mix(s.base, vec3f(1.0), glass) + 0.04; nr = n; dep = h.t; first = false; }
    if (unlit) { l += t * s.base; break; }
    l += t * em;
    let B = onb(n); let wo = -d * B; let up = gn * C.eps;
    if (glass > 0.0 && rnd() < glass) {
      let m = M[mi]; let solidGlass = (m.flags & 4u) != 0u;
      if (solidGlass && !front) { t *= exp(-m.sigma * h.t); }
      let hh = vndf(wo, s.a); let c = dot(wo, hh); let eta = select(m.ior, 1.0 / m.ior, front || !solidGlass);
      var wi: vec3f;
      if (rnd() < fd(c, eta)) { wi = 2.0 * c * hh - wo; if (wi.z <= 0.0) { break; } }
      else { t *= select(s.base, sqrt(s.base), solidGlass); if (solidGlass) { wi = refract(-wo, hh, eta); if (dot(wi, wi) == 0.0 || wi.z >= 0.0) { break; } } else { wi = reflect(2.0 * c * hh - wo, vec3f(0.0, 0.0, 1.0)); if (wi.z >= 0.0) { break; } } }
      if (dif) { seen = false; }
      pb = -1.0; d = normalize(B * wi); o = p + up * sign(wi.z);
      continue;
    }
    let kc = s.coat * fd(wo.z, 1.0 / 1.5); let ks = mx(F(s, wo.z)) * (1.0 - kc); let kd = mx(s.base) * (1.0 - s.metal) + mx(s.sh) * salbedo(wo.z, s.sa);
    s.pc = kc / (kc + ks + kd + 1e-4); s.ps = clamp(ks / (kc + ks + kd + 1e-4), select(0.05, 0.0, onFloor), 1.0 - s.pc);
    if (C.lights > 0u) {
      let k = min(u32(rnd() * f32(C.lights)), C.lights - 1u); let q = C.L[k * 2u];
      let z = 1.0 - rnd() * (1.0 - q.w); let a = rnd() * 2.0 * PI; let r = sqrt(max(0.0, 1.0 - z * z));
      let wd = normalize(onb(q.xyz) * vec3f(r * cos(a), r * sin(a), z)); let wi = wd * B; let side = dot(wd, gn);
      if (side * wi.z > 0.0) {
        let f = evalb(s, wo, wi);
        if (mx(f.rgb) > 0.0) { let pl = 1.0 / (2.0 * PI * (1.0 - q.w) * f32(C.lights)); var e = f.rgb * C.L[k * 2u + 1u].rgb * (pl / (pl * pl + f.w * f.w)); if (dif) { e = min(e, vec3f(20.0)); } if (trace(p + up * sign(side), wd, 1e30, true).id == 0xffffffffu) { l += t * e; } }
      }
    }
    let r = rnd(); var wi: vec3f;
    if (r < s.ps) { let hh = vndf(wo, s.a); wi = 2.0 * dot(wo, hh) * hh - wo; if (wi.z <= 0.0) { break; } }
    else if (r < s.ps + s.pc) { let hh = vndf(wo, s.ca); wi = 2.0 * dot(wo, hh) * hh - wo; if (wi.z <= 0.0) { break; } }
    else { let u2 = rnd(); let ph = rnd() * 2.0 * PI; wi = vec3f(sqrt(u2) * cos(ph), sqrt(u2) * sin(ph), sqrt(1.0 - u2)); if (rnd() < s.dt) { wi.z = -wi.z; } }
    let f = evalb(s, wo, wi); if (f.w <= 0.0) { break; }
    d = normalize(B * wi); if (dot(d, gn) * wi.z <= 0.0) { d -= 2.0 * dot(d, gn) * gn; }   // strong normal maps: mirror instead of losing the path
    t *= f.rgb / f.w; pb = f.w; o = p + up * sign(wi.z);
    if (s.a > 0.05 || r >= s.ps + s.pc) { dif = true; }
    if (b > 1u) { let q = min(mx(t), 0.95); if (rnd() >= q) { break; } t /= q; }
  }
  l = min(l, vec3f(60.0));
  if (!(l.x + l.y + l.z < 1e6)) { l = vec3f(0.0); }
  var q = O[i]; var g1 = G[i * 2u]; var g2 = G[i * 2u + 1u];
  if (C.frame == 0u) { q = vec4f(0.0); g1 = vec4f(0.0); g2 = vec4f(0.0); }
  let Y = dot(l, vec3f(0.21, 0.72, 0.07));
  O[i] = q + vec4f(l, 1.0); G[i * 2u] = g1 + vec4f(alb, Y * Y); G[i * 2u + 1u] = g2 + vec4f(nr, dep);
}
