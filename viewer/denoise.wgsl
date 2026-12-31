// Edge-avoiding a-trous wavelet on demodulated light, guided by albedo, normal, depth and variance.
struct D { w: u32, h: u32, step: i32, first: u32 };
@group(0) @binding(0) var<uniform> U: D;
@group(0) @binding(1) var<storage, read> O: array<vec4f>;
@group(0) @binding(2) var<storage, read> G: array<vec4f>;
@group(0) @binding(3) var<storage, read> I: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> R: array<vec4f>;
// edge-avoiding a-trous wavelet on demodulated light; .w carries the variance of the mean
fn px(i: u32) -> vec4f {
  if (U.first == 0u) { return I[i]; }
  let n = max(O[i].w, 1.0); let c = O[i].rgb / n; let a = G[i * 2u].rgb / n; let y = dot(c, vec3f(0.21, 0.72, 0.07));
  var v = max(G[i * 2u].w / n - y * y, 0.0) / n; if (n < 6.0) { v = max(v, 0.35 * y * y / n); }
  let la = dot(a, vec3f(0.21, 0.72, 0.07)); return vec4f(c / a, v / (la * la));
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.w || g.y >= U.h) { return; }
  let i = g.y * U.w + g.x; let n = max(O[i].w, 1.0); let c = px(i); let N0 = G[i * 2u + 1u] / n; let A0 = G[i * 2u].rgb / n;
  let y0 = dot(c.rgb, vec3f(0.21, 0.72, 0.07));
  var va = 0.0; var vw = 0.0;
  for (var b = -1; b <= 1; b++) { for (var a = -1; a <= 1; a++) { let q = vec2i(g.xy) + vec2i(a, b); if (q.x < 0 || q.y < 0 || q.x >= i32(U.w) || q.y >= i32(U.h)) { continue; } va += px(u32(q.y) * U.w + u32(q.x)).w; vw += 1.0; } }
  let sg = 3.0 * sqrt(va / vw) + 1e-3;
  var s = vec4f(0.0); var w = 0.0; var ker = array<f32, 3>(0.375, 0.25, 0.0625);
  for (var b = -2; b <= 2; b++) { for (var a = -2; a <= 2; a++) {
    let q = vec2i(g.xy) + vec2i(a, b) * U.step; if (q.x < 0 || q.y < 0 || q.x >= i32(U.w) || q.y >= i32(U.h)) { continue; }
    let j = u32(q.y) * U.w + u32(q.x); let v = px(j); let m = max(O[j].w, 1.0); let N1 = G[j * 2u + 1u] / m; let A1 = G[j * 2u].rgb / m;
    let k = ker[abs(a)] * ker[abs(b)] * exp(-abs(dot(v.rgb, vec3f(0.21, 0.72, 0.07)) - y0) / sg - 6.0 * distance(N0.xyz, N1.xyz) - 14.0 * distance(A0, A1) - 1.2 * abs(N0.w - N1.w) / (0.02 * N0.w + 1e-6));
    s += vec4f(v.rgb * k, v.w * k * k); w += k; } }
  R[i] = vec4f(s.rgb / w, s.w / (w * w));
}