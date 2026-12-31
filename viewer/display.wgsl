struct V { w: u32, h: u32, cw: f32, ch: f32 };
@group(0) @binding(0) var<uniform> U: V;
@group(0) @binding(1) var<storage, read> I: array<vec4f>;
@group(0) @binding(2) var<storage, read> G: array<vec4f>;
@group(0) @binding(3) var<storage, read> O: array<vec4f>;
@vertex fn v(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0); }
fn at(p: vec2i) -> vec3f { let q = vec2u(clamp(p, vec2i(0), vec2i(vec2u(U.w, U.h)) - 1)); let i = q.y * U.w + q.x; return I[i].rgb * G[i * 2u].rgb / max(O[i].w, 1.0); }
// AgX (Troy Sobotka), polynomial fit by Benjamin Wrensch
fn agx(c: vec3f) -> vec3f {
  let m = mat3x3f(.842479, .0784336, .0792237, .0423283, .878469, .0791661, .0423757, .0784336, .879143);
  let x = clamp((log2(max(c * m, vec3f(1e-10))) + 12.47393) / 16.5, vec3f(0.0), vec3f(1.0)); let y = x * x; let z = y * y;
  let r = 15.5 * z * y - 40.14 * z * x + 31.96 * z - 6.868 * y * x + .4298 * y + .1191 * x - .00232;
  return clamp(r * mat3x3f(1.196879, -.0980209, -.0990297, -.0528969, 1.151903, -.0989612, -.0529716, -.0980435, 1.151074), vec3f(0.0), vec3f(1.0));
}
@fragment fn f(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let s = p.xy / vec2f(U.cw, U.ch); let q = s * vec2f(f32(U.w), f32(U.h)) - 0.5; let i = vec2i(floor(q)); let t = fract(q);
  var c = mix(mix(at(i), at(i + vec2i(1, 0)), t.x), mix(at(i + vec2i(0, 1)), at(i + vec2i(1, 1)), t.x), t.y);
  c = agx(c); let l = dot(c, vec3f(0.2126, 0.7152, 0.0722)); c = clamp(l + (c - l) * 1.32, vec3f(0.0), vec3f(1.0));
  return vec4f(pow(c, vec3f(1.16)), 1.0);
}
