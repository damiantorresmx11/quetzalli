// Smallest possible .glb writer, for the tests.
export function sphere(material, seg = 64) {
  const P = [], N = [], I = [], r = seg / 2;
  for (let j = 0; j <= r; j++) for (let i = 0; i <= seg; i++) { const t = j / r * Math.PI, p = i / seg * 2 * Math.PI, n = [Math.sin(t) * Math.cos(p), Math.cos(t), Math.sin(t) * Math.sin(p)]; P.push(...n); N.push(...n); }
  for (let j = 0; j < r; j++) for (let i = 0; i < seg; i++) { const a = j * (seg + 1) + i, b = a + seg + 1; if (j) I.push(a, a + 1, b); if (j < r - 1) I.push(a + 1, b + 1, b); }
  return glb(P, N, I, material);
}
export function glb(P, N, I, material) {
  const parts = [new Float32Array(P), new Float32Array(N), new Uint32Array(I)], bin = Buffer.concat(parts.map(a => Buffer.from(a.buffer))); let at = 0;
  const bufferViews = parts.map(a => { const v = { buffer: 0, byteOffset: at, byteLength: a.byteLength }; at += a.byteLength; return v; });
  const acc = (i, componentType, type, count) => ({ bufferView: i, componentType, type, count });
  let j = Buffer.from(JSON.stringify({
    asset: { version: '2.0' }, scene: 0, scenes: [{ nodes: [0] }], nodes: [{ mesh: 0 }], materials: [material], bufferViews, buffers: [{ byteLength: bin.length }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2, material: 0 }] }], accessors: [acc(0, 5126, 'VEC3', P.length / 3), acc(1, 5126, 'VEC3', N.length / 3), acc(2, 5125, 'SCALAR', I.length)],
  }));
  j = Buffer.concat([j, Buffer.alloc((4 - j.length % 4) % 4, 32)]);
  const u = (...v) => Buffer.from(new Uint32Array(v).buffer);
  return Buffer.concat([Buffer.from('glTF'), u(2, 28 + j.length + bin.length, j.length), Buffer.from('JSON'), j, u(bin.length), Buffer.from('BIN\0'), bin]);
}
export const pbr = (c, metallicFactor, roughnessFactor, extensions) => ({ pbrMetallicRoughness: { baseColorFactor: [c, c, c, 1], metallicFactor, roughnessFactor }, extensions });
