// Undoes Draco and meshopt compression, so that the Rust core only ever sees plain glTF.
// The decoders are loaded only for files that need them and never travel in the packed page.
const BYTES = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 }, PARTS = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
const DRACO = 'KHR_draco_mesh_compression', MESHOPT = ['EXT_meshopt_compression', 'KHR_meshopt_compression'];

/** load: name of a file in vendor/ -> Promise<Uint8Array> */
export async function decompress(glb, load) {
  const v = new DataView(glb.buffer, glb.byteOffset, glb.byteLength);
  if (glb.length < 28 || v.getUint32(0, true) !== 0x46546c67) return glb;
  const n = v.getUint32(12, true); let g; try { g = JSON.parse(new TextDecoder().decode(glb.subarray(20, 20 + n))); } catch { return glb; }
  const used = g.extensionsUsed || [], draco = used.includes(DRACO), mesh = used.some(e => MESHOPT.includes(e)); if (!draco && !mesh) return glb;
  const bin = glb.subarray(28 + n), out = []; let size = 0;
  const put = d => { const at = size; out.push(d); size += d.length; const p = -size & 3; if (p) { out.push(new Uint8Array(p)); size += p; } return at; };
  const views = g.bufferViews || [], raw = views.map(b => b.buffer ? null : bin.subarray(b.byteOffset || 0, (b.byteOffset || 0) + b.byteLength));

  if (mesh) {
    const { MeshoptDecoder: D } = await import('./vendor/meshopt_decoder.mjs'); await D.ready;
    views.forEach((b, i) => {
      const e = b.extensions && MESHOPT.map(k => b.extensions[k]).find(Boolean); if (!e) return;
      const o = new Uint8Array(e.count * e.byteStride), s = bin.subarray(e.byteOffset || 0, (e.byteOffset || 0) + e.byteLength);
      D.decodeGltfBuffer(o, e.count, e.byteStride, s, e.mode, e.filter || 'NONE'); raw[i] = o; b.byteLength = o.length; if (e.mode === 'ATTRIBUTES') b.byteStride = e.byteStride; delete b.extensions;
    });
  }
  if (draco) {
    const src = new TextDecoder().decode(await load('draco_wasm_wrapper.txt')), make = new Function('require', '__dirname', '__filename', 'module', 'exports', src + ';return DracoDecoderModule'), done = new Map();
    const m = await make(() => ({}), '', '', undefined, undefined)({ wasmBinary: await load('draco_decoder.wasm') }), dec = new m.Decoder();
    const heap = (bytes, f) => { const p = m._malloc(bytes); f(p); const o = m.HEAPU8.slice(p, p + bytes); m._free(p); return o; };
    const type = { 5120: m.DT_INT8, 5121: m.DT_UINT8, 5122: m.DT_INT16, 5123: m.DT_UINT16, 5125: m.DT_UINT32, 5126: m.DT_FLOAT32 };
    const store = (i, d, componentType, count) => { views.push({ buffer: 0, byteLength: d.length }); raw.push(d); Object.assign(g.accessors[i], { bufferView: views.length - 1, byteOffset: 0, componentType, count }); };
    for (const p of (g.meshes || []).flatMap(x => x.primitives)) {
      const e = p.extensions?.[DRACO]; if (!e) continue; delete p.extensions[DRACO];
      if (done.has(e.bufferView)) { Object.assign(p, { indices: done.get(e.bufferView) }); continue; }
      const s = raw[e.bufferView], b = new m.DecoderBuffer(), q = new m.Mesh(); b.Init(new Int8Array(s.buffer, s.byteOffset, s.length), s.length);
      const ok = dec.DecodeBufferToMesh(b, q); if (!ok.ok()) throw new Error('Draco: ' + ok.error_msg());
      const nt = q.num_faces(), np = q.num_points(); store(p.indices, heap(nt * 12, a => dec.GetTrianglesUInt32Array(q, nt * 12, a)), 5125, nt * 3); done.set(e.bufferView, p.indices);
      for (const [name, id] of Object.entries(e.attributes)) { const i = p.attributes[name], a = g.accessors[i], len = np * PARTS[a.type] * BYTES[a.componentType]; store(i, heap(len, x => dec.GetAttributeDataArrayForAllPoints(q, dec.GetAttributeByUniqueId(q, id), type[a.componentType], len, x)), a.componentType, np); }
      m.destroy(q); m.destroy(b);
    }
    m.destroy(dec);
  }
  views.forEach((b, i) => { const d = raw[i] || new Uint8Array(0); b.buffer = 0; b.byteOffset = put(d); b.byteLength = d.length; });
  const gone = e => e !== DRACO && !MESHOPT.includes(e); g.extensionsUsed = used.filter(gone); g.extensionsRequired = (g.extensionsRequired || []).filter(gone); g.buffers = [{ byteLength: size }];
  let j = new TextEncoder().encode(JSON.stringify(g)); const pad = -j.length & 3, o = new Uint8Array(28 + j.length + pad + size), w = new DataView(o.buffer);
  w.setUint32(0, 0x46546c67, true); w.setUint32(4, 2, true); w.setUint32(8, o.length, true); w.setUint32(12, j.length + pad, true); w.setUint32(16, 0x4e4f534a, true); o.set(j, 20); o.fill(32, 20 + j.length, 20 + j.length + pad);
  let at = 20 + j.length + pad; w.setUint32(at, size, true); w.setUint32(at + 4, 0x004e4942, true); at += 8; for (const d of out) { o.set(d, at); at += d.length; }
  return o;
}
