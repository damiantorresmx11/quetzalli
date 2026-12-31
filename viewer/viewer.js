// Quetzalli viewer. Runs from a single file: no network, no dependencies.
const ES = (navigator.language || 'en').startsWith('es');
const TXT = ES ? {
  noGpu: 'Este navegador no tiene WebGPU. Ábrelo en una versión reciente de Chrome, Edge, Firefox o Safari.', noAd: 'El navegador no encontró un adaptador gráfico compatible.',
  read: 'Leyendo el modelo…', tex: 'Preparando texturas…', build: 'Construyendo el índice de rayos…', lost: 'Se perdió la GPU: ', err: 'Error: ', big: 'El modelo es demasiado grande para esta GPU.',
  tri: 'triángulos', spp: 'muestras', drag: 'Arrastra para girar', light: 'Luz', save: 'Guardar imagen', L: ['Estudio', 'Día', 'Noche', 'Bosque'],
} : {
  noGpu: 'This browser has no WebGPU. Open the file in a recent Chrome, Edge, Firefox or Safari.', noAd: 'The browser found no compatible graphics adapter.',
  read: 'Reading the model…', tex: 'Preparing textures…', build: 'Building the ray index…', lost: 'The GPU was lost: ', err: 'Error: ', big: 'The model is too large for this GPU.',
  tri: 'triangles', spp: 'samples', drag: 'Drag to orbit', light: 'Light', save: 'Save picture', L: ['Studio', 'Day', 'Night', 'Forest'],
};
const dir = (az, el) => { const a = az * Math.PI / 180, e = el * Math.PI / 180; return [Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)]; };
// direction (azimuth relative to the opening view, elevation), half angle, radiance
const LIGHTS = [
  [[-42, 48, 17, [12, 11.6, 11]], [150, 38, 13, [11, 11.5, 12.5]], [62, 18, 24, [1.7, 1.8, 2]]],
  [[-48, 44, 1.1, [5600, 5050, 4200]]],
  [[-55, 40, 9, [24, 21, 17]], [140, 30, 7, [38, 44, 56]], [-150, 14, 6, [30, 20, 13]]],
  [[195, 41, 1.6, [2100, 1700, 1150]], [-14, 32, 21, [5.2, 5.0, 4.5]]],
];

/** Raw bytes travel inside an HTML comment; only NUL, CR, '>' and '=' are escaped (yEnc style), about 1.6 % overhead. */
async function payload(id) {
  let src, map;
  const w = document.createTreeWalker(document, NodeFilter.SHOW_COMMENT);
  while (!src && w.nextNode()) if (w.currentNode.data.startsWith(id)) src = w.currentNode.data;
  if (src && document.characterSet === 'windows-1252') {
    map = new Uint8Array(65536); const t = new TextDecoder('windows-1252').decode(Uint8Array.from({ length: 256 }, (_, i) => i));
    for (let i = 0; i < 256; i++) map[t.charCodeAt(i)] = i;
    const n = src.length, o = new Uint8Array(n); let k = 0;
    for (let i = id.length; i < n; i++) { let c = map[src.charCodeAt(i)]; if (c === 61) c = map[src.charCodeAt(++i)] - 64 & 255; o[k++] = c; }
    return o.slice(0, k);
  }
  // the server announced another charset: read our own bytes instead
  const u = new Uint8Array(await (await fetch(location.href)).arrayBuffer()), tag = new TextEncoder().encode('<!--' + id);
  let a = -1; for (let i = u.length - tag.length; i >= 0 && a < 0; i--) if (u[i] === 60 && tag.every((b, j) => u[i + j] === b)) a = i + tag.length;
  if (a < 0) throw new Error('scene not found');
  const o = new Uint8Array(u.length - a); let k = 0;
  for (let i = a; u[i] !== 62; i++) { let c = u[i]; if (c === 61) c = u[++i] - 64 & 255; o[k++] = c; }
  return o.slice(0, k - 2);
}

/** Split a .qz container into its parts. */
function parse(buf) {
  const v = new DataView(buf), u = new Uint8Array(buf);
  if (v.getUint32(0, true) !== 0x31305a51) throw new Error('not a Quetzalli scene');
  const n = v.getUint32(4, true), k = v.getUint32(8, true), parts = [];
  let o = 12 + k * 4;
  const meta = JSON.parse(new TextDecoder().decode(u.subarray(o, o + n))); o += n;
  for (let i = 0; i < k; i++) { const s = v.getUint32(12 + i * 4, true); parts.push(u.subarray(o, o + s)); o += s; }
  return { meta, geo: parts[0], images: parts.slice(1) };
}
const gunzip = async d => new Uint8Array(await new Response(new Blob([d]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());

/** The BVH is built in a worker so that the page stays alive. */
function buildBvh(wasm, geo, meta) {
  const src = `onmessage=async e=>{try{const {wasm,geo,lo,step}=e.data,x=(await WebAssembly.instantiate(wasm,{})).instance.exports,p=x.qz_alloc(geo.length);new Uint8Array(x.memory.buffer,p,geo.length).set(geo);
    const n=x.qz_load(p,geo.length,lo[0],lo[1],lo[2],step),g=i=>new Uint8Array(x.memory.buffer,x.qz_ptr(i),x.qz_len(i)).slice();if(!n)throw new Error(new TextDecoder().decode(g(0)));const r=[g(0),g(1),g(2)];postMessage(r,r.map(a=>a.buffer))}catch(e){postMessage(String(e&&e.message||e))}}`;
  return new Promise((ok, no) => {
    const url = URL.createObjectURL(new Blob([src], { type: 'text/javascript' })), w = new Worker(url);
    w.onmessage = e => { w.terminate(); URL.revokeObjectURL(url); typeof e.data === 'string' ? no(new Error(e.data)) : ok(e.data); };
    w.onerror = e => no(new Error(e.message));
    w.postMessage({ wasm, geo, lo: meta.lo, step: meta.step });
  });
}

/**
 * start({ wasm, scene, canvas, status, options, SHADERS }) -> controller
 * scene: ArrayBuffer of a .qz container.
 */
async function start({ wasm, scene, canvas, status = () => { }, options = {}, shaders }) {
  if (!navigator.gpu) throw new Error(TXT.noGpu);
  const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!ad) throw new Error(TXT.noAd);
  status(TXT.read);
  const { meta, geo, images } = parse(scene.buffer ? scene.slice().buffer : scene), raw = await gunzip(geo);
  status(TXT.build);
  const [nodes, tris, attr] = await buildBvh(wasm, raw, meta);
  const need = Math.max(nodes.length, tris.length, attr.length);
  if (need > ad.limits.maxStorageBufferBindingSize) throw new Error(TXT.big);
  const dev = await ad.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: Math.max(need, 134217728), maxBufferSize: Math.max(need, 268435456) } });
  let dead = false, stop = false;
  dev.lost.then(e => { dead = true; if (!stop) status(TXT.lost + e.message, true); });
  dev.onuncapturederror = e => { console.error(e.error.message); status(TXT.err + e.error.message, true); };
  const B = GPUBufferUsage, up = d => { const b = dev.createBuffer({ size: Math.max(16, d.byteLength + 3 & ~3), usage: B.STORAGE | B.COPY_DST }); dev.queue.writeBuffer(b, 0, d); return b; };
  const N = up(nodes), T = up(tris), A = up(attr), nt = meta.triangles;

  // textures share one array; its size adapts to how many there are
  status(TXT.tex);
  const cap = options.texture || 2048, bytes = images.length * cap * cap * 4, lim = 268435456;
  const TS = images.length ? Math.max(256, Math.min(cap, 2 ** Math.floor(Math.log2(cap * Math.min(1, Math.sqrt(lim / bytes)))))) : 1;
  const tx = dev.createTexture({ size: [TS, TS, Math.max(1, images.length)], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
  for (let i = 0; i < images.length; i++) {
    const bm = await createImageBitmap(new Blob([images[i]], { type: meta.images[i] }), { resizeWidth: TS, resizeHeight: TS, resizeQuality: 'high', premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    dev.queue.copyExternalImageToTexture({ source: bm }, { texture: tx, origin: [0, 0, i], premultipliedAlpha: false }, [TS, TS]); bm.close();
  }
  const sm = dev.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear' });

  const mats = meta.materials, mb = new ArrayBuffer(160 * mats.length), mf = new Float32Array(mb), mi = new Int32Array(mb);
  mats.forEach((m, k) => {
    const o = k * 40, any = m.cutoff !== 0 || m.transmission > 0;
    mf.set([...m.base, m.alpha, ...m.emissive, m.metallic, m.roughness, Math.max(m.ior, 1.0001), m.transmission, m.cutoff, m.clearcoat, m.clearcoatRoughness, m.iridescence, m.film, ...m.sigma, m.diffuseTransmission], o);
    mi.set([m.baseTexture, m.ormTexture, m.normalTexture, m.emissiveTexture], o + 20);
    mf.set([...m.uvRange, ...m.diffuseTransmissionColor, m.normalScale], o + 24);
    mi[o + 32] = (any ? 1 : 0) | (m.unlit ? 2 : 0) | (m.volume ? 4 : 0); mf[o + 33] = m.filmIor; mf.set([...(m.sheen || [0, 0, 0]), m.sheenRoughness || 0], o + 36);
  });
  const MB = up(new Uint8Array(mb));

  // bounds from the root node of the BVH
  const rv = new DataView(nodes.buffer), lo = [0, 4, 8].map(o => rv.getFloat32(o, true)), hi = lo.map((v, k) => { const s = 2 ** rv.getInt8(12 + k); let m = 0; for (let i = 0; i < 8; i++) if (nodes[24 + i]) m = Math.max(m, nodes[56 + k * 8 + i]); return v + m * s; });
  const center = lo.map((v, k) => (v + hi[k]) / 2), radius = Math.hypot(...lo.map((v, k) => hi[k] - v)) / 2 || 1;

  const mod = code => dev.createShaderModule({ code }), cs = c => dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod(c), entryPoint: 'main' } });
  const fmt = navigator.gpu.getPreferredCanvasFormat(), ctx = canvas.getContext('webgpu');
  ctx.configure({ device: dev, format: fmt, alphaMode: 'opaque' });
  const vm = mod(shaders.display), [P, K, R] = await Promise.all([cs(shaders.trace), cs(shaders.denoise), dev.createRenderPipelineAsync({ layout: 'auto', vertex: { module: vm, entryPoint: 'v' }, fragment: { module: vm, entryPoint: 'f', targets: [{ format: fmt }] } })]);
  const ub = size => dev.createBuffer({ size, usage: B.UNIFORM | B.COPY_DST }), res = r => r instanceof GPUBuffer ? { buffer: r } : r;
  const bg = (p, l) => dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: l.map((r, binding) => ({ binding, resource: res(r) })) });
  const run = async f => { const q = dev.createCommandEncoder(); f(q); dev.queue.submit([q.finish()]); await dev.queue.onSubmittedWorkDone(); };
  const U = ub(272), UV = ub(16), DU = [0, 1, 2, 3].map(() => ub(16)), u = new ArrayBuffer(272), uf = new Float32Array(u), uu = new Uint32Array(u);
  const hasUv = attr.length / 4 / nt >= 6, stride = attr.length / 4 / nt;

  const az0 = options.azimuth ?? 30, el0 = options.elevation ?? 14, fov = options.fov ?? 28;
  const st = { az: az0, el: el0, zoom: 1, pan: [0, 0, 0], light: Math.max(0, ['studio', 'day', 'night', 'forest'].indexOf(options.light || 'studio')), frame: 0 };
  let W, H, O, G, J = [], PB, KB, RB, scale = options.scale || 0, rows = 16, f = 0, t0 = 0, dirty = false, last = 0;
  const MAX = options.samples || 1024, azL = options.lightAzimuth ?? az0; st.floor = options.floor ?? true;
  const nr = a => { const l = Math.hypot(...a); return a.map(v => v / l); }, cr = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

  function alloc() {
    [O, G, ...J].forEach(b => b && b.destroy());
    const dpr = Math.min(devicePixelRatio || 1, 2), cw = Math.max(16, Math.round(canvas.clientWidth * dpr)), ch = Math.max(16, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
    const cap = Math.min(1, Math.sqrt(3.6e6 / (cw * ch)));       // 128 MB buffers limit the picture to about four megapixels
    W = Math.max(48, Math.round(cw * scale * cap)); H = Math.max(48, Math.round(ch * scale * cap));
    const s = n => dev.createBuffer({ size: n, usage: B.STORAGE | B.COPY_SRC });
    O = s(W * H * 16); G = s(W * H * 32); J = [s(W * H * 16), s(W * H * 16)];
    PB = bg(P, [U, N, T, A, MB, O, G, tx.createView({ dimension: '2d-array' }), sm]);
    DU.forEach((b, i) => dev.queue.writeBuffer(b, 0, new Uint32Array([W, H, 1 << i, i ? 0 : 1])));
    KB = DU.map((b, i) => bg(K, [b, O, G, J[(i + 1) % 2], J[i % 2]])); RB = bg(R, [UV, J[1], G, O]);
    const v = new ArrayBuffer(16); new Uint32Array(v).set([W, H]); new Float32Array(v, 8).set([canvas.width, canvas.height]); dev.queue.writeBuffer(UV, 0, v);
    f = 0; t0 = performance.now();
  }
  // distance at which every corner of the bounding box fits in the opening view
  function fit(tan, a, az = az0, el = el0) {
    const E = dir(az, el), F = E.map(v => -v), r = nr(cr(F, [0, 1, 0])), p = cr(r, F), dot = (x, y) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2]; let d = 0;
    for (let i = 0; i < 8; i++) { const q = center.map((c, k) => (i >> k & 1 ? hi[k] : lo[k]) - c); d = Math.max(d, dot(q, E) + Math.max(Math.abs(dot(q, r)) / a, Math.abs(dot(q, p))) / tan); }
    return d * 1.16;
  }
  function camera(y0) {
    const E = dir(st.az, st.el), F = E.map(v => -v), r = nr(cr(F, [0, 1, 0])), p = cr(r, F), tan = Math.tan(fov * Math.PI / 360), a = W / H;
    const dist = fit(tan, a) * (options.distance || 1) / st.zoom, c = (options.target || center).map((v, k) => v + st.pan[k]);
    uf.set([...meta.lo, meta.step, ...c.map((v, k) => v + E[k] * dist), 0, ...r, 0, ...p, 0, ...F.map((v, k) => v - r[k] * (options.shift || 0) * 2 * a * tan), tan]);
    uu[7] = f; uu[11] = W; uu[15] = H;
    uu[20] = y0; uu[21] = options.bounces || 7; uf[22] = (options.aperture || 0) * radius; uf[23] = dist * (options.focus || 1);
    uu[24] = stride; uu[25] = hasUv ? 3 : 0; uu[26] = stride === 5 ? 3 : stride === 8 ? 6 : 0; uu[27] = st.light;
    uf.set([...center, radius, lo[1] - radius * 1e-4], 28); uu[33] = st.floor && st.light !== 3 ? 1 : 0;
    const l = options.furnace ? [] : LIGHTS[st.light]; uu[34] = l.length; if (options.furnace) { uu[27] = 9; uu[33] = 0; } uf[35] = Math.max(radius * 2e-5, meta.step * 1.5);
    l.forEach((q, k) => { uf.set([...dir(azL + q[0], q[1]), Math.cos(q[2] * Math.PI / 180), ...q[3], 0], 36 + k * 8); });
    dev.queue.writeBuffer(U, 0, u);
  }
  // short bands of work keep weak GPUs responsive; their height follows the measured speed
  async function sample() {
    for (let y = 0; y < H;) {
      const n = Math.min(rows, H - y), a = performance.now(); camera(y);
      await run(q => { const p = q.beginComputePass(); p.setPipeline(P); p.setBindGroup(0, PB); p.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(n / 8)); p.end(); });
      const ms = performance.now() - a; y += n; rows = Math.max(8, Math.min(H + 8, Math.round(rows * Math.max(.25, Math.min(3, 45 / ms)) / 8) * 8));
      if (dirty || stop || dead) return false;
    }
    f++; return true;
  }
  const draw = (q, target) => {
    for (const k of KB) { const p = q.beginComputePass(); p.setPipeline(K); p.setBindGroup(0, k); p.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(H / 8)); p.end(); }
    const d = q.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store' }] }); d.setPipeline(R); d.setBindGroup(0, RB); d.draw(3); d.end();
  }, show = () => run(q => draw(q, ctx.getCurrentTexture()));

  const touch = () => { dirty = true; last = performance.now(); }, ptr = new Map();
  let pinch = 0;
  canvas.onpointerdown = e => { ptr.set(e.pointerId, [e.clientX, e.clientY]); canvas.setPointerCapture(e.pointerId); pinch = 0; };
  canvas.onpointerup = canvas.onpointercancel = e => { ptr.delete(e.pointerId); pinch = 0; };
  canvas.onpointermove = e => {
    const q = ptr.get(e.pointerId); if (!q) return;
    const dx = e.clientX - q[0], dy = e.clientY - q[1]; ptr.set(e.pointerId, [e.clientX, e.clientY]);
    if (ptr.size === 2) { const [a, b] = [...ptr.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) st.zoom = Math.max(.3, Math.min(20, st.zoom * d / pinch)); pinch = d; }
    else if (e.shiftKey || e.buttons === 2) { const E = dir(st.az, st.el), r = nr(cr(E.map(v => -v), [0, 1, 0])), p = cr(r, E.map(v => -v)), k = 2 * radius / canvas.clientHeight / st.zoom; st.pan = st.pan.map((v, i) => v - r[i] * dx * k + p[i] * dy * k); }
    else { st.az -= dx * .35; st.el = Math.max(options.minElevation ?? (st.floor && st.light !== 3 ? 1 : -80), Math.min(88, st.el + dy * .3)); }
    touch();
  };
  canvas.tabIndex = 0;
  canvas.onkeydown = e => {
    const k = { ArrowLeft: [-6, 0], ArrowRight: [6, 0], ArrowUp: [0, 5], ArrowDown: [0, -5], '+': 1.15, '=': 1.15, '-': 1 / 1.15 }[e.key]; if (!k) return;
    e.preventDefault(); if (k.length) { st.az += k[0]; st.el = Math.max(st.floor ? 1 : -80, Math.min(88, st.el + k[1])); } else st.zoom = Math.max(.3, Math.min(20, st.zoom * k)); touch();
  };
  canvas.oncontextmenu = e => e.preventDefault();
  canvas.addEventListener('wheel', e => { e.preventDefault(); st.zoom = Math.max(.3, Math.min(20, st.zoom * Math.exp(-e.deltaY * .001))); touch(); }, { passive: false });
  const ro = new ResizeObserver(() => { if (W) { alloc(); touch(); } }); ro.observe(canvas);

  const api = {
    meta, state: st, labels: TXT, get samples() { return f; }, get size() { return [W, H]; }, memory: nodes.length + tris.length + attr.length,
    setLight(k) { st.light = (k + 4) % 4; touch(); },
    setFloor(on) { st.floor = on; touch(); },
    /** The present view as packing options. */
    view() {
      const tan = Math.tan(fov * Math.PI / 360), a = W / H, r = (v, n = 3) => +v.toFixed(n), o = { ...options, azimuth: r(st.az, 1), elevation: r(st.el, 1), lightAzimuth: r(azL, 1), distance: r(fit(tan, a) * (options.distance || 1) / st.zoom / fit(tan, a, st.az, st.el)), light: ['studio', 'day', 'night', 'forest'][st.light], floor: st.floor }; delete o.shift;
      if (st.pan.some(v => v)) o.target = (options.target || center).map((v, k) => +(v + st.pan[k]).toPrecision(6));
      return o;
    },
    /** The picture as a file, read back from the GPU because canvas snapshots are unreliable with WebGPU. */
    async blob(type = 'image/png', q) {
      const w = canvas.width, h = canvas.height, row = Math.ceil(w / 64) * 256, t = dev.createTexture({ size: [w, h], format: fmt, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }), b = dev.createBuffer({ size: row * h, usage: B.MAP_READ | B.COPY_DST });
      await run(e => { draw(e, t); e.copyTextureToBuffer({ texture: t }, { buffer: b, bytesPerRow: row }, [w, h]); }); await b.mapAsync(1);
      const s = new Uint8Array(b.getMappedRange()), o = new ImageData(w, h), bgr = fmt.startsWith('bgra') ? 2 : 0;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * row + x * 4, k = (y * w + x) * 4; o.data[k] = s[i + bgr]; o.data[k + 1] = s[i + 1]; o.data[k + 2] = s[i + 2 - bgr]; o.data[k + 3] = 255; }
      b.destroy(); t.destroy(); const c = document.createElement('canvas'); c.width = w; c.height = h; c.getContext('2d').putImageData(o, 0, 0); return new Promise(r => c.toBlob(r, type, q));
    },
    async pixels() { const n = W * H * 16, r = dev.createBuffer({ size: n, usage: B.MAP_READ | B.COPY_DST }); await run(q => q.copyBufferToBuffer(O, 0, r, 0, n)); await r.mapAsync(1); return [W, H, new Float32Array(r.getMappedRange().slice(0))]; },
    destroy() { stop = true; ro.disconnect(); dev.destroy(); },
  };
  (async () => {
    // pick the resolution this machine can refine in about 150 ms per sample
    if (!scale) { scale = .25; alloc(); await sample(); f = 0; const a = performance.now(); await sample(); scale = Math.max(.3, Math.min(1, .25 * Math.sqrt(150 / (performance.now() - a)))); }
    const best = scale; let keep = 0; alloc(); dirty = false;
    while (!stop && !dead) {
      const now = performance.now();
      if (dirty) { const s = now - last < 250 ? Math.max(.15, best * .5) : best; if (s !== scale) { scale = s; alloc(); } dirty = false; keep = 0; f = 0; t0 = now; }
      else if (scale < best && now - last > 250) { scale = best; alloc(); }
      else if (f >= 48 && scale < 1) { scale = Math.min(1, scale * 1.7); keep = 6; alloc(); }
      if (f < MAX && await sample()) {
        if (f >= keep && (f < 8 || f % 4 === 0 || f === MAX)) await show();
        status(`${nt.toLocaleString()} ${TXT.tri}, ${W}×${H}, ${f} ${TXT.spp}. ${TXT.drag}`);
      }
      await new Promise(requestAnimationFrame);
    }
  })().catch(e => { if (!stop) status(TXT.err + e.message, true); });
  return api;
}
