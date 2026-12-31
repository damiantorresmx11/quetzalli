// Shared by the command line and the packing page.
export const LIGHTS = ['studio', 'day', 'night', 'forest'];
const enc = new TextEncoder(), dec = new TextDecoder();

export async function core(wasm) {
  const x = (await WebAssembly.instantiate(wasm, {})).instance.exports;
  return {
    /** .glb bytes -> array of byte parts: metadata, geometry, images */
    pack(data) {
      const p = x.qz_alloc(data.length); new Uint8Array(x.memory.buffer, p, data.length).set(data);
      const n = x.qz_pack(p, data.length), get = i => new Uint8Array(x.memory.buffer, x.qz_ptr(i), x.qz_len(i)).slice();
      const r = Array.from({ length: Math.max(1, n) }, (_, i) => get(i)); x.qz_clear(); x.qz_free(p, data.length);
      if (!n) throw new Error(dec.decode(r[0]));
      return r;
    },
  };
}

/** Builds the .qz container. gzip: Uint8Array -> Promise<Uint8Array> */
export async function container(parts, gzip) {
  const meta = parts[0], body = [await gzip(parts[1]), ...parts.slice(2)], n = 12 + body.length * 4 + meta.length + body.reduce((s, b) => s + b.length, 0);
  const o = new Uint8Array(n), v = new DataView(o.buffer);
  v.setUint32(0, 0x31305a51, true); v.setUint32(4, meta.length, true); v.setUint32(8, body.length, true);
  let at = 12 + body.length * 4; o.set(meta, at); at += meta.length;
  body.forEach((b, i) => { v.setUint32(12 + i * 4, b.length, true); o.set(b, at); at += b.length; });
  return o;
}

// The page is plain ASCII so that it reads the same whatever charset a server announces.
const ascii = (s, f) => s.replace(/[^\x00-\x7f]/gu, f), ent = c => `&#x${c.codePointAt(0).toString(16)};`;
const esc = s => ascii(s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]), ent);
const src = s => ascii(s, c => [...Array(c.length).keys()].map(i => '\\u' + c.charCodeAt(i).toString(16).padStart(4, '0')).join(''));
const js = v => src(JSON.stringify(v).replace(/</g, '\\u003c'));

/**
 * Builds the page as bytes.
 * files: { template, viewer, trace, denoise, display }; b64: Uint8Array -> string
 * text: embed the scene as base64, a third heavier but safe to paste into other pages
 */
export function html({ files, wasm, scene, title, options = {}, poster, b64, text = false }) {
  const shaders = { trace: files.trace, denoise: files.denoise, display: files.display };
  const fill = {
    TITLE: esc(title), CHARSET: text ? 'utf-8' : 'windows-1252', VIEWER: src(files.viewer), SHADERS: js(shaders), OPTIONS: js(options), WASM: b64(wasm), SCENE: text ? b64(scene) : '',
    POSTER: poster ? `<img id="poster" alt="" src="data:image/jpeg;base64,${b64(poster)}">\n` : '',
  };
  const head = enc.encode(files.template.replace(/\{\{(\w+)\}\}/g, (_, k) => fill[k]) + (text ? '' : '<!--quetzalli-scene:'));
  if (text) return head;
  const bad = c => c === 0 || c === 13 || c === 61 || c === 62;
  let n = 0; for (const c of scene) n += bad(c) ? 2 : 1;
  const o = new Uint8Array(head.length + n + 4); o.set(head); let k = head.length;
  for (const c of scene) if (bad(c)) { o[k++] = 61; o[k++] = c + 64; } else o[k++] = c;
  o.set([45, 45, 62, 10], k); return o;
}
