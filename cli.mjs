#!/usr/bin/env node
import { readFile, writeFile } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';
import { basename, extname } from 'node:path';
import { parseArgs } from 'node:util';
import { decompress } from './decompress.mjs';
import { core, container, html, LIGHTS } from './pack.mjs';

const HELP = `quetzalli pack model.glb [-o model.html] [options]

Turns a 3D model into one HTML file that path traces it on any computer.

  -o, --out FILE       output file (default: the model's name with .html)
  --title TEXT         name shown in the page
  --light NAME         ${LIGHTS.join(', ')} (default studio)
  --azimuth DEG        opening view, 0 looks at the front (default 30)
  --elevation DEG      opening view (default 14)
  --distance N         1 frames the whole model, smaller is closer
  --fov DEG            vertical field of view (default 28)
  --aperture N         lens radius relative to the model, blurs the background (try 0.01)
  --texture N          largest texture side in pixels (default 2048)
  --no-floor           leave the model floating
  --text               base64 page, a third heavier, safe to paste elsewhere
  --qz                 write the bare .qz scene instead of a page`;

const fail = m => { console.error('quetzalli: ' + m); process.exit(1); };
// lets negative numbers follow an option: --azimuth -20
const args = process.argv.slice(2).reduce((o, x) => { if (/^-[\d.]/.test(x) && /^--[\w-]+$/.test(o.at(-1) ?? '')) o[o.length - 1] += '=' + x; else o.push(x); return o; }, []);
let a, p;
try { ({ values: a, positionals: p } = parseArgs({
  args,
  allowPositionals: true,
  options: { out: { type: 'string', short: 'o' }, title: { type: 'string' }, light: { type: 'string', default: 'studio' }, azimuth: { type: 'string' }, elevation: { type: 'string' }, distance: { type: 'string' }, fov: { type: 'string' }, aperture: { type: 'string' }, texture: { type: 'string' }, 'no-floor': { type: 'boolean' }, qz: { type: 'boolean' }, text: { type: 'boolean' }, help: { type: 'boolean', short: 'h' } },
})); } catch (e) { fail(e.message); }
if (a.help || p.length < 2 || p[0] !== 'pack') { console.log(HELP); process.exit(a.help ? 0 : 1); }
if (!LIGHTS.includes(a.light)) fail(`unknown light "${a.light}", use ${LIGHTS.join(', ')}`);
const num = k => { if (a[k] === undefined) return undefined; const v = Number(a[k]); if (!Number.isFinite(v)) fail(`--${k} needs a number`); return v; };

const at = f => new URL(f, import.meta.url), text = f => readFile(at(f), 'utf8');
const t = Date.now(), input = await readFile(p[1]).catch(() => fail(`cannot read ${p[1]}`)), name = basename(p[1], extname(p[1]));
const wasm = await readFile(at('./dist/quetzalli.wasm'));
let parts;
try { parts = (await core(wasm)).pack(await decompress(new Uint8Array(input), f => readFile(at('./vendor/' + f)))); } catch (e) { fail(e.message); }
const scene = await container(parts, async d => gzipSync(d, { level: 9 })), meta = JSON.parse(new TextDecoder().decode(parts[0]));
const out = a.out || name + (a.qz ? '.qz' : '.html');
const [template, viewer, trace, denoise, display] = await Promise.all(['./viewer/template.html', './viewer/viewer.js', './viewer/trace.wgsl', './viewer/denoise.wgsl', './viewer/display.wgsl'].map(text));
const options = { light: a.light, azimuth: num('azimuth'), elevation: num('elevation'), distance: num('distance'), fov: num('fov'), aperture: num('aperture'), texture: num('texture'), ...(a['no-floor'] ? { floor: false } : {}) };
const data = a.qz ? scene : html({ files: { template, viewer, trace, denoise, display }, wasm, scene, title: a.title || name, options, text: a.text, b64: d => Buffer.from(d).toString('base64') });
await writeFile(out, data);
const mb = n => (n / 1e6).toFixed(2) + ' MB';
console.log(`${out}  ${meta.triangles.toLocaleString('en')} triangles, ${meta.materials.length - 1} materials, ${meta.images.length} textures\n${mb(input.length)} glb -> ${mb(data.length)} in ${((Date.now() - t) / 1000).toFixed(1)} s`);
