// Runs the real shader in Chrome (software WebGPU is enough) and measures the light that comes back.
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { pbr, sphere } from './glb.mjs';

const { chromium } = await import('playwright-core').catch(() => ({}));
const args = ['--no-sandbox', '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist'], headed = !!process.env.HEADED;
// GitHub's machines lose the emulated GPU in headless mode; there the tests run under xvfb with HEADED=1
if (headed) args.push('--use-vulkan=swiftshader', '--disable-vulkan-surface');
// CHROME: path of a browser, or "playwright" for the one that `npx playwright-core install chromium` downloads
const which = process.env.CHROME, where = which === 'playwright' ? { channel: 'chromium' } : which ? { executablePath: which } : { channel: 'chrome' };
const browser = await chromium?.launch({ ...where, headless: !headed, args }).catch(e => { if (which) throw e; return null; });
const skip = browser ? false : 'needs playwright-core and Chrome', dir = mkdtempSync(join(tmpdir(), 'qz-')), cli = fileURLToPath(new URL('../cli.mjs', import.meta.url));

async function render(glb, options, size = 160, patch = s => s) {
  writeFileSync(join(dir, 'm.glb'), glb); execFileSync(process.execPath, [cli, 'pack', 'm.glb'], { cwd: dir });
  let s = readFileSync(join(dir, 'm.html'), 'latin1'); s = patch(s.replace(/OPTIONS=\{.*?\}/, () => 'OPTIONS=' + JSON.stringify({ ...options, scale: 1 }))); writeFileSync(join(dir, 'm.html'), s, 'latin1');
  const page = await browser.newPage({ viewport: { width: size, height: size } }); await page.goto(pathToFileURL(join(dir, 'm.html')).href);
  await page.waitForFunction(n => window.failed || window.quetzalli?.samples >= n, options.samples, { timeout: 150000 }).catch(async e => { throw new Error('stuck at: ' + await page.evaluate(() => document.querySelector('#s').textContent)); });
  assert.equal(await page.evaluate(() => window.failed), undefined);
  const [w, h, a] = await page.evaluate(async () => { const r = await quetzalli.pixels(); return [r[0], r[1], [...r[2]]]; }); await page.close();
  return { w, h, at: (x, y) => [0, 1, 2].map(k => a[(y * w + x) * 4 + k] / a[(y * w + x) * 4 + 3]) };
}
const mean = (r, f) => { let s = 0, n = 0; for (let y = 0; y < r.h; y++) for (let x = 0; x < r.w; x++) if (f(Math.hypot(x - r.w / 2 + .5, y - r.h / 2 + .5) / (r.h / 2))) { s += r.at(x, y)[1]; n++; } return s / n; };
const glass = { KHR_materials_transmission: { transmissionFactor: 1 }, KHR_materials_volume: { thicknessFactor: 1 } };

for (const [name, m, lo, hi] of [
  ['mirror', pbr(1, 1, 0), .995, 1.005], ['rough metal', pbr(1, 1, .6), .985, 1.015], ['very rough metal', pbr(1, 1, 1), .98, 1.02],
  ['white plastic', pbr(1, 0, .3), .985, 1.01], ['clear glass', pbr(1, 0, 0, glass), .995, 1.005], ['grey diffuse', pbr(.5, 0, 1), .47, .53], ['white cloth', pbr(1, 0, 1, { KHR_materials_sheen: { sheenColorFactor: [1, 1, 1], sheenRoughnessFactor: .5 } }), .93, 1.01],
]) test(`white furnace: ${name}`, { skip }, async () => {
  const r = await render(sphere(m), { furnace: 1, bounces: 24, samples: 32 }), v = mean(r, d => d < .4);
  assert.ok(v >= lo && v <= hi, `mean radiance ${v}`); assert.ok(Math.abs(mean(r, d => d > 1.15) - 1) < 1e-3);
});

test('a thin film has the colours of the glTF specification', { skip }, async () => {
  // reference: Khronos formulation evaluated in double precision at normal incidence, F0 0.35, 430 nm, index 1.45
  const r = await render(sphere(pbr(.35, 1, 0, { KHR_materials_iridescence: { iridescenceFactor: 1, iridescenceIor: 1.45, iridescenceThicknessMaximum: 430 } })), { furnace: 1, samples: 32 }), c = r.at(r.w >> 1, r.h >> 1);
  [.45, .17, .24].forEach((v, k) => assert.ok(Math.abs(c[k] - v) < .03, `centre ${c}`));
});

test('direct light sampling agrees with brute force', { skip }, async () => {
  const cut = s => s.replaceAll('e = min(e, vec3f(20.0));', '').replace('l = min(l, vec3f(60.0));', ''), g = sphere(pbr(.6, 0, .4)), o = { light: 'studio' };
  const a = await render(g, { ...o, samples: 128 }, 80, cut), b = await render(g, { ...o, samples: 600 }, 80, s => cut(s).replace('if (C.lights > 0u) {', 'if (false) {').replace('if (pb > 0.0) { let pl', 'if (false) { let pl'));
  const q = mean(a, () => true) / mean(b, () => true); assert.ok(Math.abs(q - 1) < .015, `ratio ${q}`);
});
test('the saved picture is not empty and matches the canvas size', { skip }, async () => {
  const page = await browser.newPage({ viewport: { width: 130, height: 90 } }); writeFileSync(join(dir, 'm.glb'), sphere(pbr(.8, 0, .5))); execFileSync(process.execPath, [cli, 'pack', 'm.glb'], { cwd: dir });
  await page.goto(pathToFileURL(join(dir, 'm.html')).href); await page.waitForFunction(() => window.quetzalli?.samples >= 2, null, { timeout: 120000 });
  const [w, h, dark, light] = await page.evaluate(async () => { const b = await createImageBitmap(await quetzalli.blob()), c = new OffscreenCanvas(b.width, b.height).getContext('2d'); c.drawImage(b, 0, 0); const d = c.getImageData(0, 0, b.width, b.height).data; let lo = 255, hi = 0; for (let i = 0; i < d.length; i += 4) { lo = Math.min(lo, d[i]); hi = Math.max(hi, d[i]); } return [b.width, b.height, lo, hi]; });
  assert.deepEqual([w, h], [130, 90]); assert.ok(light > 120 && light - dark > 25, `range ${dark}..${light}`); await page.close();
});
test.after(() => browser?.close());
