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
const args = ['--no-sandbox', '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-webgpu-adapter=swiftshader', '--ignore-gpu-blocklist'];
const browser = await chromium?.launch({ executablePath: process.env.CHROME, channel: process.env.CHROME ? undefined : 'chrome', headless: true, args }).catch(() => null);
const skip = browser ? false : 'needs playwright-core and Chrome', dir = mkdtempSync(join(tmpdir(), 'qz-')), cli = fileURLToPath(new URL('../cli.mjs', import.meta.url));

async function render(glb, options, size = 160, patch = s => s) {
  writeFileSync(join(dir, 'm.glb'), glb); execFileSync(process.execPath, [cli, 'pack', 'm.glb'], { cwd: dir });
  let s = readFileSync(join(dir, 'm.html'), 'latin1'); s = patch(s.replace(/OPTIONS=\{.*?\}/, () => 'OPTIONS=' + JSON.stringify({ ...options, scale: 1 }))); writeFileSync(join(dir, 'm.html'), s, 'latin1');
  const page = await browser.newPage({ viewport: { width: size, height: size } }); await page.goto(pathToFileURL(join(dir, 'm.html')).href);
  await page.waitForFunction(n => window.failed || window.quetzalli?.samples >= n, options.samples, { timeout: 240000 });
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
  const r = await render(sphere(m), { furnace: 1, bounces: 24, samples: 48 }), v = mean(r, d => d < .4);
  assert.ok(v >= lo && v <= hi, `mean radiance ${v}`); assert.ok(Math.abs(mean(r, d => d > 1.15) - 1) < 1e-3);
});

test('a thin film has the colours of the glTF specification', { skip }, async () => {
  // reference: Khronos formulation evaluated in double precision at normal incidence, F0 0.35, 430 nm, index 1.45
  const r = await render(sphere(pbr(.35, 1, 0, { KHR_materials_iridescence: { iridescenceFactor: 1, iridescenceIor: 1.45, iridescenceThicknessMaximum: 430 } })), { furnace: 1, samples: 32 }), c = r.at(r.w >> 1, r.h >> 1);
  [.45, .17, .24].forEach((v, k) => assert.ok(Math.abs(c[k] - v) < .03, `centre ${c}`));
});

test('direct light sampling agrees with brute force', { skip }, async () => {
  const cut = s => s.replaceAll('e = min(e, vec3f(20.0));', '').replace('l = min(l, vec3f(60.0));', ''), g = sphere(pbr(.6, 0, .4)), o = { light: 'studio' };
  const a = await render(g, { ...o, samples: 128 }, 96, cut), b = await render(g, { ...o, samples: 700 }, 96, s => cut(s).replace('if (C.lights > 0u) {', 'if (false) {').replace('if (pb > 0.0) { let pl', 'if (false) { let pl'));
  const q = mean(a, () => true) / mean(b, () => true); assert.ok(Math.abs(q - 1) < .015, `ratio ${q}`);
});
test.after(() => browser?.close());
