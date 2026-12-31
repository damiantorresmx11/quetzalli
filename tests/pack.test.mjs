import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';
import { pbr, sphere } from './glb.mjs';

const dir = mkdtempSync(join(tmpdir(), 'qz-')), cli = new URL('../cli.mjs', import.meta.url).pathname.replace(/^\/([A-Z]:)/, '$1');
const run = (...a) => execFileSync(process.execPath, [cli, ...a], { cwd: dir, encoding: 'utf8' });
writeFileSync(join(dir, 'ball.glb'), sphere(pbr(.5, 0, 1)));

test('the raw bytes embedded in the page decode to the same scene', () => {
  run('pack', 'ball.glb'); run('pack', 'ball.glb', '--qz');
  const page = readFileSync(join(dir, 'ball.html')), tag = '<!--quetzalli-scene:', a = page.lastIndexOf(tag) + tag.length, out = [];
  let i = a; for (; page[i] !== 62; i++) out.push(page[i] === 61 ? page[++i] - 64 & 255 : page[i]);
  assert.equal(page.subarray(i - 2, i + 1).toString(), '-->');
  assert.deepEqual(Buffer.from(out.slice(0, -2)), readFileSync(join(dir, 'ball.qz')));
  assert.ok(page.subarray(0, a).every(b => b < 128), 'everything before the scene must be ASCII');
});

test('the container holds what it announces', () => {
  const b = readFileSync(join(dir, 'ball.qz')), n = b.readUInt32LE(4), k = b.readUInt32LE(8), s = b.readUInt32LE(12), meta = JSON.parse(b.subarray(12 + k * 4, 12 + k * 4 + n));
  assert.equal(b.subarray(0, 4).toString(), 'QZ01'); assert.equal(k, 1); assert.equal(meta.triangles, 64 * 31 * 2 );
  assert.ok(gunzipSync(b.subarray(12 + k * 4 + n, 12 + k * 4 + n + s)).length > 0);
});

test('titles are escaped and options reach the page', () => {
  run('pack', 'ball.glb', '-o', 'x.html', '--title', '</title><script>ñ', '--light', 'night', '--azimuth', '-20');
  const s = readFileSync(join(dir, 'x.html'), 'latin1');
  assert.ok(!s.includes('</title><script>ñ')); assert.ok(s.includes('&lt;/title&gt;&lt;script&gt;&#xf1;')); assert.ok(s.includes('"light":"night","azimuth":-20'));
});

test('mistakes are explained', () => {
  const r = (...a) => spawnSync(process.execPath, [cli, ...a], { cwd: dir, encoding: 'utf8' });
  writeFileSync(join(dir, 'bad.glb'), 'nope');
  for (const [a, m] of [[['pack', 'missing.glb'], /cannot read/], [['pack', 'bad.glb'], /quetzalli: /], [['pack', 'ball.glb', '--light', 'x'], /unknown light/], [['pack', 'ball.glb', '--fov', 'x'], /needs a number/]]) { const q = r(...a); assert.equal(q.status, 1); assert.match(q.stderr, m); }
});

test('Draco and meshopt files give the same model', () => {
  const read = f => { const b = readFileSync(f), n = b.readUInt32LE(4), k = b.readUInt32LE(8); return JSON.parse(b.subarray(12 + k * 4, 12 + k * 4 + n)); };
  for (const c of ['draco', 'meshopt']) {
    run('pack', fileURLToPath(new URL(`./fixtures/ball.${c}.glb`, import.meta.url)), '--qz', '-o', c + '.qz'); const m = read(join(dir, c + '.qz'));
    assert.equal(m.triangles, 24 * 11 * 2); m.lo.forEach(v => assert.ok(Math.abs(v + 1) < 2e-3, `${c} lower corner ${v}`)); assert.ok(Math.abs(m.step * 65535 - 2) < 5e-3);
  }
});
