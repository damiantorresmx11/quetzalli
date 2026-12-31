// Assembles the packing page into site/. Example scenes are read from examples/*.qz when present.
import { cp, mkdir, rm, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
await rm('site', { recursive: true, force: true }); await mkdir('site');
for (const f of ['viewer', 'dist', 'vendor', 'pack.mjs', 'decompress.mjs']) await cp(f, `site/${f}`, { recursive: true });
await cp('web', 'site', { recursive: true });
if (existsSync('examples')) await cp('examples', 'site/examples', { recursive: true });
await writeFile('site/.nojekyll', '');
console.log('site/ ready');
