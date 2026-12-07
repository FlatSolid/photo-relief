#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { execSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const DIST = path.join(ROOT, 'dist');
const ENTRY = path.join(ROOT, 'src', 'index.ts');

fs.rmSync(DIST, { recursive: true, force: true });
fs.mkdirSync(DIST, { recursive: true });

const shared = {
  entryPoints: [ENTRY],
  bundle: true,
  minify: true,
  sourcemap: true,
  target: ['es2022'],
  legalComments: 'none',
  banner: {
    js: '/* @flatsolid/photo-relief | MIT License | https://github.com/FlatSolid/photo-relief */',
  },
};

await Promise.all([
  esbuild.build({
    ...shared,
    format: 'esm',
    platform: 'neutral',
    outfile: path.join(DIST, 'index.mjs'),
  }),
  esbuild.build({
    ...shared,
    format: 'cjs',
    platform: 'neutral',
    outfile: path.join(DIST, 'index.cjs'),
  }),
]);

execSync('npx tsc -p tsconfig.build.json', { cwd: ROOT, stdio: 'inherit' });

const MAX_GZIP_BYTES = 35 * 1024;
console.log('\n=== Library Bundle Size Report ===');
for (const file of ['index.mjs', 'index.cjs']) {
  const full = path.join(DIST, file);
  const raw = fs.readFileSync(full);
  const gz = zlib.gzipSync(raw, { level: 9 });
  console.log(
    `  dist/${file.padEnd(16)} raw=${(raw.length / 1024).toFixed(2).padStart(6)} KB (${raw.length} B) | gzip=${(gz.length / 1024).toFixed(2).padStart(5)} KB (${gz.length} B)`
  );
  if (gz.length >= MAX_GZIP_BYTES) {
    throw new Error(`Bundle dist/${file} exceeded 35 KB gzip budget (${gz.length} B)`);
  }
}

const dtsPath = path.join(DIST, 'index.d.ts');
if (!fs.existsSync(dtsPath)) {
  throw new Error('Missing dist/index.d.ts after tsc emit.');
}
console.log('  dist/index.d.ts   generated successfully');
console.log('\n[PASS] All bundles built cleanly under 35 KB gzipped.');
