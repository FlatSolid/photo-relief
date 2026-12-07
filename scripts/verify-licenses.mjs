#!/usr/bin/env node
/**
 * Automated commercial compliance & leak-prevention gate:
 *  1. Verifies LICENSE (MIT, FlatSolid) and THIRD_PARTY_NOTICES.md required attributions
 *  2. Audits package.json (MIT, zero runtime deps) and package-lock.json (zero copyleft / NC)
 *  3. Audits src/ai/models.ts for permissive-only licenses, zero Base/Large/Giant Depth models,
 *     and zero external ONNX initializers
 *  4. Scans all repository files for zero private tokens, personal paths, internal brand names,
 *     hardcoded private asset domains, or competitor brand names
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

const errors = [];

// 1. LICENSE & THIRD_PARTY_NOTICES.md checks
const licensePath = path.join(ROOT, 'LICENSE');
if (!fs.existsSync(licensePath)) {
  errors.push('Missing LICENSE file.');
} else {
  const lic = fs.readFileSync(licensePath, 'utf8');
  if (
    !lic.includes('MIT License') ||
    !lic.includes('Copyright (c) 2026 FlatSolid') ||
    !lic.includes('Permission is hereby granted, free of charge')
  ) {
    errors.push('LICENSE file must contain standard MIT License text for Copyright (c) 2026 FlatSolid.');
  }
}

const noticesPath = path.join(ROOT, 'THIRD_PARTY_NOTICES.md');
if (!fs.existsSync(noticesPath)) {
  errors.push('Missing THIRD_PARTY_NOTICES.md.');
} else {
  const notices = fs.readFileSync(noticesPath, 'utf8');
  for (const required of [
    'Depth Anything V2 Small',
    'Apache-2.0',
    'ONNX Runtime Web',
    'MIT License',
    'Real-ESRGAN',
    'BSD-3-Clause',
  ]) {
    if (!notices.includes(required)) {
      errors.push(`THIRD_PARTY_NOTICES.md missing required attribution: ${required}`);
    }
  }
}

// 2. package.json & package-lock.json license audit
const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
if (pkg.license !== 'MIT') {
  errors.push(`package.json license must be "MIT", got "${pkg.license}".`);
}
if (pkg.dependencies && Object.keys(pkg.dependencies).length > 0) {
  errors.push(`Runtime dependencies must be empty (got: ${Object.keys(pkg.dependencies).join(', ')}).`);
}

const DISALLOWED_LICENSE_RE = /\b(A?GPL|LGPL|SSPL|CC-BY-NC|BSL|NON-?COMMERCIAL)\b/i;

const lockPath = path.join(ROOT, 'package-lock.json');
let auditedPackages = 0;
if (fs.existsSync(lockPath)) {
  const lock = JSON.parse(fs.readFileSync(lockPath, 'utf8'));
  const entries = lock.packages || {};
  for (const [pkgKey, meta] of Object.entries(entries)) {
    if (!pkgKey) continue;
    auditedPackages++;
    const lic = typeof meta.license === 'string' ? meta.license : JSON.stringify(meta.license || '');
    if (DISALLOWED_LICENSE_RE.test(lic)) {
      errors.push(`Disallowed license "${lic}" on package "${pkgKey}".`);
    }
  }
} else {
  errors.push('Missing package-lock.json for dependency license audit.');
}

// 3. Model registry audit (strictly MIT / Apache-2.0 / BSD-3-Clause, Small-only Depth Anything V2)
const modelsPath = path.join(ROOT, 'src/ai/models.ts');
let licenseMatches = [];
if (!fs.existsSync(modelsPath)) {
  errors.push('Missing src/ai/models.ts.');
} else {
  const modelsSrc = fs.readFileSync(modelsPath, 'utf8');
  licenseMatches = [...modelsSrc.matchAll(/license:\s*['"]([^'"]+)['"]/g)].map((m) => m[1]);
  if (licenseMatches.length === 0) {
    errors.push('No model/runtime licenses found in src/ai/models.ts.');
  }
  for (const l of licenseMatches) {
    if (!['MIT', 'Apache-2.0', 'BSD-3-Clause'].includes(l)) {
      errors.push(`Disallowed artifact license in src/ai/models.ts: ${l}`);
    }
  }
  if (/depth-anything-v2-(base|large|giant)/i.test(modelsSrc)) {
    errors.push('Non-commercial Depth Anything V2 Base/Large/Giant model detected in src/ai/models.ts.');
  }
  if (/externalInitializers:\s*[1-9]/.test(modelsSrc)) {
    errors.push('Non-zero externalInitializers detected in src/ai/models.ts.');
  }
}

// 4. Leak & competitor-name audit across all repository files
const FORBIDDEN_PATTERNS = [
  { label: 'private platform token', re: /\bgefeisites\b/i },
  { label: 'private analytics token', re: /\bpvuv\b/i },
  { label: 'private monetization token', re: /\badblock\b/i },
  { label: 'private owner handle', re: /\bbllli\b/i },
  { label: 'personal home directory path', re: /\/Users\/[a-zA-Z0-9._-]+\// },
  { label: 'legacy PascalCase brand name', re: /\bSvgToSTL\b/ },
  { label: 'legacy scoped package', re: /@svgtostl\b/i },
  { label: 'internal monorepo scope', re: /@svg-stl\b/i },
  { label: 'internal monorepo name', re: /\bsvg-stl-studio\b/i },
  { label: 'hardcoded private AI CDN domain', re: /ai\.svgtostl\.org/i },
  { label: 'internal project name', re: /\bbakecad\b/i },
  { label: 'internal workspace/tool name', re: /\borca\b/i },
  { label: 'disallowed copyleft package', re: /@imgly\/background-removal/i },
  { label: 'disallowed non-commercial model', re: /\b(briaai|bria\s+rmbg|rmbg-?1\.4|rmbg-?2\.0)\b/i },
  {
    label: 'named competitor brand',
    re: /\b(vextrude|flip3d|imagetostl|convert3d|meshcast|cookiecad|svg2stl|meshy|tripo|remove\.bg|photoroom|canva|cuttle\.xyz)\b/i,
  },
];

const SKIP_DIRS = new Set(['node_modules', '.git', '.cache', 'dist', 'coverage']);
const TEXT_EXTS = new Set([
  '.ts', '.tsx', '.js', '.mjs', '.cjs', '.json', '.md', '.html', '.css', '.sh', '.yml', '.yaml',
]);

let scannedFiles = 0;

function walk(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (SKIP_DIRS.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walk(full);
      continue;
    }
    const rel = path.relative(ROOT, full);
    if (entry.name.endsWith('.onnx')) {
      errors.push(`Binary ONNX weight file must not be committed: ${rel}`);
      continue;
    }
    // Exclude this audit script's own regex patterns and npm lockfile
    if (rel === 'scripts/verify-licenses.mjs' || rel === 'package-lock.json') continue;
    const ext = path.extname(entry.name).toLowerCase();
    if (!TEXT_EXTS.has(ext) && entry.name !== 'LICENSE') continue;
    scannedFiles++;
    const content = fs.readFileSync(full, 'utf8');
    for (const rule of FORBIDDEN_PATTERNS) {
      const m = rule.re.exec(content);
      if (m) {
        errors.push(`Forbidden ${rule.label} ("${m[0]}") in ${rel}`);
      }
    }
  }
}

walk(ROOT);

if (errors.length > 0) {
  console.error('COMPLIANCE & LICENSE GATE FAILED:');
  for (const e of errors) console.error(`  - ${e}`);
  process.exit(1);
}

console.log(
  `[PASS] License & compliance gate passed: MIT package, 0 runtime deps, ${auditedPackages} lockfile packages audited, ${licenseMatches.length} permissive artifact entries, ${scannedFiles} repository files clean (0 leaks, 0 disallowed licenses, 0 competitor names).`
);
