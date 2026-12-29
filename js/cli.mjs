#!/usr/bin/env node
import { readFile, writeFile } from 'node:fs/promises';
import { basename, dirname, extname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { compressPdf } from './index.js';

function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
}

function usage() {
  console.error(
    'Usage: kroshka-wasm <input.pdf> [output.pdf] [--preset auto|screen|ebook|printer|prepress|scan|lossless] [--max-bytes N]',
  );
  process.exit(2);
}

const args = process.argv.slice(2);
if (args.length === 0 || args.includes('-h') || args.includes('--help')) usage();

let preset = 'ebook';
let targetMaxBytes = 0;
const positional = [];

for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === '--preset' || a === '-p') {
    preset = args[++i] || 'ebook';
  } else if (a === '--max-bytes') {
    targetMaxBytes = Number(args[++i] || 0);
  } else {
    positional.push(a);
  }
}

const inputPath = positional[0];
if (!inputPath) usage();

const outputPath = positional[1] || join(
  dirname(inputPath),
  `${basename(inputPath, extname(inputPath))}.compressed.pdf`,
);

const inputBytes = new Uint8Array(await readFile(inputPath));
const t0 = performance.now();
const result = await compressPdf(inputBytes, { preset, targetMaxBytes });
const elapsedMs = performance.now() - t0;

if (!result) {
  console.log(`${inputPath}: unchanged, size goal missed (${formatBytes(inputBytes.byteLength)}) in ${elapsedMs.toFixed(1)} ms`);
  process.exit(0);
}

await writeFile(outputPath, result.bytes);
const pct = ((1 - result.ratio) * 100).toFixed(1);
console.log(
  `${inputPath} -> ${outputPath} | ${formatBytes(result.inputBytes)} -> ${formatBytes(result.outputBytes)} (-${pct}%, preset=${result.presetUsed}, goal ${result.targetMet ? 'met' : 'missed'}) in ${elapsedMs.toFixed(1)} ms`,
);
