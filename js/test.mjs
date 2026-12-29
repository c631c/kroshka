import test from 'node:test';
import assert from 'node:assert/strict';
import { compressPdf, verifyPdfStructure } from '../dist/index.js';

const encoder = new TextEncoder();
const decoder = new TextDecoder('latin1');

function makeUncompressedPdf(repeatLines = 120) {
  const streamBody = 'BT /F1 12 Tf 72 720 Td (Invoice item 001 - kroshka test line) Tj ET\n'.repeat(repeatLines);
  const objects = [
    '1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n',
    '2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n',
    '3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n',
    `4 0 obj\n<< /Length ${streamBody.length} >>\nstream\n${streamBody}\nendstream\nendobj\n`,
  ];
  let body = '%PDF-1.4\n';
  const offsets = [];
  for (const obj of objects) {
    offsets.push(body.length);
    body += obj;
  }
  const xrefOff = body.length;
  let xref = `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const off of offsets) xref += `${String(off).padStart(10, '0')} 00000 n \n`;
  return encoder.encode(
    `${body}${xref}trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOff}\n%%EOF\n`,
  );
}

test('compresses uncompressed PDF with FlateDecode and valid PDF 1.5 structure', async () => {
  const input = makeUncompressedPdf(150);
  const ticks = [];
  const result = await compressPdf(input, {
    preset: 'ebook',
    onProgress: f => ticks.push(f),
  });
  assert.ok(result, 'expected compressed result');
  assert.equal(verifyPdfStructure(result.bytes), true);
  assert.ok(result.outputBytes < input.byteLength * 0.25);
  assert.equal(result.presetUsed, 'ebook');
  assert.ok(ticks.length > 10, `expected >10 progress ticks, got ${ticks.length}`);
  assert.equal(ticks[ticks.length - 1], 1);
  for (let i = 1; i < ticks.length; i++) {
    assert.ok(ticks[i] >= ticks[i - 1], 'progress ticks must be monotonic');
  }
  assert.match(decoder.decode(result.bytes), /\/Filter\s*\/FlateDecode/);
});

test('skips encrypted PDFs safely', async () => {
  const encrypted = encoder.encode(
    '%PDF-1.7\n1 0 obj\n<< /Encrypt 2 0 R >>\nendobj\n' +
      ' '.repeat(200) +
      'xref\n0 1\n0000000000 65535 f \ntrailer\n<< /Size 1 /Encrypt 2 0 R >>\nstartxref\n100\n%%EOF\n',
  );
  const res = await compressPdf(encrypted);
  assert.equal(res, null);
});

test('skips digitally signed (/ByteRange) PDFs safely', async () => {
  const streamBody = 'BT /F1 12 Tf 72 720 Td (Signed contract) Tj ET\n'.repeat(120);
  const objects = [
    '1 0 obj\n<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] >> >>\nendobj\n',
    '2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n',
    '3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>\nendobj\n',
    `4 0 obj\n<< /Length ${streamBody.length} >>\nstream\n${streamBody}\nendstream\nendobj\n`,
    '5 0 obj\n<< /Type /Sig /ByteRange [0 100 200 300] >>\nendobj\n',
  ];
  let body = '%PDF-1.4\n';
  const offsets = [];
  for (const obj of objects) {
    offsets.push(body.length);
    body += obj;
  }
  const xrefOff = body.length;
  let xref = `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const off of offsets) xref += `${String(off).padStart(10, '0')} 00000 n \n`;
  const signedPdf = encoder.encode(
    `${body}${xref}trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOff}\n%%EOF\n`,
  );
  const res = await compressPdf(signedPdf);
  assert.equal(res, null);
});

test('honors AbortSignal immediately', async () => {
  const ac = new AbortController();
  ac.abort();
  await assert.rejects(() => compressPdf(makeUncompressedPdf(30), { signal: ac.signal }), {
    name: 'AbortError',
  });
});

test('verifyPdfStructure rejects truncated or non-PDF inputs', () => {
  assert.equal(verifyPdfStructure(encoder.encode('not a pdf')), false);
  assert.equal(verifyPdfStructure(encoder.encode('%PDF-1.7\n1 0 obj\n<<>>\nendobj\n')), false);
});

test('reports the default 5x goal and explicit misses without discarding savings', async () => {
  const input = makeUncompressedPdf(150);
  const normal = await compressPdf(input);
  assert.equal(normal.targetBytes, Math.floor(input.byteLength / 5));
  assert.equal(normal.targetMet, true);
  const tiny = await compressPdf(input, { targetMaxBytes: 1 });
  assert.equal(tiny.targetBytes, 1);
  assert.equal(tiny.targetMet, false);
  assert.ok(tiny.outputBytes < input.byteLength);
});
