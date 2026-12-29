/**
 * kroshka — Standalone Rust/WebAssembly PDF compressor SDK.
 * Runs off the main thread in an ES Module Web Worker in browsers (with instant
 * AbortSignal termination and live progress) and directly via WebAssembly in Node.js.
 */

const PRESET_TO_CODE = {
  auto: 0,
  screen: 1,
  ebook: 2,
  printer: 3,
  prepress: 4,
  scan: 5,
  lossless: 6,
};

const CODE_TO_PRESET = {
  1: 'screen',
  2: 'ebook',
  3: 'printer',
  4: 'prepress',
  5: 'scan',
  6: 'lossless',
};

const latin1Decoder = new TextDecoder('latin1');
const WORKER_IDLE_TIMEOUT_MS = 30_000;

/** @type {Promise<WebAssembly.Module> | null} */
let cachedModulePromise = null;
/** @type {unknown} */
let cachedModuleKey = null;

/** @type {Worker | null} */
let sharedWorker = null;
/** @type {ReturnType<typeof setTimeout> | null} */
let idleTimer = null;
let workerBusy = false;
let nextJobId = 1;

function createAbortError(signal) {
  if (signal && signal.reason !== undefined) return signal.reason;
  if (typeof DOMException !== 'undefined') {
    return new DOMException('The operation was aborted.', 'AbortError');
  }
  const err = new Error('The operation was aborted.');
  err.name = 'AbortError';
  return err;
}

function throwIfAborted(signal) {
  if (signal?.aborted) {
    throw createAbortError(signal);
  }
}

function lastIndexOfAscii(haystack, needle) {
  const nLen = needle.length;
  if (nLen === 0 || haystack.byteLength < nLen) return -1;
  const first = needle.charCodeAt(0);
  outer: for (let i = haystack.byteLength - nLen; i >= 0; i--) {
    if (haystack[i] !== first) continue;
    for (let j = 1; j < nLen; j++) {
      if (haystack[i + j] !== needle.charCodeAt(j)) continue outer;
    }
    return i;
  }
  return -1;
}

/**
 * Lightweight structural verification for PDF 1.0-2.0 buffers
 * (supports both classic `xref` tables and PDF 1.5+ `/Type/XRef` streams).
 */
export function verifyPdfStructure(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 64) return false;
  const head = latin1Decoder.decode(bytes.subarray(0, 8));
  if (!head.startsWith('%PDF-')) return false;
  const eofIdx = lastIndexOfAscii(bytes, '%%EOF');
  if (eofIdx < 0) return false;
  const startxrefIdx = lastIndexOfAscii(bytes, 'startxref');
  if (startxrefIdx < 0 || startxrefIdx > eofIdx) return false;
  const offsetStr = latin1Decoder.decode(bytes.subarray(startxrefIdx + 9, eofIdx)).trim();
  const xrefOffset = Number(offsetStr);
  if (!Number.isSafeInteger(xrefOffset) || xrefOffset <= 0 || xrefOffset >= startxrefIdx) return false;
  const probe = latin1Decoder.decode(bytes.subarray(xrefOffset, Math.min(startxrefIdx, xrefOffset + 256)));
  if (probe.startsWith('xref')) return true;
  return /^\d+\s+\d+\s+obj\b/.test(probe) && /\/Type\s*\/XRef\b/.test(probe);
}

function isNodeRuntime() {
  return typeof process !== 'undefined' && Boolean(process.versions && process.versions.node);
}

function defaultWasmUrl() {
  return new URL('./kroshka.wasm', import.meta.url);
}

async function compileWasmModule(wasmSource) {
  if (wasmSource instanceof WebAssembly.Module) {
    return wasmSource;
  }
  if (wasmSource instanceof ArrayBuffer) {
    return WebAssembly.compile(wasmSource);
  }
  if (ArrayBuffer.isView(wasmSource)) {
    const slice = wasmSource.buffer.slice(
      wasmSource.byteOffset,
      wasmSource.byteOffset + wasmSource.byteLength,
    );
    return WebAssembly.compile(slice);
  }

  const url = wasmSource instanceof URL
    ? wasmSource
    : typeof wasmSource === 'string'
      ? new URL(wasmSource, import.meta.url)
      : defaultWasmUrl();

  if (url.protocol === 'file:' || (isNodeRuntime() && typeof fetch !== 'function')) {
    const fsSpec = 'node:' + 'fs/promises';
    const { readFile } = await import(/* @vite-ignore */ fsSpec);
    const bytes = await readFile(url);
    return WebAssembly.compile(bytes);
  }

  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch kroshka.wasm (${response.status} ${response.statusText})`);
  }
  if (typeof WebAssembly.compileStreaming === 'function') {
    const ct = response.headers.get('content-type') || '';
    if (ct.includes('application/wasm')) {
      return WebAssembly.compileStreaming(response);
    }
  }
  return WebAssembly.compile(await response.arrayBuffer());
}

function getWasmModule(wasmSource) {
  const key = wasmSource === undefined ? '__default__' : wasmSource;
  if (cachedModulePromise && cachedModuleKey === key) {
    return cachedModulePromise;
  }
  const promise = compileWasmModule(wasmSource).catch(err => {
    if (cachedModulePromise === promise) {
      cachedModulePromise = null;
      cachedModuleKey = null;
    }
    throw err;
  });
  cachedModulePromise = promise;
  cachedModuleKey = key;
  return promise;
}

/**
 * Preloads and compiles the WebAssembly module ahead of time.
 */
export async function initKroshka(wasmSource) {
  await getWasmModule(wasmSource);
}

function runInDirectWasm(module, bytes, presetCode, targetMaxBytes, onProgress) {
  return WebAssembly.instantiate(module, {
    env: {
      kroshka_progress(permille) {
        if (onProgress) {
          onProgress(Math.max(0, Math.min(1, permille / 1000)));
        }
      },
    },
  }).then(instance => {
    const {
      memory,
      kroshka_alloc,
      kroshka_free,
      kroshka_compress,
    } = instance.exports;

    const inLen = bytes.byteLength;
    const inPtr = kroshka_alloc(inLen);
    if (!inPtr) return null;
    const metaPtr = kroshka_alloc(8);
    if (!metaPtr) {
      kroshka_free(inPtr, inLen);
      return null;
    }

    let outPtr = 0;
    let outLen = 0;
    try {
      new Uint8Array(memory.buffer, inPtr, inLen).set(bytes);
      outPtr = kroshka_compress(inPtr, inLen, presetCode, targetMaxBytes, metaPtr, metaPtr + 4);
      if (!outPtr) return null;
      const view = new DataView(memory.buffer);
      outLen = view.getUint32(metaPtr, true);
      const usedCode = view.getUint32(metaPtr + 4, true);
      if (!outLen || outLen >= inLen) return null;
      const outBytes = new Uint8Array(memory.buffer, outPtr, outLen).slice();
      return { outBytes, usedCode };
    } finally {
      kroshka_free(inPtr, inLen);
      kroshka_free(metaPtr, 8);
      if (outPtr) {
        kroshka_free(outPtr, outLen);
      }
    }
  });
}

function clearIdleTimer() {
  if (idleTimer !== null) {
    clearTimeout(idleTimer);
    idleTimer = null;
  }
}

function scheduleIdleTerminate() {
  clearIdleTimer();
  idleTimer = setTimeout(() => {
    idleTimer = null;
    if (!workerBusy && sharedWorker) {
      sharedWorker.terminate();
      sharedWorker = null;
    }
  }, WORKER_IDLE_TIMEOUT_MS);
}

/**
 * Terminates any idle background Web Worker managed by kroshka.
 */
export function terminateKroshkaWorker() {
  clearIdleTimer();
  if (sharedWorker) {
    sharedWorker.terminate();
    sharedWorker = null;
    workerBusy = false;
  }
}

function spawnWorker() {
  return new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
}

function runInWorker(bytes, presetCode, targetMaxBytes, options) {
  const { signal, onProgress, wasmSource } = options;
  throwIfAborted(signal);

  clearIdleTimer();
  const isDedicated = workerBusy;
  let worker;
  if (!isDedicated && sharedWorker) {
    worker = sharedWorker;
  } else {
    worker = spawnWorker();
    if (!isDedicated) sharedWorker = worker;
  }
  if (!isDedicated) workerBusy = true;

  const jobId = nextJobId++;

  return new Promise((resolve, reject) => {
    let settled = false;

    const cleanup = terminateNow => {
      worker.removeEventListener('message', onMessage);
      worker.removeEventListener('error', onError);
      signal?.removeEventListener('abort', onAbort);
      if (terminateNow || isDedicated) {
        worker.terminate();
        if (sharedWorker === worker) sharedWorker = null;
      }
      if (!isDedicated) {
        workerBusy = false;
        if (sharedWorker) scheduleIdleTerminate();
      }
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup(true);
      reject(createAbortError(signal));
    };

    const onError = ev => {
      if (settled) return;
      settled = true;
      cleanup(true);
      reject(new Error(ev?.message || 'kroshka worker error'));
    };

    const onMessage = ev => {
      const msg = ev.data;
      if (!msg || msg.id !== jobId) return;
      if (msg.type === 'progress') {
        onProgress?.(msg.fraction);
        return;
      }
      if (settled) return;
      settled = true;
      if (msg.type === 'error') {
        cleanup(true);
        reject(new Error(msg.message || 'kroshka compression failed'));
        return;
      }
      cleanup(false);
      if (!msg.bytes) {
        resolve(null);
        return;
      }
      resolve({
        outBytes: new Uint8Array(msg.bytes),
        usedCode: msg.usedCode || 2,
      });
    };

    worker.addEventListener('message', onMessage);
    worker.addEventListener('error', onError);
    signal?.addEventListener('abort', onAbort, { once: true });

    // Copy input bytes so the caller's Uint8Array is never detached by transfer.
    const inputCopy = bytes.slice();
    const payload = {
      id: jobId,
      bytes: inputCopy.buffer,
      presetCode,
      targetMaxBytes,
    };
    const transfer = [inputCopy.buffer];

    if (wasmSource instanceof WebAssembly.Module) {
      payload.wasmModule = wasmSource;
    } else if (wasmSource instanceof ArrayBuffer) {
      const copy = wasmSource.slice(0);
      payload.wasmBytes = copy;
      transfer.push(copy);
    } else if (ArrayBuffer.isView(wasmSource)) {
      const copy = wasmSource.buffer.slice(
        wasmSource.byteOffset,
        wasmSource.byteOffset + wasmSource.byteLength,
      );
      payload.wasmBytes = copy;
      transfer.push(copy);
    } else if (wasmSource instanceof URL) {
      payload.wasmUrl = wasmSource.href;
    } else if (typeof wasmSource === 'string') {
      payload.wasmUrl = new URL(wasmSource, import.meta.url).href;
    }

    worker.postMessage(payload, transfer);
  });
}

/**
 * Compresses a PDF buffer using the Rust/WebAssembly kroshka engine.
 * Returns `null` if the PDF is encrypted, digitally signed (`/ByteRange`), invalid,
 * or cannot be reduced strictly below its original byte length.
 */
export async function compressPdf(bytes, options = {}) {
  const {
    preset = 'auto',
    targetMaxBytes = 0,
    signal,
    onProgress,
    useWorker = true,
    wasmSource,
  } = options;

  throwIfAborted(signal);
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 64) {
    return null;
  }
  const head = latin1Decoder.decode(bytes.subarray(0, 8));
  if (!head.startsWith('%PDF-')) {
    return null;
  }

  const presetCode = PRESET_TO_CODE[preset] ?? 0;
  const safeTarget = Number.isFinite(targetMaxBytes) && targetMaxBytes > 0
    ? Math.floor(targetMaxBytes)
    : 0;

  let rawResult = null;
  const canUseWorker = useWorker && typeof Worker !== 'undefined' && !isNodeRuntime();

  if (canUseWorker) {
    try {
      rawResult = await runInWorker(bytes, presetCode, safeTarget, {
        signal,
        onProgress,
        wasmSource,
      });
    } catch (err) {
      if (signal?.aborted) throw err;
      // Fallback to direct WASM execution if Worker creation is blocked by environment CSP.
      const module = await getWasmModule(wasmSource);
      throwIfAborted(signal);
      rawResult = await runInDirectWasm(module, bytes, presetCode, safeTarget, onProgress);
    }
  } else {
    const module = await getWasmModule(wasmSource);
    throwIfAborted(signal);
    rawResult = await runInDirectWasm(module, bytes, presetCode, safeTarget, onProgress);
  }

  throwIfAborted(signal);
  if (!rawResult || !rawResult.outBytes || rawResult.outBytes.byteLength >= bytes.byteLength) {
    return null;
  }
  if (!verifyPdfStructure(rawResult.outBytes)) {
    return null;
  }

  const inputBytes = bytes.byteLength;
  const outputBytes = rawResult.outBytes.byteLength;
  const targetBytes = safeTarget || Math.floor(inputBytes / 5);
  return {
    bytes: rawResult.outBytes,
    inputBytes,
    outputBytes,
    targetBytes,
    targetMet: outputBytes <= targetBytes,
    savedBytes: inputBytes - outputBytes,
    ratio: outputBytes / inputBytes,
    presetUsed: CODE_TO_PRESET[rawResult.usedCode] ?? 'ebook',
  };
}
