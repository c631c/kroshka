/**
 * Dedicated ES Module Web Worker for kroshka WebAssembly compression.
 * Caches the compiled WebAssembly.Module while instantiating a fresh per-call
 * WebAssembly.Instance so linear memory is released back to GC after each job.
 */

/** @type {Promise<WebAssembly.Module> | null} */
let cachedModulePromise = null;
/** @type {string | null} */
let cachedUrlKey = null;

async function loadModuleFromUrl(url) {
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

function getModule(msg) {
  if (msg.wasmModule instanceof WebAssembly.Module) {
    return Promise.resolve(msg.wasmModule);
  }
  if (msg.wasmBytes instanceof ArrayBuffer) {
    return WebAssembly.compile(msg.wasmBytes);
  }
  const url = msg.wasmUrl || new URL('./kroshka.wasm', import.meta.url).href;
  if (cachedModulePromise && cachedUrlKey === url) {
    return cachedModulePromise;
  }
  const promise = loadModuleFromUrl(url).catch(err => {
    if (cachedModulePromise === promise) {
      cachedModulePromise = null;
      cachedUrlKey = null;
    }
    throw err;
  });
  cachedModulePromise = promise;
  cachedUrlKey = url;
  return promise;
}

self.addEventListener('message', async ev => {
  const msg = ev.data;
  if (!msg || typeof msg.id !== 'number') return;

  try {
    const module = await getModule(msg);
    const input = new Uint8Array(msg.bytes);

    const instance = await WebAssembly.instantiate(module, {
      env: {
        kroshka_progress(permille) {
          self.postMessage({
            id: msg.id,
            type: 'progress',
            fraction: Math.max(0, Math.min(1, permille / 1000)),
          });
        },
      },
    });

    const {
      memory,
      kroshka_alloc,
      kroshka_free,
      kroshka_compress,
    } = instance.exports;

    const inLen = input.byteLength;
    const inPtr = kroshka_alloc(inLen);
    if (!inPtr) {
      self.postMessage({ id: msg.id, type: 'result', bytes: null, usedCode: 0 });
      return;
    }
    const metaPtr = kroshka_alloc(8);
    if (!metaPtr) {
      kroshka_free(inPtr, inLen);
      self.postMessage({ id: msg.id, type: 'result', bytes: null, usedCode: 0 });
      return;
    }

    let outPtr = 0;
    let outLen = 0;
    try {
      new Uint8Array(memory.buffer, inPtr, inLen).set(input);
      const safeTarget = Number.isFinite(msg.targetMaxBytes) && msg.targetMaxBytes > 0
        ? Math.min(0x7fffffff, Math.floor(msg.targetMaxBytes))
        : 0;
      outPtr = kroshka_compress(
        inPtr,
        inLen,
        msg.presetCode >>> 0,
        safeTarget,
        metaPtr,
        metaPtr + 4,
      );
      if (!outPtr) {
        self.postMessage({ id: msg.id, type: 'result', bytes: null, usedCode: 0 });
        return;
      }
      const view = new DataView(memory.buffer);
      outLen = view.getUint32(metaPtr, true);
      const usedCode = view.getUint32(metaPtr + 4, true);
      if (!outLen || outLen >= inLen) {
        self.postMessage({ id: msg.id, type: 'result', bytes: null, usedCode: 0 });
        return;
      }
      const outBytes = new Uint8Array(memory.buffer, outPtr, outLen).slice();
      self.postMessage(
        { id: msg.id, type: 'result', bytes: outBytes.buffer, usedCode },
        [outBytes.buffer],
      );
    } finally {
      kroshka_free(inPtr, inLen);
      kroshka_free(metaPtr, 8);
      if (outPtr) {
        kroshka_free(outPtr, outLen);
      }
    }
  } catch (err) {
    self.postMessage({
      id: msg.id,
      type: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
});
