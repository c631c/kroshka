export type KroshkaPreset =
  | 'auto'
  | 'screen'
  | 'ebook'
  | 'printer'
  | 'prepress'
  | 'scan'
  | 'lossless';

export type WasmSource =
  | string
  | URL
  | ArrayBuffer
  | ArrayBufferView
  | WebAssembly.Module;

export interface CompressPdfOptions {
  /** Compression preset (default: 'auto', which starts at 'ebook' and escalates when targetMaxBytes is exceeded). */
  preset?: KroshkaPreset;
  /** Target in bytes, defaulting to 20% of the input. A smaller copy can still exceed this goal. */
  targetMaxBytes?: number;
  /** Optional cancellation signal. In browsers, immediately terminates the active worker on abort. */
  signal?: AbortSignal;
  /** Optional progress callback receiving a normalized fraction in [0, 1]. */
  onProgress?: (fraction: number) => void;
  /** Use an off-main-thread Web Worker in browsers when available (default: true). */
  useWorker?: boolean;
  /** Optional custom location, bytes, or pre-compiled module for kroshka.wasm. */
  wasmSource?: WasmSource;
}

export interface CompressPdfResult {
  /** Compressed PDF payload. */
  bytes: Uint8Array;
  /** Original input size in bytes. */
  inputBytes: number;
  /** Compressed output size in bytes. */
  outputBytes: number;
  /** Per-file byte goal and result. */
  targetBytes: number;
  targetMet: boolean;
  /** Byte reduction (`inputBytes - outputBytes`). */
  savedBytes: number;
  /** Output-to-input ratio (`outputBytes / inputBytes`). */
  ratio: number;
  /** Winning compression preset used for the final output. */
  presetUsed: Exclude<KroshkaPreset, 'auto'>;
}

/**
 * Compresses a PDF buffer using the Rust/WebAssembly kroshka engine.
 * Returns `null` if the PDF is encrypted, digitally signed (`/ByteRange`), invalid,
 * or cannot be reduced strictly below its original byte length.
 */
export function compressPdf(
  bytes: Uint8Array,
  options?: CompressPdfOptions,
): Promise<CompressPdfResult | null>;

/**
 * Lightweight structural verification for PDF 1.0-2.0 buffers
 * (supports both classic `xref` tables and PDF 1.5+ `/Type/XRef` streams).
 */
export function verifyPdfStructure(bytes: Uint8Array): boolean;

/**
 * Preloads and compiles the `kroshka.wasm` WebAssembly module ahead of time.
 */
export function initKroshka(wasmSource?: WasmSource): Promise<void>;

/**
 * Releases any idle background Web Worker managed by the library.
 */
export function terminateKroshkaWorker(): void;
