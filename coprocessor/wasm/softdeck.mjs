// softdeck.mjs — Freestanding WebAssembly v1 Loader & Parity Check for libsoftdeck
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = path.join(__dirname, 'softdeck.wasm');

export async function loadSoftDeckWasm() {
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  return instance.exports;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const exp = await loadSoftDeckWasm();
  const digest = BigInt.asUintN(64, exp.sd_abi_wasm_parity_digest(0x7012CAFE2026A5A5n, 0x9E3779B97F4A7C15n));
  console.log(JSON.stringify({
    module: 'libsoftdeck_wasm_v1',
    imports: 0,
    sizeof_warp: Number(exp.sd_abi_sizeof_warp()),
    wasm_parity_digest: '0x' + digest.toString(16).padStart(16, '0'),
  }));
}
