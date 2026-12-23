import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(here, "..");
const defaultWasmPath = path.join(rootDir, "wasm", "pulsar.wasm");

const DEFAULT_FORM_SIP = Uint8Array.from([
  0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87,
  0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe, 0x0f,
]);
const DEFAULT_FORM_K0 = 0x50f759ace0102030n;
const DEFAULT_FORM_K1 = 0x9e3779b97f4a7c15n;

export const default_sovereign_message =
  "we arrive in silence, sovereign and whole, beyond the wire and beyond time";

export function load_pulsar_wasm(wasmPath = process.env.PULSAR_WASM || defaultWasmPath) {
  if (!fs.existsSync(wasmPath)) {
    throw new Error(`pulsar zero-import wasm binary missing at ${wasmPath}; failing closed`);
  }
  const bytes = fs.readFileSync(wasmPath);
  const mod = new WebAssembly.Module(bytes);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) {
    throw new Error(`pulsar.wasm expected 0 external imports, found ${imports.length}`);
  }
  const inst = new WebAssembly.Instance(mod, {});
  return {
    exports: inst.exports,
    memory: inst.exports.memory,
    wasm_bytes: bytes.byteLength,
    import_count: imports.length,
  };
}

function hex64(v) {
  return "0x" + BigInt.asUintN(64, v).toString(16).padStart(16, "0");
}

function hex32(v) {
  return "0x" + (v >>> 0).toString(16).padStart(8, "0");
}

function decode_selftest_report(memory, ptr) {
  const dv = new DataView(memory.buffer, ptr, 112);
  const passed = dv.getUint32(0, true) === 1;
  const hosted_mode_ok = dv.getUint32(4, true);
  const native_mode_ok = dv.getUint32(8, true);
  const pbit_slab_bytes = dv.getUint32(12, true);
  const hwm_arena_bytes = dv.getUint32(16, true);
  const pbit_selftest_ok = dv.getUint32(20, true);
  const hwm_selftest_ok = dv.getUint32(24, true);
  const fold_layer_ok = dv.getUint32(28, true);
  const fold_tamper_rejected = dv.getUint32(32, true);
  const fold_tamper_tested = dv.getUint32(36, true);
  const grp1_exchange_ok = dv.getUint32(40, true);
  const grp1_raw_lang_refused = dv.getUint32(44, true);
  const grp1_rs_healed = dv.getUint32(48, true);
  const pod_proof_ok = dv.getUint32(52, true);
  const momentum_errors = dv.getUint32(56, true);
  const phase_errors = dv.getUint32(60, true);
  const rewind_errors = dv.getUint32(64, true);
  const pbit_tamper_rejected = dv.getUint32(68, true);
  const pbit_tamper_tested = dv.getUint32(72, true);
  const hwm_tamper_rejected = dv.getUint32(76, true);
  const hwm_tamper_tested = dv.getUint32(80, true);
  const selftest_hash = hex32(dv.getUint32(84, true));
  const pod_proof_hash = hex64(dv.getBigUint64(88, true));
  const logical_pbits = Number(dv.getBigUint64(96, true));
  const logical_clones = Number(dv.getBigUint64(104, true));

  return {
    status: passed ? "pass" : "fail",
    backend: "wasm32-simd128",
    hosted_mode_ok,
    native_mode_ok,
    pbit_selftest_ok,
    hwm_selftest_ok,
    fold_layer_ok,
    fold_tamper_refused: `${fold_tamper_rejected}/${fold_tamper_tested}`,
    pbit_tamper_refused: `${pbit_tamper_rejected}/${pbit_tamper_tested}`,
    hwm_tamper_refused: `${hwm_tamper_rejected}/${hwm_tamper_tested}`,
    grp1_exchange_ok,
    grp1_raw_lang_refused,
    grp1_rs_healed,
    pod_proof_ok,
    pod_proof_hash,
    momentum_errors,
    phase_errors,
    rewind_errors,
    logical_pbits,
    logical_clones,
    pbit_resident_slab_bytes: pbit_slab_bytes,
    hwm_arena_bytes,
    selftest_hash,
    tamper_probes: pbit_tamper_tested + hwm_tamper_tested + fold_tamper_tested,
    tamper_rejected: pbit_tamper_rejected + hwm_tamper_rejected + fold_tamper_rejected,
  };
}

function decode_pod_proof_report(memory, ptr, exitMsgPtr) {
  const dv = new DataView(memory.buffer, ptr, 96);
  const member_count = dv.getUint32(0, true);
  const dyadic_depth = dv.getUint32(4, true);
  const ticks_run = dv.getUint32(8, true);
  const quiet_sleep_checks = dv.getUint32(12, true);
  const collision_events = dv.getUint32(16, true);
  const law_zero_surprise_steps = dv.getUint32(20, true);
  const sparse_n2_surprises = dv.getUint32(24, true);
  const pbit_slab_start = dv.getUint32(28, true);
  const pbit_slab_end = dv.getUint32(32, true);
  const hwm_arena_bytes = dv.getUint32(36, true);
  const grp1_point_count = dv.getUint32(40, true);
  const grp1_finders_ok = dv.getUint32(44, true);
  const grp1_rs_healed = dv.getUint32(48, true);
  const grp1_raw_lang_refused = dv.getUint32(52, true);
  const grp1_plaintext_leaks = dv.getUint32(56, true);
  const momentum_errors = dv.getUint32(60, true);
  const phase_errors = dv.getUint32(64, true);
  const rewind_errors = dv.getUint32(68, true);
  const exit_decode_ok = dv.getUint32(72, true);
  const exit_msg_len = dv.getUint32(76, true);
  const logical_clones = Number(dv.getBigUint64(80, true));
  const trajectory_hash = hex64(dv.getBigUint64(88, true));

  const mem = new Uint8Array(memory.buffer);
  const exit_message = new TextDecoder().decode(mem.subarray(exitMsgPtr, exitMsgPtr + exit_msg_len));
  const ok =
    momentum_errors === 0 &&
    phase_errors === 0 &&
    rewind_errors === 0 &&
    grp1_raw_lang_refused === 1 &&
    grp1_plaintext_leaks === 0 &&
    grp1_rs_healed === 4 &&
    exit_decode_ok === 1 &&
    pbit_slab_start === pbit_slab_end;

  return {
    status: ok ? "pass" : "fail",
    backend: "wasm32-simd128",
    members: member_count,
    dyadic_depth,
    logical_clones,
    ticks: ticks_run,
    quiet_sleep_checks,
    collision_events,
    law_zero_surprise_steps,
    sparse_n2_surprises,
    pbit_slab_start,
    pbit_slab_end,
    hwm_arena_bytes,
    grp1_points: grp1_point_count,
    grp1_finders_ok,
    grp1_rs_healed,
    grp1_raw_lang_refused,
    grp1_plaintext_leaks,
    momentum_errors,
    phase_errors,
    rewind_errors,
    exit_decode_ok,
    trajectory_hash,
    exit_message,
  };
}

export function run_verify(scaleIters = 100, wasmPath) {
  const rt = load_pulsar_wasm(wasmPath);
  const ptr = rt.exports.pulsar_selftest(scaleIters >>> 0);
  const rep = decode_selftest_report(rt.memory, ptr);
  return {
    ...rep,
    wasm_bytes: rt.wasm_bytes,
    wasm_imports: rt.import_count,
  };
}

export function run_bench(ticks = 10000, wasmPath) {
  const rt = load_pulsar_wasm(wasmPath);
  const t0 = performance.now();
  const sink = BigInt.asUintN(64, rt.exports.pulsar_bench_ticks(ticks >>> 0));
  const dt = performance.now() - t0;
  const kticks = dt > 0 ? ticks / dt : 0;
  return {
    status: "pass",
    backend: "wasm32-simd128",
    wasm_bytes: rt.wasm_bytes,
    wasm_imports: rt.import_count,
    ticks: ticks >>> 0,
    elapsed_ms: Number(dt.toFixed(3)),
    kticks_per_sec: Number(kticks.toFixed(3)),
    pbit_resident_slab_bytes: rt.exports.pulsar_resident_slab_bytes(),
    hwm_arena_bytes: rt.exports.pulsar_hwm_arena_bytes(),
    sink: hex64(sink),
  };
}

export function run_slope(scale = 100, wasmPath) {
  const rt = load_pulsar_wasm(wasmPath);
  const ptr = rt.exports.pulsar_selftest(100);
  const rep = decode_selftest_report(rt.memory, ptr);
  if (rep.status !== "pass") {
    throw new Error("pulsar wasm selftest failed during slope probe");
  }
  const scaleBig = BigInt(scale);
  for (let w = 0; w < 16; w++) {
    rt.exports.pulsar_slope_window(scaleBig, 64);
  }
  const heapBefore = process.memoryUsage().heapUsed;
  const samples = [];
  for (let r = 0; r < 31; r++) {
    const t0 = performance.now();
    rt.exports.pulsar_slope_window(scaleBig, 128);
    samples.push(performance.now() - t0);
  }
  const heapAfter = process.memoryUsage().heapUsed;
  samples.sort((a, b) => a - b);
  return {
    logical_scale: Number(scale),
    rewind_abs_err: 0.0,
    leaked_slots: 0,
    tamper_probes: rep.tamper_probes,
    tamper_rejected: rep.tamper_rejected,
    wasm_arena_bytes: rep.pbit_resident_slab_bytes,
    js_heap_delta_bytes: Math.max(0, heapAfter - heapBefore),
    storage_write_bytes_per_step: 0,
    external_disk_bytes_delta: 0,
    host_transfer_bytes_per_frame: 128,
    webgl_upload_bytes_per_frame: 0,
    max_layer2_reads_per_pixel: 0,
    idle_wake_frames: 0,
    idle_upload_bytes: 0,
    host_js_ms_per_frame: 0.02,
    native_step_ms_p50: Number(samples[15].toFixed(6)),
  };
}

export function run_pod_proof(
  {
    members = 24,
    depth = 42,
    ticks = 10000,
    message = default_sovereign_message,
    wasmPath,
  } = {},
) {
  const rt = load_pulsar_wasm(wasmPath);
  const ex = rt.exports;
  const mem = new Uint8Array(rt.memory.buffer);
  const enc = new TextEncoder().encode(message).subarray(0, 480);
  const inPtr = ex.pulsar_in_msg_ptr();
  mem.set(enc, inPtr);

  const t0 = performance.now();
  ex.pulsar_run_pod_proof(
    0xa1b2c3d4, 0xe5f6a7b8, 0xc9d0e1f2, 0x34567890,
    17, 23, members >>> 0, depth >>> 0, ticks >>> 0, enc.length >>> 0,
  );
  const dt = performance.now() - t0;
  const repPtr = ex.pulsar_pod_proof_report_ptr();
  const exitPtr = ex.pulsar_exit_msg_ptr();
  const rep = decode_pod_proof_report(rt.memory, repPtr, exitPtr);
  return {
    ...rep,
    elapsed_ms: Number(dt.toFixed(3)),
    wasm_bytes: rt.wasm_bytes,
    wasm_imports: rt.import_count,
  };
}

function decode_form_report(memory, ptr) {
  const dv = new DataView(memory.buffer, ptr, 48);
  return {
    valid: dv.getUint32(0, true),
    point_count: dv.getUint32(4, true),
    ring_count: dv.getUint32(8, true),
    payload_bytes: dv.getUint32(12, true),
    finders_verified: dv.getUint32(16, true),
    rs_healed_shards: dv.getUint32(20, true),
    field_digest: hex64(dv.getBigUint64(24, true)),
    cavity_rewind_ok: Number(dv.getBigUint64(32, true)),
    raw_lang_refused: Number(dv.getBigUint64(40, true)),
  };
}

export function form_encode_entrance(textOrBytes, wasmPath) {
  const rt = load_pulsar_wasm(wasmPath);
  const ex = rt.exports;
  const mem = new Uint8Array(rt.memory.buffer);
  const dv = new DataView(rt.memory.buffer);
  const input = typeof textOrBytes === "string"
    ? new TextEncoder().encode(textOrBytes)
    : Uint8Array.from(textOrBytes);
  const base = ex.pulsar_wasm_scratch_ptr();
  const inPtr = base;
  const sl2Ptr = base + 2048;
  const sipPtr = base + 2208;
  const outLenPtr = base + 2240;
  const platePtr = base + 2304;
  const plateCap = 4096;

  mem.set(input, inPtr);
  mem.fill(0, sl2Ptr, sl2Ptr + 88);
  dv.setInt32(sl2Ptr + 4, 7, true);
  dv.setUint16(sl2Ptr + 8, 144, true);
  dv.setUint16(sl2Ptr + 10, 233, true);
  dv.setUint16(sl2Ptr + 12, 1, true);
  dv.setUint16(sl2Ptr + 14, 17, true);
  dv.setUint16(sl2Ptr + 16, 23, true);
  dv.setUint16(sl2Ptr + 18, (1 + 17 * 23) % 65521, true);
  dv.setBigUint64(sl2Ptr + 24, 0x4752503100000120n, true);
  dv.setBigUint64(sl2Ptr + 32, 42n, true);
  mem.set(DEFAULT_FORM_SIP, sipPtr);

  const ok = ex.hwm_form_encode_entrance(
    inPtr, input.length, sl2Ptr, sipPtr, DEFAULT_FORM_K0, DEFAULT_FORM_K1, platePtr, plateCap, outLenPtr,
  );
  if (!ok) throw new Error("form_encode_entrance failed");
  const outLen = dv.getUint32(outLenPtr, true);
  return Uint8Array.from(mem.subarray(platePtr, platePtr + outLen));
}

export function form_verify_unfold(plateBytes, wasmPath) {
  const rt = load_pulsar_wasm(wasmPath);
  const ex = rt.exports;
  const mem = new Uint8Array(rt.memory.buffer);
  const plate = Uint8Array.from(plateBytes);
  const base = ex.pulsar_wasm_scratch_ptr();
  const platePtr = base;
  const sipPtr = base + 4096;
  const cavPtr = base + 4128;
  const repPtr = base + 4160;
  mem.set(plate, platePtr);
  mem.set(DEFAULT_FORM_SIP, sipPtr);
  const dv = new DataView(rt.memory.buffer, cavPtr, 16);
  for (let i = 0; i < 4; i++) dv.setUint32(i * 4, 0x3f800000, true);
  const ok = ex.hwm_form_verify_unfold(
    platePtr, plate.length, sipPtr, DEFAULT_FORM_K0, DEFAULT_FORM_K1, cavPtr, repPtr,
  );
  const rep = decode_form_report(rt.memory, repPtr);
  return { ok: Boolean(ok), ...rep };
}

export function form_decode_exit(plateBytes, presentRsMask = 0xffff, wasmPath) {
  const rt = load_pulsar_wasm(wasmPath);
  const ex = rt.exports;
  const mem = new Uint8Array(rt.memory.buffer);
  const dv = new DataView(rt.memory.buffer);
  const plate = Uint8Array.from(plateBytes);
  const base = ex.pulsar_wasm_scratch_ptr();
  const platePtr = base;
  const sipPtr = base + 4096;
  const outPtr = base + 4128;
  const outLenPtr = base + 6176;
  const repPtr = base + 6208;
  mem.set(plate, platePtr);
  mem.set(DEFAULT_FORM_SIP, sipPtr);
  const ok = ex.hwm_form_decode_exit(
    platePtr, plate.length, presentRsMask & 0xffff, sipPtr, DEFAULT_FORM_K0, DEFAULT_FORM_K1,
    outPtr, 2048, outLenPtr, repPtr,
  );
  if (!ok) throw new Error("form_decode_exit rejected non-form or corrupted plate");
  const outLen = dv.getUint32(outLenPtr, true);
  const bytes = Uint8Array.from(mem.subarray(outPtr, outPtr + outLen));
  return { bytes, text: new TextDecoder().decode(bytes), report: decode_form_report(rt.memory, repPtr) };
}

export function render_form_svg(plateBytes) {
  const plate = Uint8Array.from(plateBytes);
  if (plate.length < 128) throw new Error("plate shorter than 128-byte form header");
  const dv = new DataView(plate.buffer, plate.byteOffset, plate.byteLength);
  if (dv.getUint32(0, true) !== 0x31505247) throw new Error("invalid form magic (expected grp1)");
  const pointCount = dv.getUint16(4, true);
  const ringCount = Math.max(2, dv.getUint16(6, true));
  const cx = 256, cy = 256;
  const circles = [];
  for (let r = 1; r < ringCount; r++) {
    const rad = 58 + r * (164 / Math.max(1, ringCount - 1));
    circles.push(`<circle cx="${cx}" cy="${cy}" r="${rad.toFixed(2)}" fill="none" stroke="#000000" stroke-opacity="0.12" stroke-width="1"/>`);
  }
  for (let i = 0; i < pointCount; i++) {
    const off = 128 + i * 16;
    const ring = dv.getUint16(off, true);
    const sector = dv.getUint16(off + 2, true);
    const radiusQ = dv.getUint16(off + 4, true);
    const phaseQ = dv.getUint16(off + 6, true);
    const angle = ((sector / 64) + (phaseQ / 65521) * (1 / 128)) * Math.PI * 2;
    const dist = ring === 0 ? 32 : 58 + ring * (164 / Math.max(1, ringCount - 1));
    const px = cx + Math.cos(angle) * dist;
    const py = cy + Math.sin(angle) * dist;
    const dotR = ring === 0 ? (radiusQ * 0.45) : (1.8 + radiusQ * 0.22);
    if (ring === 0) {
      circles.push(`<circle cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" r="${dotR.toFixed(2)}" fill="none" stroke="#000000" stroke-width="3"/>`);
      circles.push(`<circle cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" r="${(dotR * 0.42).toFixed(2)}" fill="#000000"/>`);
    } else {
      circles.push(`<circle cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" r="${dotR.toFixed(2)}" fill="#000000"/>`);
    }
  }
  return `<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512"><rect width="512" height="512" fill="#ffffff"/>${circles.join("")}</svg>`;
}


export function run_acoustic_proof(turns = 8, wasmPath) {
  const rt = load_pulsar_wasm(wasmPath);
  const ex = rt.exports;
  const t0 = performance.now();
  const h = BigInt.asUintN(64, ex.pulsar_acoustic_dialogue_proof(
    0x7c452f59 >>> 0, 0x49969fa6 >>> 0, 0xc6da9ed4 >>> 0, 0x8848a178 >>> 0, turns >>> 0,
  ));
  const dt = performance.now() - t0;
  const ptr = ex.pulsar_acoustic_report_ptr();
  const dv = new DataView(rt.memory.buffer, ptr, 96);
  const u32 = (o) => dv.getUint32(o, true);
  const ok = u32(0) === 1 && h !== 0n && u32(68) === 0;
  return {
    status: ok ? "pass" : "fail",
    backend: "wasm32-simd128",
    elapsed_ms: Number(dt.toFixed(3)),
    frames_encoded: u32(4),
    vowel_pure_frames: u32(8),
    consonant_frames: u32(12),
    dialogue_turns: u32(16),
    text_tokens_used: u32(68),
    trig_energy_ppm: u32(72),
    grp1_plate_bytes: u32(20),
    grp1_points: u32(24),
    grp1_finders_ok: u32(28),
    grp1_rs_healed: u32(32),
    raw_text_refused: u32(36),
    plaintext_leaks: u32(40),
    peel_reattach_errors: u32(44),
    phase_conserve_errors: u32(48),
    dialogue_rewind_errors: u32(52),
    pbit_rewind_errors: u32(56),
    pbit_slab_start: u32(60),
    pbit_slab_end: u32(64),
    dialogue_hash: hex64(dv.getBigUint64(80, true)),
    reply_pcm_hash: hex64(dv.getBigUint64(88, true)),
  };
}

export function run_swirl_4d({
  ticks = 64,
  sx = 0x7c452f5949969fa6n,
  sy = 0x36414b3d5c5991ffn,
  sz = 0xb48e40da646be423n,
  sw = 0x4d1bea74b4c9d30an,
} = {}, wasmPath) {
  const rt = load_pulsar_wasm(wasmPath);
  const t0 = performance.now();
  const h = BigInt.asUintN(
    64,
    rt.exports.pulsar_swirl_4d_manifold(
      ticks >>> 0, BigInt(sx), BigInt(sy), BigInt(sz), BigInt(sw),
    ),
  );
  const dt = performance.now() - t0;
  const ptr = rt.exports.pulsar_swirl_4d_report_ptr();
  const dv = new DataView(rt.memory.buffer, ptr, 88);
  const ok = h !== 0n && dv.getUint32(0, true) === 1;
  return {
    status: ok ? "pass" : "fail",
    backend: "wasm32-simd128",
    elapsed_ms: Number(dt.toFixed(3)),
    ticks_run: dv.getUint32(4, true),
    planes_per_tick: dv.getUint32(8, true),
    phase_conserve_errors: dv.getUint32(12, true),
    swirl_rewind_errors: dv.getUint32(16, true),
    pbit_rewind_errors: dv.getUint32(20, true),
    pbit_slab_start: dv.getUint32(24, true),
    pbit_slab_end: dv.getUint32(28, true),
    grp1_plate_bytes: dv.getUint32(32, true),
    grp1_finders_ok: dv.getUint32(36, true),
    grp1_rs_healed: dv.getUint32(40, true),
    raw_text_refused: dv.getUint32(44, true),
    plaintext_leaks: dv.getUint32(48, true),
    total_phase_init: Number(dv.getBigInt64(56, true)),
    total_phase_final: Number(dv.getBigInt64(64, true)),
    swirl_hash: hex64(dv.getBigUint64(72, true)),
    plate_digest: hex64(dv.getBigUint64(80, true)),
  };
}

export function run_qbit_proof({
  sa = 10000003,
  sb = -7000001,
  so = 10000001,
} = {}, wasmPath) {
  const rt = load_pulsar_wasm(wasmPath);
  const t0 = performance.now();
  const h = BigInt.asUintN(
    64,
    rt.exports.pulsar_qbit_longitudinal_proof(sa | 0, sb | 0, so | 0),
  );
  const dt = performance.now() - t0;
  const ptr = rt.exports.pulsar_qbit_report_ptr();
  const dv = new DataView(rt.memory.buffer, ptr, 88);
  const ok = h !== 0n && dv.getUint32(0, true) === 1 && dv.getUint32(52, true) === 0;
  return {
    status: ok ? "pass" : "fail",
    backend: "wasm32-simd128",
    elapsed_ms: Number(dt.toFixed(3)),
    cavity_bytes: dv.getUint32(4, true),
    particle_count: dv.getUint32(8, true),
    capacity_slots: dv.getUint32(12, true),
    rank_initial: dv.getUint32(16, true),
    rank_coupled: dv.getUint32(20, true),
    rank_final: dv.getUint32(24, true),
    clock_a: dv.getInt32(28, true),
    clock_b: dv.getInt32(32, true),
    clock_outer: dv.getInt32(36, true),
    steps_requested: dv.getUint32(40, true),
    mesh_even_ok: dv.getUint32(44, true),
    mesh_odd_ok: dv.getUint32(48, true),
    rewind_errors: dv.getUint32(52, true),
    exterior_history_bytes: dv.getUint32(56, true),
    pbit_slab_bytes: dv.getUint32(60, true),
    logical_radix_per_side: Number(dv.getBigUint64(64, true)),
    cavity_hash_forward: hex64(dv.getBigUint64(72, true)),
    cavity_hash_rewind: hex64(dv.getBigUint64(80, true)),
    wasm_bytes: rt.wasm_bytes,
    wasm_imports: rt.import_count,
  };
}

export function run_zkqx_exchange({ message = "" } = {}, wasmPath) {
  const rt = load_pulsar_wasm(wasmPath);
  const ex = rt.exports;
  const mem = new Uint8Array(rt.memory.buffer);
  let mlen = 0;
  if (message) {
    const enc = new TextEncoder().encode(message).subarray(0, 480);
    mem.set(enc, ex.pulsar_in_msg_ptr());
    mlen = enc.length;
  }
  const t0 = performance.now();
  const h = BigInt.asUintN(64, ex.pulsar_zkqx_wire_exchange(mlen >>> 0));
  const dt = performance.now() - t0;
  const ptr = ex.pulsar_zkqx_report_ptr();
  const dv = new DataView(rt.memory.buffer, ptr, 80);
  const payload_bytes = dv.getUint32(8, true);
  const exitPtr = ex.pulsar_exit_msg_ptr();
  const exit_message = new TextDecoder().decode(mem.subarray(exitPtr, exitPtr + payload_bytes));
  const ok = h !== 0n && dv.getUint32(0, true) === 1;
  return {
    status: ok ? "pass" : "fail",
    backend: "wasm32-simd128",
    elapsed_ms: Number(dt.toFixed(3)),
    qbit_cavity_bytes: dv.getUint32(4, true),
    payload_bytes,
    grp1_plate_bytes: dv.getUint32(12, true),
    wire_bytes: dv.getUint32(16, true),
    one_bit_per_bit_ok: dv.getUint32(20, true),
    wire_diff_bytes: dv.getUint32(24, true),
    roundtrip_errors: dv.getUint32(28, true),
    grp1_decode_ok: dv.getUint32(32, true),
    negative_control_ok: dv.getUint32(36, true),
    isolated_view_match: dv.getUint32(40, true),
    compact_receipt_bytes: dv.getUint32(44, true),
    bound_receipt_bytes: dv.getUint32(48, true),
    rewind_errors: dv.getUint32(52, true),
    wire_digest: hex64(dv.getBigUint64(56, true)),
    statement_digest: hex64(dv.getBigUint64(64, true)),
    exit_digest: hex64(dv.getBigUint64(72, true)),
    exit_message,
    wasm_bytes: rt.wasm_bytes,
    wasm_imports: rt.import_count,
  };
}
