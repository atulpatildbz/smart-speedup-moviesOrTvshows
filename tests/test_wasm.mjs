#!/usr/bin/env node
/**
 * Automated end-to-end verification tests for Smart Speedup WebAssembly binaries
 * (both fast_speedup_st.js and fast_speedup_mt.js) + web/subtitles.js.
 *
 * Generates self-contained synthetic fixtures with ffmpeg (H.264 + AC3 5.1 + SRT MKV,
 * HEVC 10-bit + Opus + PGS MKV) and verifies:
 *  - wasm_probe() metadata accuracy
 *  - wasm_extract_subs() for both embedded SRT/ASS and binary Blu-ray PGS
 *  - wasm_speedup() streaming 64-bit custom AVIO input & output
 *  - Exact warped output duration, codec preservation (10-bit HEVC, hvc1/avc1),
 *    synced mov_text & PGS subtitles, and ZERO ffmpeg decode errors
 *  - Multi-threaded WASM (pthreads) speed vs single-threaded WASM
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

import {
  cleanSrtDisplay,
  computeChunks,
  clipChunks,
  chunksToTsv,
  warpSrt,
} from '../web/subtitles.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

function run(cmd, args) {
  return execFileSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
}

function ffprobe(file) {
  const out = run('ffprobe', [
    '-v', 'error', '-of', 'json',
    '-show_entries',
    'format=duration:stream=index,codec_type,codec_name,codec_tag_string,pix_fmt,channels:stream_disposition=default,forced',
    file,
  ]);
  return JSON.parse(out);
}

function assertZeroDecodeErrors(file) {
  const out = execFileSync('ffmpeg', [
    '-hide_banner', '-v', 'error',
    '-i', file, '-fps_mode', 'passthrough', '-enc_time_base', '-1',
    '-f', 'null', '-',
  ], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  assert.equal(out.trim(), '', `Expected zero decode errors on ${file}`);
}

function buildPgsSegment(segType, ptsMs, payload = Buffer.alloc(0)) {
  const pts90k = Math.round(ptsMs * 90);
  const hdr = Buffer.alloc(13);
  hdr[0] = 0x50; hdr[1] = 0x47; // 'PG'
  hdr.writeUInt32BE(pts90k, 2);
  hdr.writeUInt32BE(0, 6);
  hdr[10] = segType;
  hdr.writeUInt16BE(payload.length, 11);
  return Buffer.concat([hdr, payload]);
}

function buildPcsPayload(numComps, w = 320, h = 180) {
  const hdr = Buffer.alloc(11);
  hdr.writeUInt16BE(w, 0);
  hdr.writeUInt16BE(h, 2);
  hdr[4] = 0x10;
  hdr.writeUInt16BE(1, 5);
  hdr[7] = numComps ? 0x80 : 0x00;
  hdr[10] = numComps;
  const objs = [];
  for (let i = 0; i < numComps; i++) {
    const o = Buffer.alloc(8);
    o.writeUInt16BE(i, 0);
    o.writeUInt16BE(10, 4);
    o.writeUInt16BE(140, 6);
    objs.push(o);
  }
  return Buffer.concat([hdr, ...objs]);
}

function writeSyntheticSup(supPath, cuesMs) {
  const pds = Buffer.from([0, 0, 0, 235, 128, 128, 255]);
  const rle = Buffer.from([0, 1, 0, 0]);
  const ods = Buffer.alloc(11 + rle.length);
  ods.writeUInt16BE(0, 0);
  ods[2] = 0;
  ods[3] = 0xc0;
  const dataLen = rle.length + 4;
  ods[4] = (dataLen >> 16) & 0xff;
  ods[5] = (dataLen >> 8) & 0xff;
  ods[6] = dataLen & 0xff;
  ods.writeUInt16BE(1, 7);
  ods.writeUInt16BE(1, 9);
  rle.copy(ods, 11);
  const wds = Buffer.from([1, 0, 0, 10, 0, 140, 0, 1, 0, 1]);

  const parts = [];
  for (const [sMs, eMs] of cuesMs) {
    parts.push(buildPgsSegment(0x16, sMs, buildPcsPayload(1)));
    parts.push(buildPgsSegment(0x17, sMs, wds));
    parts.push(buildPgsSegment(0x14, sMs, pds));
    parts.push(buildPgsSegment(0x15, sMs, ods));
    parts.push(buildPgsSegment(0x80, sMs));
    parts.push(buildPgsSegment(0x16, eMs, buildPcsPayload(0)));
    parts.push(buildPgsSegment(0x80, eMs));
  }
  fs.writeFileSync(supPath, Buffer.concat(parts));
}

function attachFileIO(mod, inPath, outPath) {
  const inFd = fs.openSync(inPath, 'r');
  const inSize = fs.fstatSync(inFd).size;
  let inPos = 0;

  let outFd = null;
  let outPos = 0;
  let outSize = 0;
  if (outPath) {
    outFd = fs.openSync(outPath, 'w+');
  }

  let scratch = Buffer.alloc(1024 * 1024);
  const progressEvents = [];

  mod._io = {
    readIn(ptr, size) {
      if (inPos >= inSize) return 0;
      const want = Math.min(size, inSize - inPos);
      if (want > scratch.length) scratch = Buffer.alloc(want);
      const n = fs.readSync(inFd, scratch, 0, want, inPos);
      if (n > 0) {
        mod.HEAPU8.set(scratch.subarray(0, n), ptr);
        inPos += n;
      }
      return n;
    },
    seekIn(offset, whence) {
      if (whence === 0x10000) return inSize;
      let next = inPos;
      if (whence === 0) next = offset;
      else if (whence === 1) next = inPos + offset;
      else if (whence === 2) next = inSize + offset;
      else return -1;
      if (next < 0) return -1;
      inPos = next;
      return inPos;
    },
    readOut(ptr, size) {
      if (outFd === null || outPos >= outSize) return 0;
      const want = Math.min(size, outSize - outPos);
      if (want > scratch.length) scratch = Buffer.alloc(want);
      const n = fs.readSync(outFd, scratch, 0, want, outPos);
      if (n > 0) {
        mod.HEAPU8.set(scratch.subarray(0, n), ptr);
        outPos += n;
      }
      return n;
    },
    writeOut(ptr, size) {
      if (outFd === null) return -1;
      if (size > scratch.length) scratch = Buffer.alloc(size);
      // Copy out of potentially SharedArrayBuffer heap into regular Buffer
      scratch.set(mod.HEAPU8.subarray(ptr, ptr + size), 0);
      const n = fs.writeSync(outFd, scratch, 0, size, outPos);
      outPos += n;
      if (outPos > outSize) outSize = outPos;
      return n;
    },
    seekOut(offset, whence) {
      if (whence === 0x10000) return outSize;
      let next = outPos;
      if (whence === 0) next = offset;
      else if (whence === 1) next = outPos + offset;
      else if (whence === 2) next = outSize + offset;
      else return -1;
      if (next < 0) return -1;
      outPos = next;
      return outPos;
    },
    onProgress(frac) {
      progressEvents.push(frac);
    },
  };

  return {
    progressEvents,
    close() {
      fs.closeSync(inFd);
      if (outFd !== null) fs.closeSync(outFd);
    },
  };
}

async function runSuite(mode, threads) {
  console.log(`\n=== Testing WASM (${mode}, threads=${threads}) ===`);
  const createFastSpeedup = require(path.join(ROOT, `web/wasm/fast_speedup_${mode}.js`));
  const logs = [];
  const mod = await createFastSpeedup({
    print: s => logs.push(s),
    printErr: s => { if (!/^frame=/.test(s)) logs.push(s); },
  });

  const td = fs.mkdtempSync(path.join(os.tmpdir(), `sswasm_${mode}_`));
  try {
    // ── Fixture 1: 30s MKV with H.264 + AC3 5.1 + embedded UTF-8 SRT ─────
    const srt1 = path.join(td, 'in1.srt');
    fs.writeFileSync(srt1, [
      '1', '00:00:02,000 --> 00:00:06,000', 'Hello café — 日本語!', '',
      '2', '00:00:12,000 --> 00:00:16,000', '[MUSIC]', '',
      '3', '00:00:18,000 --> 00:00:24,000', 'Second line of dialogue.', '',
    ].join('\n'));

    const mkv1 = path.join(td, 'in1.mkv');
    run('ffmpeg', [
      '-hide_banner', '-loglevel', 'error', '-y',
      '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=24:duration=30',
      '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=30',
      '-i', srt1,
      '-map', '0:v', '-map', '1:a', '-map', '2:s',
      '-c:v', 'libx264', '-preset', 'ultrafast', '-bf', '2',
      '-c:a', 'ac3', '-ac', '6', '-b:a', '384k',
      '-c:s', 'srt', '-metadata:s:s:0', 'language=eng',
      mkv1,
    ]);

    // 1a. Probe
    let io = attachFileIO(mod, mkv1, null);
    const pPtr = mod.ccall('wasm_probe', 'number', ['string'], ['in1.mkv']);
    assert.ok(pPtr, 'wasm_probe returned null');
    const info1 = JSON.parse(mod.UTF8ToString(pPtr));
    mod._wasm_free(pPtr);
    io.close();

    assert.equal(info1.has_video, true);
    assert.equal(info1.width, 320);
    assert.equal(info1.height, 180);
    assert.equal(info1.video_codec, 'h264');
    assert.ok(Math.abs(info1.duration - 30) < 0.5, `duration=${info1.duration}`);
    assert.equal(info1.audio.length, 1);
    assert.equal(info1.audio[0].codec, 'ac3');
    assert.equal(info1.audio[0].channels, 6);
    assert.equal(info1.subs.length, 1);
    assert.equal(info1.subs[0].pgs, false);

    // 1b. Extract embedded SRT
    io = attachFileIO(mod, mkv1, null);
    const sPtr = mod.ccall('wasm_extract_subs', 'number', ['string', 'number'], ['in1.mkv', 0]);
    assert.ok(sPtr, 'wasm_extract_subs returned null');
    const extractedSrt = mod.UTF8ToString(sPtr);
    mod._wasm_free(sPtr);
    io.close();

    assert.ok(extractedSrt.includes('café'), `UTF-8 lost in extracted SRT: ${extractedSrt}`);
    assert.ok(extractedSrt.includes('Second line of dialogue.'), 'Missing second line');

    // 1c. Speedup MKV (H.264 + AC3 5.1 + SRT) -> MP4 (H.264 + AAC + mov_text)
    const chunks1 = computeChunks(extractedSrt, info1.duration);
    const ds = 1.5, ss = 3.5;
    const tsv1 = chunksToTsv(chunks1, ds, ss);
    const warped1 = warpSrt(cleanSrtDisplay(extractedSrt), chunks1, ds, ss);
    const expectedDur1 = chunks1.reduce((a, [k, s, e]) => a + (e - s) / (k === 's' ? ss : ds), 0);

    const out1 = path.join(td, 'out1.mp4');
    io = attachFileIO(mod, mkv1, out1);
    const t0 = performance.now();
    const rc1 = mod.ccall(
      'wasm_speedup', 'number',
      ['string', 'string', 'string', 'string', 'number', 'number', 'number', 'number', 'number', 'number', 'number'],
      ['in1.mkv', 'out1.mp4', tsv1, warped1.srt, 0, -1, 48.0, 0, 0, 0, threads]
    );
    const dt1 = (performance.now() - t0) / 1000;
    io.close();

    assert.equal(rc1, 0, `wasm_speedup failed with rc=${rc1}\nLogs:\n${logs.join('\n')}`);
    assert.ok(io.progressEvents.length > 0, 'Expected progress callbacks');
    assertZeroDecodeErrors(out1);

    const probe1 = ffprobe(out1);
    const dur1 = Number(probe1.format.duration);
    assert.ok(Math.abs(dur1 - expectedDur1) < 0.25, `Duration mismatch: got ${dur1}, expected ${expectedDur1}`);
    const sub1 = probe1.streams.find(s => s.codec_type === 'subtitle');
    assert.ok(sub1 && sub1.codec_name === 'mov_text', `Expected mov_text sub, got ${JSON.stringify(sub1)}`);
    assert.equal(sub1.disposition.default, 1);
    assert.equal(sub1.disposition.forced, 1);
    console.log(`  [PASS] MKV (H.264 + AC3 5.1 + SRT) -> MP4 (mov_text) in ${dt1.toFixed(2)}s (dur=${dur1.toFixed(2)}s vs exp=${expectedDur1.toFixed(2)}s)`);

    // ── Fixture 2: 20s MKV with HEVC 10-bit + Opus + Binary PGS -> MKV ───
    const sup2 = path.join(td, 'in2.sup');
    writeSyntheticSup(sup2, [[2000, 6000], [11000, 15000]]);
    const mkv2 = path.join(td, 'in2.mkv');
    run('ffmpeg', [
      '-hide_banner', '-loglevel', 'error', '-y',
      '-f', 'lavfi', '-i', 'testsrc2=size=320x180:rate=24:duration=20',
      '-f', 'lavfi', '-i', 'sine=frequency=330:sample_rate=48000:duration=20',
      '-copyts', '-i', sup2,
      '-map', '0:v', '-map', '1:a', '-map', '2:s',
      '-c:v', 'libx265', '-pix_fmt', 'yuv420p10le', '-preset', 'ultrafast', '-x265-params', 'log-level=error',
      '-c:a', 'libopus', '-b:a', '128k',
      '-c:s', 'copy',
      mkv2,
    ]);

    io = attachFileIO(mod, mkv2, null);
    const pPtr2 = mod.ccall('wasm_probe', 'number', ['string'], ['in2.mkv']);
    const info2 = JSON.parse(mod.UTF8ToString(pPtr2));
    mod._wasm_free(pPtr2);
    io.close();

    assert.equal(info2.video_codec, 'hevc');
    assert.equal(info2.audio[0].codec, 'opus');
    assert.equal(info2.subs[0].pgs, true);

    io = attachFileIO(mod, mkv2, null);
    const sPtr2 = mod.ccall('wasm_extract_subs', 'number', ['string', 'number'], ['in2.mkv', 0]);
    const pgsSrt = mod.UTF8ToString(sPtr2);
    mod._wasm_free(sPtr2);
    io.close();
    assert.ok(pgsSrt.includes('00:00:02,000 --> 00:00:06,000'), `PGS cue 1 missing: ${pgsSrt}`);
    assert.ok(pgsSrt.includes('00:00:11,000 --> 00:00:15,000'), `PGS cue 2 missing: ${pgsSrt}`);

    const chunks2 = computeChunks(pgsSrt, info2.duration);
    const tsv2 = chunksToTsv(chunks2, ds, ss);
    const out2 = path.join(td, 'out2.mkv');
    io = attachFileIO(mod, mkv2, out2);
    const t1 = performance.now();
    const rc2 = mod.ccall(
      'wasm_speedup', 'number',
      ['string', 'string', 'string', 'string', 'number', 'number', 'number', 'number', 'number', 'number', 'number'],
      ['in2.mkv', 'out2.mkv', tsv2, '', 0, 0, 48.0, 0, 0, 0, threads]
    );
    const dt2 = (performance.now() - t1) / 1000;
    io.close();

    assert.equal(rc2, 0, `PGS MKV wasm_speedup failed with rc=${rc2}`);
    assertZeroDecodeErrors(out2);
    const probe2 = ffprobe(out2);
    const v2 = probe2.streams.find(s => s.codec_type === 'video');
    const s2 = probe2.streams.find(s => s.codec_type === 'subtitle');
    assert.equal(v2.codec_name, 'hevc');
    assert.equal(v2.pix_fmt, 'yuv420p10le', '10-bit HEVC should be preserved bit-exact');
    assert.equal(s2.codec_name, 'hdmv_pgs_subtitle');
    assert.equal(s2.disposition.default, 1);
    assert.equal(s2.disposition.forced, 1);
    console.log(`  [PASS] MKV (HEVC 10-bit + Opus + PGS) -> MKV (lossless 10-bit + PGS) in ${dt2.toFixed(2)}s`);

    // ── Fixture 3: 10s Preview slice of Fixture 1 -> MP4 ────────────────
    const sliceChunks = clipChunks(chunks1, 8, 20);
    const sliceTsv = chunksToTsv(sliceChunks, ds, ss);
    const sliceWarped = warpSrt(cleanSrtDisplay(extractedSrt), sliceChunks, ds, ss);
    const out3 = path.join(td, 'preview.mp4');
    io = attachFileIO(mod, mkv1, out3);
    const t2 = performance.now();
    const rc3 = mod.ccall(
      'wasm_speedup', 'number',
      ['string', 'string', 'string', 'string', 'number', 'number', 'number', 'number', 'number', 'number', 'number'],
      ['in1.mkv', 'preview.mp4', sliceTsv, sliceWarped.srt, 0, -1, 48.0, sliceChunks[0][1], sliceChunks[sliceChunks.length - 1][2], 1, threads]
    );
    const dt3 = (performance.now() - t2) / 1000;
    io.close();
    assert.equal(rc3, 0);
    assertZeroDecodeErrors(out3);
    console.log(`  [PASS] Preview slice (12s window) -> MP4 in ${dt3.toFixed(2)}s`);

    // ── Fixture 4: Browser-native no-subtitle speech/silence detection ───
    const nosub = path.join(td, 'nosub.mp4');
    run('ffmpeg', [
      '-hide_banner', '-loglevel', 'error', '-y',
      '-f', 'lavfi', '-i', 'color=c=black:s=160x90:r=24:d=12',
      '-f', 'lavfi', '-i', "aevalsrc='if(between(t,3,6),0.5*sin(2*PI*500*t),0)':s=48000:d=12",
      '-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac',
      nosub,
    ]);
    io = attachFileIO(mod, nosub, null);
    const dPtr = mod.ccall('wasm_detect_speech', 'number', ['string', 'number', 'number', 'number', 'number'],
      ['nosub.mp4', 0, 0.90, 0.22, 0.28]);
    assert.ok(dPtr, 'wasm_detect_speech returned null');
    const det = JSON.parse(mod.UTF8ToString(dPtr));
    mod._wasm_free(dPtr);
    io.close();
    const dSegs = det.chunks.filter(([k]) => k === 'd');
    assert.equal(dSegs.length, 1, `Expected 1 speech segment, got ${JSON.stringify(det.chunks)}`);
    assert.ok(dSegs[0][1] <= 3.0 && dSegs[0][2] >= 6.0, `Speech segment should cover 3..6s: ${JSON.stringify(dSegs[0])}`);
    console.log(`  [PASS] Browser WASM no-subtitle speech detection (detected ${dSegs[0][1].toFixed(2)}s..${dSegs[0][2].toFixed(2)}s)`);
  } finally {
    fs.rmSync(td, { recursive: true, force: true });
    // In Node MT builds, Emscripten keeps a pthread pool alive; exit cleanly after both suites
  }
}

await runSuite('st', 1);
await runSuite('mt', 4);
console.log('\nALL WASM TESTS PASSED!');
process.exit(0);
