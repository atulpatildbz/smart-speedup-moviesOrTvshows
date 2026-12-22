/*
 * worker.js — Web Worker driving the Smart Speedup WebAssembly engine.
 *
 * - Automatically selects multi-threaded WASM (pthreads + SIMD) when Cross-Origin
 *   Isolated (SharedArrayBuffer available), falling back to single-threaded SIMD WASM.
 * - Streams input directly from browser File via FileReaderSync (O(1) RAM for 4GB+ MKVs).
 * - Streams output directly to OPFS FileSystemSyncAccessHandle (O(1) RAM on iOS Safari,
 *   Android Chrome, Desktop Chrome/Safari/Firefox), with chunked memory fallback if OPFS
 *   is unavailable (e.g. private browsing).
 */

/* eslint-disable no-restricted-globals */

// When Emscripten spawns pthread workers from this worker, they inherit this script URL
// with self.name === 'em-pthread'. Hand control directly to fast_speedup_mt.js.
if (self.name === 'em-pthread') {
  importScripts('./wasm/fast_speedup_mt.js');
} else {

let mod = null;
let isMT = false;
let numThreads = 1;
let ioScratch = new Uint8Array(1024 * 1024);

// Active input state
let inFile = null;
let inPos = 0;
const reader = new FileReaderSync();

// Active output state (OPFS or chunked fallback)
const PAGE_SIZE = 4 * 1024 * 1024;
let outMode = 'none'; // 'opfs' | 'mem'
let outPos = 0;
let outSize = 0;
let opfsRoot = null;
let opfsHandle = null;
let opfsSync = null;
let opfsCurrentName = null;
let memPages = null;

let activePhase = '';
let jobStartTime = 0;

function postLog(line) {
  if (!line) return;
  self.postMessage({ type: 'log', line });
}

function makeIO() {
  return {
    readIn(ptr, size) {
      if (!inFile || inPos >= inFile.size) return 0;
      const end = Math.min(inPos + size, inFile.size);
      const ab = reader.readAsArrayBuffer(inFile.slice(inPos, end));
      const u8 = new Uint8Array(ab);
      mod.HEAPU8.set(u8, ptr);
      inPos += u8.byteLength;
      return u8.byteLength;
    },
    seekIn(offset, whence) {
      if (!inFile) return -1;
      if (whence === 0x10000) return inFile.size;
      let next = inPos;
      if (whence === 0) next = offset;
      else if (whence === 1) next = inPos + offset;
      else if (whence === 2) next = inFile.size + offset;
      else return -1;
      if (next < 0) return -1;
      inPos = next;
      return inPos;
    },
    readOut(ptr, size) {
      if (outPos >= outSize) return 0;
      const want = Math.min(size, outSize - outPos);
      if (outMode === 'opfs') {
        if (want > ioScratch.length) ioScratch = new Uint8Array(want);
        const n = opfsSync.read(ioScratch.subarray(0, want), { at: outPos });
        if (n > 0) {
          mod.HEAPU8.set(ioScratch.subarray(0, n), ptr);
          outPos += n;
        }
        return n;
      }
      if (outMode === 'mem') {
        let done = 0;
        while (done < want) {
          const pIdx = Math.floor(outPos / PAGE_SIZE);
          const pOff = outPos % PAGE_SIZE;
          const chunk = Math.min(want - done, PAGE_SIZE - pOff);
          const page = memPages.get(pIdx);
          if (page) {
            mod.HEAPU8.set(page.subarray(pOff, pOff + chunk), ptr + done);
          } else {
            mod.HEAPU8.fill(0, ptr + done, ptr + done + chunk);
          }
          outPos += chunk;
          done += chunk;
        }
        return done;
      }
      return 0;
    },
    writeOut(ptr, size) {
      if (size <= 0) return 0;
      if (outMode === 'opfs') {
        if (size > ioScratch.length) ioScratch = new Uint8Array(size);
        // Copy out of potentially SharedArrayBuffer WASM heap into regular Uint8Array
        ioScratch.set(mod.HEAPU8.subarray(ptr, ptr + size));
        const n = opfsSync.write(ioScratch.subarray(0, size), { at: outPos });
        outPos += n;
        if (outPos > outSize) outSize = outPos;
        return n;
      }
      if (outMode === 'mem') {
        let done = 0;
        while (done < size) {
          const pIdx = Math.floor(outPos / PAGE_SIZE);
          const pOff = outPos % PAGE_SIZE;
          const chunk = Math.min(size - done, PAGE_SIZE - pOff);
          let page = memPages.get(pIdx);
          if (!page) {
            page = new Uint8Array(PAGE_SIZE);
            memPages.set(pIdx, page);
          }
          page.set(mod.HEAPU8.subarray(ptr + done, ptr + done + chunk), pOff);
          outPos += chunk;
          done += chunk;
        }
        if (outPos > outSize) outSize = outPos;
        return size;
      }
      return -1;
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
    onProgress(frac, vKept, progS, totalS) {
      const elapsed = (performance.now() - jobStartTime) / 1000;
      self.postMessage({
        type: 'progress',
        phase: activePhase,
        progress: Math.max(0, Math.min(1, frac)),
        vKept,
        progS,
        totalS,
        elapsed,
      });
    },
  };
}

async function initEngine() {
  if (mod) return;
  const canMT = !!(
    self.crossOriginIsolated &&
    typeof SharedArrayBuffer !== 'undefined' &&
    typeof Worker !== 'undefined'
  );
  let scriptUrl = canMT ? './wasm/fast_speedup_mt.js' : './wasm/fast_speedup_st.js';

  const loadScript = url => {
    self.createFastSpeedup = undefined;
    importScripts(url);
    return self.createFastSpeedup;
  };

  let factory = null;
  try {
    factory = loadScript(scriptUrl);
    isMT = canMT;
  } catch (e) {
    if (canMT) {
      factory = loadScript('./wasm/fast_speedup_st.js');
      isMT = false;
    } else {
      throw e;
    }
  }

  const hc = (self.navigator && self.navigator.hardwareConcurrency) || 4;
  // Cap pool at 6-8 so mobile browsers stay well within memory limits
  numThreads = isMT ? Math.min(Math.max(hc, 2), 6) : 1;

  const wasmDir = new URL('./wasm/', self.location.href).href;
  mod = await factory({
    locateFile: path => wasmDir + path,
    print: txt => postLog(txt),
    printErr: txt => {
      if (!txt) return;
      // Ignore noisy carriage-return frame progress duplicates in log
      if (/^frame=\s*\d+/.test(txt)) return;
      postLog(txt);
    },
  });
  mod._io = makeIO();

  let hasOpfs = false;
  try {
    if (self.navigator && self.navigator.storage && self.navigator.storage.getDirectory) {
      opfsRoot = await self.navigator.storage.getDirectory();
      // Quick probe that createSyncAccessHandle exists
      const testH = await opfsRoot.getFileHandle('.ss_probe', { create: true });
      if (typeof testH.createSyncAccessHandle === 'function') {
        const s = await testH.createSyncAccessHandle();
        s.close();
        hasOpfs = true;
      }
      await opfsRoot.removeEntry('.ss_probe').catch(() => {});
    }
  } catch (_) {
    opfsRoot = null;
    hasOpfs = false;
  }

  self.postMessage({
    type: 'ready',
    mt: isMT,
    threads: numThreads,
    opfs: hasOpfs,
  });
}

async function openOutput(filename, kind) {
  outPos = 0;
  outSize = 0;
  const tag = kind === 'preview' ? 'ss_preview' : 'ss_output';
  const ext = filename.toLowerCase().endsWith('.mkv') ? '.mkv' : '.mp4';
  const opfsName = `${tag}_${Date.now()}${ext}`;

  if (opfsRoot) {
    try {
      // Remove older temp files of the same kind so storage stays clean
      if (opfsRoot.entries) {
        for await (const [name] of opfsRoot.entries()) {
          if (name.startsWith(tag + '_')) {
            await opfsRoot.removeEntry(name).catch(() => {});
          }
        }
      }
      opfsHandle = await opfsRoot.getFileHandle(opfsName, { create: true });
      opfsSync = await opfsHandle.createSyncAccessHandle();
      opfsSync.truncate(0);
      opfsCurrentName = opfsName;
      outMode = 'opfs';
      return;
    } catch (_) {
      opfsHandle = null;
      opfsSync = null;
    }
  }

  // Fallback: chunked in-memory pages
  memPages = new Map();
  outMode = 'mem';
}

async function finalizeOutput(downloadName, mime) {
  if (outMode === 'opfs') {
    opfsSync.truncate(outSize);
    opfsSync.flush();
    opfsSync.close();
    opfsSync = null;
    const diskFile = await opfsHandle.getFile();
    // Wrap as a File with the desired download name without copying bytes into RAM
    const namedFile = new File([diskFile], downloadName, { type: mime });
    outMode = 'none';
    return namedFile;
  }

  if (outMode === 'mem') {
    const parts = [];
    const numPages = Math.ceil(outSize / PAGE_SIZE);
    for (let i = 0; i < numPages; i++) {
      const len = i === numPages - 1 ? (outSize - i * PAGE_SIZE) : PAGE_SIZE;
      const page = memPages.get(i) || new Uint8Array(len);
      parts.push(len === page.length ? page : page.subarray(0, len));
    }
    memPages = null;
    outMode = 'none';
    return new File(parts, downloadName, { type: mime });
  }
  return null;
}

async function abortOutput() {
  if (opfsSync) {
    try { opfsSync.close(); } catch (_) {}
    opfsSync = null;
  }
  if (opfsRoot && opfsCurrentName) {
    await opfsRoot.removeEntry(opfsCurrentName).catch(() => {});
    opfsCurrentName = null;
  }
  opfsHandle = null;
  memPages = null;
  outMode = 'none';
}

function describeTrack(t, isAudio) {
  const lang = t.lang && t.lang !== 'und' ? t.lang.toUpperCase() : 'Unknown';
  const bits = [lang, t.codec || '?'];
  if (isAudio && t.channels) {
    const chMap = { 1: 'mono', 2: 'stereo', 6: '5.1', 8: '7.1' };
    bits.push(chMap[t.channels] || `${t.channels}ch`);
  }
  if (t.title) bits.push(t.title);
  if (t.forced) bits.push('forced');
  if (t.default) bits.push('default');
  return bits.join(' · ');
}

function pickDefault(list, ok = () => true) {
  let idx = list.findIndex(x => x.default && ok(x));
  if (idx >= 0) return idx;
  idx = list.findIndex(ok);
  return idx;
}

self.onmessage = async e => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      await initEngine();
      return;
    }

    await initEngine();

    if (msg.type === 'probe') {
      inFile = msg.file;
      inPos = 0;
      activePhase = 'probe';
      const ptr = mod.ccall('wasm_probe', 'number', ['string'], [inFile.name || 'input.mkv']);
      if (!ptr) {
        throw new Error(`Could not read ${inFile.name}. Is it a valid video file?`);
      }
      const jsonStr = mod.UTF8ToString(ptr);
      mod._wasm_free(ptr);
      const info = JSON.parse(jsonStr);
      if (!info.has_video || !info.audio.length) {
        throw new Error(`${inFile.name} has no ${!info.has_video ? 'video' : 'audio'} track.`);
      }

      const audioDefault = Math.max(pickDefault(info.audio), 0);
      const subsDefault = pickDefault(info.subs, s => !s.forced);
      const defIsPgs = subsDefault >= 0 && info.subs[subsDefault].pgs;

      self.postMessage({
        type: 'probed',
        id: msg.id,
        info: {
          name: inFile.name,
          fileSize: inFile.size,
          duration: info.duration,
          fps: info.fps,
          width: info.width,
          height: info.height,
          size: `${info.width}x${info.height}`,
          videoCodec: info.video_codec,
          audio: info.audio.map(a => ({ ...a, label: describeTrack(a, true) })),
          subs: info.subs.map(s => ({ ...s, label: describeTrack(s, false) })),
          audioDefault,
          subsDefault,
          defIsPgs,
        },
      });
      return;
    }

    if (msg.type === 'extract_subs') {
      inFile = msg.file;
      inPos = 0;
      activePhase = 'extract';
      jobStartTime = performance.now();
      const ptr = mod.ccall('wasm_extract_subs', 'number', ['string', 'number'], [
        inFile.name || 'input.mkv',
        msg.subTrack,
      ]);
      if (!ptr) {
        throw new Error("Couldn't read that subtitle track.");
      }
      const srt = mod.UTF8ToString(ptr);
      mod._wasm_free(ptr);
      self.postMessage({
        type: 'subs_extracted',
        id: msg.id,
        srt,
      });
      return;
    }

    if (msg.type === 'detect_speech') {
      inFile = msg.file;
      inPos = 0;
      activePhase = 'extract';
      jobStartTime = performance.now();
      const ptr = mod.ccall(
        'wasm_detect_speech',
        'number',
        ['string', 'number', 'number', 'number', 'number'],
        [
          inFile.name || 'input.mkv',
          msg.audioTrack || 0,
          msg.minSilence ?? 0.90,
          msg.padStart ?? 0.22,
          msg.padEnd ?? 0.28,
        ]
      );
      if (!ptr) {
        throw new Error("Couldn't analyze audio for speech/silence detection.");
      }
      const jsonStr = mod.UTF8ToString(ptr);
      mod._wasm_free(ptr);
      const parsed = JSON.parse(jsonStr);
      self.postMessage({
        type: 'speech_detected',
        id: msg.id,
        chunks: parsed.chunks,
      });
      return;
    }

    if (msg.type === 'speedup') {
      inFile = msg.file;
      inPos = 0;
      activePhase = msg.preview ? 'preview' : 'speedup';
      jobStartTime = performance.now();

      const outName = msg.outputName;
      const isMkv = outName.toLowerCase().endsWith('.mkv');
      const mime = isMkv ? 'video/x-matroska' : 'video/mp4';

      await openOutput(outName, msg.preview ? 'preview' : 'full');

      const rc = mod.ccall(
        'wasm_speedup',
        'number',
        [
          'string', 'string', 'string', 'string',
          'number', 'number', 'number',
          'number', 'number', 'number', 'number',
        ],
        [
          inFile.name || 'input.mkv',
          outName,
          msg.chunksTsv,
          msg.subSrt || '',
          msg.audioTrack,
          msg.subCopyTrack,
          msg.dropNonrefFps,
          msg.sliceStart || 0,
          msg.sliceEnd || 0,
          msg.hasSlice ? 1 : 0,
          numThreads,
        ]
      );

      if (rc !== 0) {
        await abortOutput();
        throw new Error(`Speedup engine failed (exit code ${rc}). Check the log for details.`);
      }

      const outFile = await finalizeOutput(outName, mime);
      const elapsed = (performance.now() - jobStartTime) / 1000;

      self.postMessage({
        type: 'done',
        id: msg.id,
        preview: !!msg.preview,
        file: outFile,
        outputName: outName,
        isMkv,
        elapsed,
        usedOpfs: opfsRoot !== null,
      });
      return;
    }
  } catch (err) {
    await abortOutput();
    self.postMessage({
      type: 'error',
      id: msg.id,
      message: err && err.message ? err.message : String(err),
    });
  }
};

} // end if (self.name !== 'em-pthread')
