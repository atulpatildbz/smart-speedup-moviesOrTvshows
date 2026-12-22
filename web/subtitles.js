/*
 * subtitles.js — Exact browser port of splitspeedconcatV2.py subtitle & speed-map logic.
 *
 * Keeps identical merging rules (<1 whole second gap -> merge into dialogue),
 * SDH [MUSIC] filtering, trailing 0.5s dialog tail, piecewise-linear time warping,
 * non-overlapping cue clamping for MP4 mov_text, and WebVTT generation for previews.
 */

export function cleanSrtDisplay(content) {
  let s = content.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  s = s.replace(/\d+\n[\d:,.\s\->]+\n\[[^\]]*\]\n(?:\n|$)/g, '');
  return s;
}

export function cleanSrtContent(content) {
  let s = content.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  s = s.replace(/\d+\n[\d:, ->]+\n\[[\D]*\]\n\n/g, '');
  s = s.replace(/[^A-Za-z\n\d: ->?]/g, '');
  return s;
}

export function fmtSrtMs(ms) {
  ms = Math.max(0, Math.round(ms));
  const h = Math.floor(ms / 3600000);
  const m = Math.floor((ms % 3600000) / 60000);
  const s = Math.floor((ms % 60000) / 1000);
  const f = ms % 1000;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')},${String(f).padStart(3, '0')}`;
}

export function fmtVttMs(ms) {
  return fmtSrtMs(ms).replace(',', '.');
}

export function endSubtitleBlock(duration) {
  const sStart = Math.max(0, duration - 0.5);
  return `\n\n${fmtSrtMs(sStart * 1000)} --> ${fmtSrtMs(duration * 1000)}\n.\n`;
}

const TS_RE = /(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)/;

export function parseSrtCues(rawText) {
  const raw = rawText.replace(/^\uFEFF/, '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const cues = [];
  for (const block of raw.split(/\n{2,}/)) {
    const lines = block.split('\n').filter(l => l.trim().length > 0);
    if (!lines.length) continue;
    let m = null;
    let tsIdx = -1;
    for (let i = 0; i < Math.min(2, lines.length); i++) {
      m = TS_RE.exec(lines[i]);
      if (m) {
        tsIdx = i;
        break;
      }
    }
    if (!m || tsIdx + 1 >= lines.length) continue;
    const [, h1, m1, s1, ms1, h2, m2, s2, ms2] = m;
    const sSec = Number(h1) * 3600 + Number(m1) * 60 + Number(s1) + Number(ms1.padEnd(3, '0').slice(0, 3)) / 1000;
    const eSec = Number(h2) * 3600 + Number(m2) * 60 + Number(s2) + Number(ms2.padEnd(3, '0').slice(0, 3)) / 1000;
    const text = lines.slice(tsIdx + 1).join('\n').trim();
    if (text && eSec > sSec) {
      cues.push([sSec, eSec, text]);
    }
  }
  return cues;
}

/**
 * Compute [['s'|'d', startSec, endSec], ...] covering [0, duration].
 * Mirrors splitspeedconcatV2.compute_chunks(): merges dialogue lines whose gap
 * is < 1 whole second (or overlapping).
 */
export function computeChunks(rawSrt, duration) {
  const cleaned = cleanSrtContent(rawSrt) + endSubtitleBlock(duration);
  const cues = parseSrtCues(cleaned);

  const merged = [];
  for (let i = 0; i < cues.length; i++) {
    const [s, e] = cues[i];
    if (i > 0) {
      const lastEnd = merged[merged.length - 1][1];
      const diff = s - lastEnd;
      // Match pysrt diff.seconds == 0 (i.e. < 1.0s) or negative overlap
      if (diff < 1.0) {
        merged[merged.length - 1][1] = Math.max(lastEnd, e);
        continue;
      }
    }
    merged.push([s, e]);
  }

  const chunks = [];
  for (let i = 0; i < merged.length; i++) {
    const [s, e] = merged[i];
    const prevEnd = i === 0 ? 0 : merged[i - 1][1];
    if (s > prevEnd) chunks.push(['s', prevEnd, s]);
    chunks.push(['d', s, e]);
  }
  if (chunks.length && chunks[chunks.length - 1][2] < duration) {
    chunks.push(['s', chunks[chunks.length - 1][2], duration]);
  }
  if (!chunks.length && duration > 0) {
    chunks.push(['s', 0, duration]);
  }
  return chunks;
}

export function clipChunks(chunks, start, end) {
  const out = [];
  for (const [k, s, e] of chunks) {
    const cs = Math.max(s, start);
    const ce = Math.min(e, end);
    if (ce > cs) out.push([k, cs, ce]);
  }
  return out;
}

export function chunksToTsv(chunks, dspeed, sspeed) {
  const lines = [];
  for (const [k, s, e] of chunks) {
    const sp = k === 's' ? sspeed : dspeed;
    lines.push(`${s.toFixed(6)}\t${e.toFixed(6)}\t${sp.toFixed(6)}`);
  }
  return lines.join('\n') + '\n';
}

export function warpSrt(displaySrt, chunks, dspeed, sspeed) {
  if (!chunks.length) return { srt: '', vtt: 'WEBVTT\n\n', count: 0 };

  const starts = [];
  const ends = [];
  const speeds = [];
  const outStarts = [];
  let cum = 0;
  for (const [k, s, e] of chunks) {
    const sp = k === 's' ? sspeed : dspeed;
    starts.push(s);
    ends.push(e);
    speeds.push(sp);
    outStarts.push(cum);
    cum += (e - s) / sp;
  }

  const winS = starts[0];
  const winE = ends[ends.length - 1];

  function warp(t) {
    if (t <= winS) return 0;
    if (t >= winE) return cum;
    // binary search for rightmost start <= t
    let lo = 0;
    let hi = starts.length - 1;
    let idx = 0;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (starts[mid] <= t) {
        idx = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    if (t >= ends[idx]) {
      return outStarts[idx] + (ends[idx] - starts[idx]) / speeds[idx];
    }
    return outStarts[idx] + (t - starts[idx]) / speeds[idx];
  }

  const rawCues = parseSrtCues(displaySrt);
  const warped = [];
  for (const [s, e, text] of rawCues) {
    if (e <= winS || s >= winE) continue;
    const wsMs = Math.round(warp(Math.max(s, winS)) * 1000);
    const weMs = Math.round(warp(Math.min(e, winE)) * 1000);
    if (weMs <= wsMs + 20) continue;
    warped.push([wsMs, weMs, text]);
  }

  warped.sort((a, b) => a[0] - b[0] || a[1] - b[1]);

  // Clamp overlaps for MP4 mov_text compatibility
  const merged = [];
  for (const [wsMs, weMs, text] of warped) {
    if (merged.length) {
      const prev = merged[merged.length - 1];
      if (wsMs === prev[0]) {
        prev[1] = Math.max(prev[1], weMs);
        if (!prev[2].includes(text)) prev[2] += '\n' + text;
        continue;
      }
      if (wsMs < prev[1]) {
        prev[1] = wsMs;
        if (prev[1] <= prev[0] + 10) merged.pop();
      }
    }
    merged.push([wsMs, weMs, text]);
  }

  const srtLines = [];
  const vttLines = ['WEBVTT\n'];
  for (let i = 0; i < merged.length; i++) {
    const [ws, we, text] = merged[i];
    srtLines.push(`${i + 1}\n${fmtSrtMs(ws)} --> ${fmtSrtMs(we)}\n${text}\n`);
    vttLines.push(`${fmtVttMs(ws)} --> ${fmtVttMs(we)}\n${text}\n`);
  }

  return {
    srt: srtLines.join('\n'),
    vtt: vttLines.join('\n'),
    count: merged.length,
  };
}
