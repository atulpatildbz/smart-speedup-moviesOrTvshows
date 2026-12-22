#!/usr/bin/env bash
# Reproducible build script for Smart Speedup WebAssembly binaries:
#   - web/wasm/fast_speedup_mt.js + .wasm (multi-threaded pthreads + WASM SIMD)
#   - web/wasm/fast_speedup_st.js + .wasm (single-threaded + WASM SIMD fallback)
#
# Uses Emscripten (emcc) and minimal FFmpeg 7.1.1 (audio/subtitle/demux/mux/atempo only,
# zero video codecs since video is stream-copied untouched).

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FFMPEG_VER="7.1.1"
CACHE_DIR="${FFMPEG_WASM_CACHE:-$HOME/.cache/ffmpeg-build}"
SRC="$CACHE_DIR/ffmpeg-$FFMPEG_VER"
OUT_DIR="$ROOT/web/wasm"

# Activate emsdk if emcc is not already in PATH
if ! command -v emcc >/dev/null 2>&1; then
  if [ -f "$HOME/.cache/emsdk/emsdk_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/.cache/emsdk/emsdk_env.sh" >/dev/null 2>&1
  else
    echo "Error: emcc not found. Install Emscripten (emsdk) first." >&2
    exit 1
  fi
fi

mkdir -p "$CACHE_DIR" "$OUT_DIR"

if [ ! -d "$SRC" ]; then
  echo "Downloading FFmpeg $FFMPEG_VER..."
  curl -fsSL "https://ffmpeg.org/releases/ffmpeg-$FFMPEG_VER.tar.xz" -o "$CACHE_DIR/ffmpeg-$FFMPEG_VER.tar.xz"
  tar -xf "$CACHE_DIR/ffmpeg-$FFMPEG_VER.tar.xz" -C "$CACHE_DIR"
fi

NCPU="$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"

COMMON_FFMPEG_ARGS=(
  --target-os=none
  --arch=generic
  --enable-cross-compile
  --cc=emcc
  --cxx=em++
  --ar=emar
  --ranlib=emranlib
  --nm=emnm
  --disable-asm
  --disable-stripping
  --disable-programs
  --disable-doc
  --disable-debug
  --disable-avdevice
  --disable-swscale
  --disable-postproc
  --disable-network
  --disable-everything
  --enable-zlib
  --enable-demuxer=matroska,mov,avi,mpegts,flv,ogg,srt,ass,webvtt,sup
  --enable-muxer=mp4,matroska,srt,webvtt
  --enable-parser=h264,hevc,av1,vp9,vp8,mpeg4video,aac,ac3,dca,flac,mpegaudio,opus,vorbis,mlp
  --enable-decoder=aac,aac_latm,ac3,eac3,dca,opus,vorbis,flac,mp3,mp2,mp1,truehd,mlp,alac,wmav2,pcm_s16le,pcm_s16be,pcm_s24le,pcm_s24be,pcm_s32le,pcm_s32be,pcm_f32le,pcm_f32be,pcm_u8,pcm_s8,pcm_bluray,pcm_dvd,subrip,srt,ass,ssa,movtext,webvtt,text
  --enable-encoder=aac,movtext,subrip,srt,webvtt
  --enable-filter=abuffer,abuffersink,atempo,aformat,aresample
  --enable-protocol=file
  --enable-bsf=aac_adtstoasc,h264_mp4toannexb,hevc_mp4toannexb,extract_extradata,null
)

build_ffmpeg() {
  local mode="$1"
  local bdir="$CACHE_DIR/build-v2-$mode"
  local prefix="$CACHE_DIR/prefix-v2-$mode"

  if [ -f "$prefix/lib/libavformat.a" ] && [ "${REBUILD_FFMPEG:-0}" != "1" ]; then
    echo "Using cached FFmpeg ($mode) at $prefix"
    return
  fi

  echo "=== Building minimal FFmpeg $FFMPEG_VER ($mode) ==="
  rm -rf "$bdir" "$prefix"
  mkdir -p "$bdir" "$prefix"
  pushd "$bdir" >/dev/null

  local flags="-O3 -msimd128 -sUSE_ZLIB=1"
  local th_args=(--disable-pthreads --disable-w32threads --disable-os2threads)
  if [ "$mode" = "mt" ]; then
    flags="-O3 -msimd128 -pthread -sUSE_ZLIB=1"
    th_args=(--enable-pthreads)
  fi

  "$SRC/configure" \
    --prefix="$prefix" \
    "${COMMON_FFMPEG_ARGS[@]}" \
    "${th_args[@]}" \
    --extra-cflags="$flags" \
    --extra-ldflags="$flags" >/dev/null

  make -j"$NCPU" install >/dev/null
  popd >/dev/null
  echo "=== Built FFmpeg ($mode) ==="
}

build_wasm() {
  local mode="$1"
  local prefix="$CACHE_DIR/prefix-v2-$mode"
  local out_js="$OUT_DIR/fast_speedup_${mode}.js"

  echo "=== Linking fast_speedup_${mode}.wasm ==="

  local extra_flags=()
  if [ "$mode" = "mt" ]; then
    extra_flags=(
      -pthread
      -sPTHREAD_POOL_SIZE=8
      -sINITIAL_MEMORY=134217728
      -sMAXIMUM_MEMORY=1073741824
      -sALLOW_MEMORY_GROWTH=1
    )
  else
    extra_flags=(
      -DFAST_SPEEDUP_NO_PTHREADS
      -sINITIAL_MEMORY=67108864
      -sMAXIMUM_MEMORY=1073741824
      -sALLOW_MEMORY_GROWTH=1
    )
  fi

  emcc -O3 -msimd128 \
    -DFAST_SPEEDUP_LIBRARY \
    -DFAST_SPEEDUP_CUSTOM_IO \
    "${extra_flags[@]}" \
    -I"$prefix/include" \
    "$ROOT/fast_speedup.c" \
    "$ROOT/wasm_bridge.c" \
    "$prefix/lib/libavformat.a" \
    "$prefix/lib/libavfilter.a" \
    "$prefix/lib/libavcodec.a" \
    "$prefix/lib/libswresample.a" \
    "$prefix/lib/libavutil.a" \
    -sUSE_ZLIB=1 \
    -sWASM_BIGINT=1 \
    -sMODULARIZE=1 \
    -sEXPORT_NAME="createFastSpeedup" \
    -sENVIRONMENT="worker,node" \
    -sEXPORTED_FUNCTIONS='["_wasm_probe","_wasm_extract_subs","_wasm_detect_speech","_wasm_speedup","_wasm_free","_malloc","_free"]' \
    -sEXPORTED_RUNTIME_METHODS='["ccall","cwrap","UTF8ToString","stringToUTF8","lengthBytesUTF8","HEAPU8"]' \
    -sSTACK_SIZE=2097152 \
    -sDEFAULT_PTHREAD_STACK_SIZE=2097152 \
    -lm \
    -o "$out_js"
}

build_ffmpeg st
build_ffmpeg mt
build_wasm st
build_wasm mt

echo ""
echo "=== Output sizes ==="
ls -lh "$OUT_DIR"/fast_speedup_*
echo "Gzipped WASM sizes:"
for f in "$OUT_DIR"/*.wasm; do
  printf "  %s: %s\n" "$(basename "$f")" "$(gzip -c "$f" | wc -c | awk '{printf "%.2f MB", $1/1048576}')"
done
