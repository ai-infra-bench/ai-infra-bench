#!/usr/bin/env bash
set -euo pipefail
REPO="${REPO:-/workspace/llama.cpp}"
BUILD="${BUILD:-$REPO/build}"
OUT="/tmp/bench_public"
g++ -O2 -std=c++17 \
  -I"$REPO/ggml/include" \
  /bench/bench_public.cpp \
  -L"$BUILD/bin" -Wl,-rpath,"$BUILD/bin" \
  -lggml -lggml-base -lggml-cpu -lpthread -lm \
  -o "$OUT"
"$OUT"
