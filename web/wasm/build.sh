#!/bin/sh
# Rebuild the browser search core from the C++ source.
# Requires zig (any recent release) on PATH; override with ZIG=/path/to/zig.
set -e
cd "$(dirname "$0")"
ZIG="${ZIG:-zig}"
"$ZIG" c++ -target wasm32-freestanding -O3 -fno-exceptions -fno-rtti \
  -nostdlib -Wl,--no-entry solver.cpp -o solver.wasm
sha256sum solver.wasm
