#!/usr/bin/env bash
# Run from the repository root. Arguments are forwarded to the video demo.
set -euo pipefail
cd -- "$(dirname -- "$0")"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DARMOR_DEMO=ON
cmake --build build --target armor_demo --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
if [[ $# == 0 ]]; then
    set -- --output out/demo.mp4 --jsonl out/events.jsonl
    echo "Writing out/demo.mp4 and out/events.jsonl"
fi
exec ./build/armor_demo "$@"
