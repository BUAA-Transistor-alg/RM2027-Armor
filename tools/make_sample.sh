#!/usr/bin/env bash
# Use the original 24 mm / ~2 m / high-angle / blue / 3 / 1.mp4 clip.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ! -f "$1" ]]; then
    echo 'Usage: bash tools/make_sample.sh ORIGINAL.mp4 [OUTPUT.mp4]' >&2
    exit 2
fi
output=${2:-samples/spin.mp4}
mkdir -p "$(dirname -- "$output")"
ffmpeg -nostdin -hide_banner -loglevel error -n -ss 8.45 -i "$1" \
    -map 0:v:0 -an -vf 'fps=30,scale=1280:720:flags=lanczos,format=yuv420p' \
    -frames:v 180 -colorspace bt709 -c:v libx264 -preset veryslow -crf 37 \
    -threads 4 -map_metadata -1 -movflags +faststart "$output"
ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,width,height,nb_frames,duration \
    -of default=noprint_wrappers=1 "$output"
