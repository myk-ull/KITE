#!/bin/bash
# Soundcheck the current take: audio length, loudness of the last 5 s, and slide changes on the audio timeline.
D=$(cat "$(dirname "$0")/recordings/latest.txt"); S=$(cat $D/audio_start_ms.txt)
DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 $D/voice.wav 2>/dev/null)
echo "take: $D"; echo "audio so far: ${DUR}s"
START=$(python3 -c "print(max(0, float('${DUR:-0}') - 5))")
ffmpeg -hide_banner -ss $START -i $D/voice.wav -af volumedetect -f null - 2>&1 | grep -E "mean_volume|max_volume" | sed 's/.*\] /  last 5 s /'
python3 - "$D" "$S" <<'PY'
import json, sys
d, s = sys.argv[1], int(sys.argv[2])
rows = [json.loads(l) for l in open(f"{d}/slides.jsonl")] if __import__('os').path.exists(f"{d}/slides.jsonl") else []
print("slide changes (audio time):")
for r in rows: print(f"  {(r['t'] - s) / 1000:7.2f}s  {r['index'] + 1:>2}  {r['id']}")
PY
