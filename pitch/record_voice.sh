#!/bin/bash
# Record the presenter's voice for rebuilding the pitch video; writes the wall-clock start next to the audio.
# usage: pitch/record_voice.sh [avfoundation audio index, default 1 = MacBook Pro Microphone]. Stop with Ctrl-C / SIGINT.
ROOT=$(cd "$(dirname "$0")/.." && pwd); REC=$ROOT/pitch/recordings; DEV=${1:-1}
DIR=$REC/$(date +%Y%m%d-%H%M%S); mkdir -p "$DIR"; echo "$DIR" > "$REC/latest.txt"
python3 -c "import time; print(round(time.time()*1000))" > "$DIR/audio_start_ms.txt"
exec ffmpeg -hide_banner -loglevel error -f avfoundation -i ":$DEV" -ac 1 -ar 48000 -c:a pcm_s16le "$DIR/voice.wav"
