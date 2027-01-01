#!/usr/bin/env bash
# Run every engine setting on both clip sets and print the table.
set -euo pipefail
cd "$(dirname "$0")/.."
B=target/release/sinhala-speech-bench
mkdir -p out
$B check --manifest data/read.jsonl
for set in read wild; do
  for beam in 1 4; do
    for m in "sinhala-tiny:Sinhala Tiny" "gu-bn-pa-si-or-as:Starting model"; do
      k="$set-${m%%:*}-b$beam"
      $B run --manifest "data/$set.jsonl" --model "models/${m%%:*}.tzf" --vad models/silero_vad.onnx \
        --beam "$beam" --threads 1 --out "out/$k.jsonl" --speed "out/$k.speed"
      $B score --manifest "data/$set.jsonl" --answers "out/$k.jsonl" --speed "out/$k.speed" \
        --name "${m#*:}, beam $beam" --set "$set" --out "out/$k.json"
    done
  done
done
$B score --manifest data/read.jsonl --answers data/whisper-small-sinhala.jsonl \
  --name "Whisper small, Sinhala fine-tune (published answers)" --set read --out out/read-whisper-small.json
$B table out/*.json | tee out/table.md
