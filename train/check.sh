#!/usr/bin/env bash
# Setup check: export the untouched model, train a few steps, shrink, export, and score all of them on a few clips.
# Usage: check.sh data|stock|train|score
set -euxo pipefail
cd "$(dirname "$0")/.."
. train/env.sh
STEPS=${STEPS:-200}; QAT=${QAT:-100}; X=$W/exp
case $1 in
data)
  python train/prepare.py "$HF"
  python scripts/make_split.py
  python train/data_slr52.py --parts 0 --limit 6000 --dev-speakers 40 --dev-clips 200
  for s in train dev; do
    rm -f "$W/cuts/$s.jsonl.gz"
    python "$HF/train/prepare_cuts.py" --input data/slr52/$s.jsonl --lang si --out-cuts "$W/cuts/$s.jsonl.gz"
  done
  [ -f target/release/sinhala-speech-bench ] && exit 0
  scripts/get_tinyasr.sh
  cargo build --release
  python scripts/fetch_data.py --read 300 ;;
stock)
  python train/prepare.py "$HF"
  mkdir -p "$W/exports"
  python train/export.py "$HF" "$PACK/model.safetensors" models/gu-bn-pa-si-or-as.tzf "$W/exports/stock-float.tzf" ;;
train)
  rm -rf "$X"; mkdir -p "$X"
  # the trainer needs at least two sources
  zcat "$W/cuts/train.jsonl.gz" | awk -v w="$W/cuts" '{ print > (w "/train-" NR % 2 ".jsonl") }'
  gzip -f "$W"/cuts/train-[01].jsonl
  echo "{\"$W/cuts/train-0.jsonl.gz\": 0.5, \"$W/cuts/train-1.jsonl.gz\": 0.5}" > "$W/cuts/mix.json"
  export MIX_JSON=$W/cuts/mix.json DEV_CUTS=$W/cuts/dev.jsonl.gz GPUS=0
  EXP_DIR=$X/float INIT_CKPT=$PACK/model.safetensors START_STEP=1000 END_STEP=$((1000 + STEPS)) COOLDOWN_STEPS=$((STEPS / 2)) \
    bash "$HF/train/finetune.sh" --lr-scale 0.10 --max-duration ${MAXDUR:-300} --save-every $((STEPS / 2))
  E=$((1000 + STEPS))
  python train/slim.py "$X/float/checkpoint-$E.pt" "$X/float.safetensors"
  python "$HF/train/checkpoint.py" "$X/float.safetensors" --output "$X/soup.pt" --step $E
  EXP_DIR=$X/qat INIT_CKPT=$X/soup.pt START_STEP=$E END_STEP=$((E + QAT)) COOLDOWN_STEPS=$QAT \
    bash "$HF/train/finetune.sh" --qat --lr-scale 0.08 --max-duration ${MAXDUR:-300} --save-every $QAT
  python train/slim.py "$X/qat/checkpoint-$((E + QAT)).pt" "$X/qat.safetensors"
  python train/export.py "$HF" "$X/qat.safetensors" models/gu-bn-pa-si-or-as.tzf "$W/exports/tuned.tzf" ;;
score)
  mkdir -p out; rm -f out/check-*
  for m in models/gu-bn-pa-si-or-as "$W/exports/stock-float" "$W/exports/tuned"; do
    [ -f "$m.tzf" ] || continue
    n=$(basename "$m")
    target/release/sinhala-speech-bench run --manifest data/read.jsonl --model "$m.tzf" --vad models/silero_vad.onnx \
      --beam 1 --threads 1 --out "out/check-$n.jsonl" --speed "out/check-$n.speed"
    target/release/sinhala-speech-bench score --manifest data/read.jsonl --answers "out/check-$n.jsonl" \
      --speed "out/check-$n.speed" --name "$n" --set read --out "out/check-$n.json"
    gzip -9 -c "$m.tzf" | wc -c
  done
  target/release/sinhala-speech-bench table out/check-*.json ;;
esac
