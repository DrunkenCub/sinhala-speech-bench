#!/usr/bin/env bash
# Train on all allowed OpenSLR 52 clips, shrink to INT4, blend with the stock model and score.
# The 0.55 blend is the main result, chosen before scoring. The others are only for information.
set -euxo pipefail
cd "$(dirname "$0")/.."
. train/env.sh
STEPS=${STEPS:-5000}; COOL=${COOL:-2000}; QAT=${QAT:-1000}; LR=${LR:-0.06}; MAXDUR=${MAXDUR:-300}
X=$W/trial; C=$X/cuts; O=$X/result
rm -rf "$X"; mkdir -p "$C" "$O"
python train/prepare.py "$HF"
python train/data_slr52.py
for s in train dev; do
  python "$HF/train/prepare_cuts.py" --input data/slr52/$s.jsonl --lang si --out-cuts "$C/$s.jsonl.gz"
done
zcat "$C/train.jsonl.gz" | awk -v w="$C" '{ print > (w "/train-" NR % 2 ".jsonl") }'
gzip "$C"/train-[01].jsonl
echo "{\"$C/train-0.jsonl.gz\": 0.5, \"$C/train-1.jsonl.gz\": 0.5}" > "$C/mix.json"
export MIX_JSON=$C/mix.json DEV_CUTS=$C/dev.jsonl.gz GPUS=0
E=$((1000 + STEPS))
EXP_DIR=$X/float INIT_CKPT=$PACK/model.safetensors START_STEP=1000 END_STEP=$E COOLDOWN_STEPS=$COOL \
  bash "$HF/train/finetune.sh" --lr-scale "$LR" --max-duration "$MAXDUR" --save-every 500
soup=()
for s in $((E - 1000)) $((E - 500)) $E; do
  python train/slim.py "$X/float/checkpoint-$s.pt" "$X/float-$s.safetensors"; soup+=("$X/float-$s.safetensors")
done
python "$HF/train/checkpoint.py" "${soup[@]}" --output "$X/soup.pt" --step $E
EXP_DIR=$X/qat INIT_CKPT=$X/soup.pt START_STEP=$E END_STEP=$((E + QAT)) COOLDOWN_STEPS=$QAT \
  bash "$HF/train/finetune.sh" --qat --lr-scale 0.04 --max-duration "$MAXDUR" --save-every 500
python train/slim.py "$X/qat/checkpoint-$((E + QAT)).pt" "$X/qat.safetensors"
for share in 0.55 0.75 1.0; do
  python train/blend.py "$X/qat.safetensors" "$PACK/model.safetensors" $share "$X/blend-$share.safetensors"
  python train/export.py "$HF" "$X/blend-$share.safetensors" models/gu-bn-pa-si-or-as.tzf "$O/blend-$share.tzf"
done
cp models/gu-bn-pa-si-or-as.tzf "$O/stock.tzf"
cp "$X/qat.safetensors" "$O/"
python scripts/fetch_data.py --read 2000
B=target/release/sinhala-speech-bench
# Accuracy only: the runs share the machine, so their speeds mean nothing and are not reported.
for m in stock blend-0.55 blend-0.75 blend-1.0; do for set in read wild; do for beam in 1 4; do
  n=$set-$m-b$beam
  ( $B run --manifest data/$set.jsonl --model "$O/$m.tzf" --vad models/silero_vad.onnx --beam $beam --threads 1 \
      --out "$O/$n.jsonl" --speed "$O/$n.speed" >/dev/null
    $B score --manifest data/$set.jsonl --answers "$O/$n.jsonl" --name "$m, beam $beam" --set $set --out "$O/$n.json" ) &
done; done; done
wait
$B table "$O"/*.json | tee "$O/table.md"
