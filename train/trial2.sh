#!/usr/bin/env bash
# Trial 2: read speech plus everyday speech. The blend is chosen on held-out dev clips, never on the test sets.
# Usage: trial2.sh data|train|score
set -euxo pipefail
cd "$(dirname "$0")/.."
. train/env.sh
STEPS=${STEPS:-10000}; COOL=${COOL:-4000}; QAT=${QAT:-1500}; LR=${LR:-0.06}; MAXDUR=${MAXDUR:-300}
X=$W/trial2; C=$X/cuts; O=$X/result; T=data/talk
B=target/release/sinhala-speech-bench; STOCK=models/gu-bn-pa-si-or-as.tzf; VAD=models/silero_vad.onnx
CPUS=${CPUS:-$(nproc)}
mkdir -p "$C" "$O"
case $1 in
data)
  python train/prepare.py "$HF"
  python scripts/make_split.py
  python train/data_slr52.py &
  [ -x $B ] || { scripts/get_tinyasr.sh; cargo build --release; }
  python train/data_talk.py cut
  wait %1
  rm -rf $T/shards $T/labels; mkdir -p $T/shards $T/labels
  split -n r/240 -d -a 3 $T/all.jsonl $T/shards/s
  ls $T/shards | xargs -P "$CPUS" -I{} $B run --manifest $T/shards/{} --model $STOCK --vad $VAD --beam 1 --threads 1 \
    --out $T/labels/{}.jsonl --speed $T/shards/{}.speed > /dev/null
  python train/data_talk.py pick ;;
train)
  rm -rf "$X/float" "$X/qat" "$C"/*
  cat data/slr52/dev.jsonl $T/dev.jsonl > "$C/dev-all.jsonl"
  for p in read:data/slr52/train.jsonl plain:$T/plain.jsonl english:$T/english.jsonl dev:$C/dev-all.jsonl; do
    python "$HF/train/prepare_cuts.py" --input "${p#*:}" --lang si --out-cuts "$C/${p%%:*}.jsonl.gz"
  done
  # weights count clips, and talk clips are longer: about 45% reading, 45% plain talk and 10% talk with English by time
  echo "{\"$C/read.jsonl.gz\": 0.63, \"$C/plain.jsonl.gz\": 0.31, \"$C/english.jsonl.gz\": 0.06}" > "$C/mix.json"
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
  python train/slim.py "$X/qat/checkpoint-$((E + QAT)).pt" "$O/qat.safetensors" ;;
score)
  for share in 0.4 0.55 0.75 1.0; do
    python train/blend.py "$O/qat.safetensors" "$PACK/model.safetensors" $share "$X/blend-$share.safetensors"
    python train/export.py "$HF" "$X/blend-$share.safetensors" $STOCK "$O/blend-$share.tzf"
  done
  cp $STOCK "$O/stock.tzf"
  python scripts/fetch_data.py --read 2000
  python - <<'E'
import json, pathlib, soundfile as sf
pathlib.Path("data/devwav").mkdir(exist_ok=True)
with open("data/devread.jsonl", "w") as f:
    for c in map(json.loads, open("data/slr52/dev.jsonl")):
        p = f"data/devwav/{c['id']}.wav"
        sf.write(p, *sf.read(c["audio"], dtype="int16"), subtype="PCM_16")
        f.write(json.dumps({**c, "audio": p}, ensure_ascii=False) + "\n")
E
  cp $T/dev.jsonl data/devtalk.jsonl
  one() { # set model beam
    local n=$1-$2-b$3
    $B run --manifest data/$1.jsonl --model "$O/$2.tzf" --vad $VAD --beam $3 --threads 1 --out "$O/$n.jsonl" --speed "$O/$n.speed" > /dev/null
    $B score --manifest data/$1.jsonl --answers "$O/$n.jsonl" --name "$2, beam $3" --set $1 --out "$O/$n.json"
  }
  for m in stock blend-0.4 blend-0.55 blend-0.75 blend-1.0; do for s in devread devtalk; do one $s $m 4 & done; done; wait
  best=$(python - "$O" <<'E'
import json, sys
w = lambda s, m: json.load(open(f"{sys.argv[1]}/{s}-{m}-b4.json"))["wer"]
sets = ("devread", "devtalk")
print(min(("blend-0.4", "blend-0.55", "blend-0.75", "blend-1.0"), key=lambda m: sum(w(s, m) / w(s, "stock") for s in sets)))
E
)
  echo "$best" > "$O/chosen.txt"
  for m in stock "$best"; do for s in read wild; do for b in 1 4; do one $s $m $b & done; done; done; wait
  $B table "$O"/*.json | tee "$O/table.md" ;;
esac
