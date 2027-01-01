#!/usr/bin/env bash
# Fetch the speech engine and the starting model at a fixed commit, and unpack our model.
set -euo pipefail
REV=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
cd "$(dirname "$0")/.."
if [ ! -d vendor/tinyasr ]; then
  mkdir -p vendor
  git init -q vendor/tinyasr
  git -C vendor/tinyasr remote add origin https://github.com/dkaraush/tinyasr
  git -C vendor/tinyasr sparse-checkout init --cone # separate step: older git has no set --cone
  git -C vendor/tinyasr sparse-checkout set src include
  git -C vendor/tinyasr fetch -q --depth 1 --filter=blob:none origin "$REV"
  git -C vendor/tinyasr checkout -q FETCH_HEAD
fi
mkdir -p models
for f in gu-bn-pa-si-or-as.tzf silero_vad.onnx; do
  [ -f "models/$f" ] || curl -fsSL --retry 3 "https://github.com/dkaraush/tinyasr/raw/$REV/models/$f.gz" | gunzip > "models/$f"
done
[ -f models/sinhala-tiny.tzf ] || gunzip -c model/sinhala-tiny.tzf.gz > models/sinhala-tiny.tzf
ls -l models
