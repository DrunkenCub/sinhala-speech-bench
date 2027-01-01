# Settings of the six-language pack: all languages share one 3,584-piece tokenizer block.
W=${W:-/workspace}
HF=$W/tinyasr-hf
PACK=$HF/checkpoints/float32/gu-bn-pa-si-or-as
export MODEL_LANGS=gu,bn,pa,si,or,as
# The tokenizer code wants a shared block to be named after a language, so prepare.py links gu to tok_indic_e.
export V5_TOK_ALIAS=bn:gu,pa:gu,si:gu,or:gu,as:gu
export V5_OWN_PIECES=gu
export TOK_DIR=$PACK/tokenizer
export ICEFALL_ROOT=$W/icefall
export CONFIG=$HF/train/recipes/zapformer_c6_indic.json
export PATH="$HOME/.cargo/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
