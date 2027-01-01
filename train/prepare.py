"""Write the recipe and own.json for the six-language pack, and check that they fit the published checkpoint."""
import json, pathlib, sys

from safetensors import safe_open

hf = pathlib.Path(sys.argv[1])
pack = hf / "checkpoints/float32/gu-bn-pa-si-or-as"
cfg = json.loads((pack / "config.json").read_text())
size = len((pack / "tokenizer/tok_indic_e/tokenizer.vocab").read_text(encoding="utf-8").splitlines())
with safe_open(str(pack / "model.safetensors"), "pt") as f:
    keys = list(f.keys())
    vocab = f.get_slice("decoder.embedding.weight").get_shape()[0]
print("tokenizer pieces", size, "model vocabulary", vocab, "tensors", len(keys))
print("training heads present:", [k for k in keys if k.startswith("simple_")])
if 32 + size != vocab or vocab != cfg["runtime_config"]["shared"]:
    raise SystemExit("tokenizer and checkpoint do not match")
text = cfg["text_config"]
own = {text[f"lang.{i}"]: text[f"lang.{i}.own"] for i in range(6)}
(pack / "tokenizer/own.json").write_text(json.dumps(own, ensure_ascii=False), encoding="utf-8")
link = pack / "tokenizer/gu"
if not link.exists():
    link.symlink_to("tok_indic_e")
recipe = json.loads((hf / "train/recipes/zapformer_c6.json").read_text())
recipe["tokenizer_size"] = size
(hf / "train/recipes/zapformer_c6_indic.json").write_text(json.dumps(recipe, indent=2))
