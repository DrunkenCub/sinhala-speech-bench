"""Mix a fine-tuned model with the stock one: blend.py tuned.safetensors stock.safetensors share out.safetensors

share is the weight of the tuned model. Mixing keeps more of what the stock model knew about everyday speech.
"""
import sys

from safetensors.torch import load_file, save_file

tuned, stock, share = load_file(sys.argv[1]), load_file(sys.argv[2]), float(sys.argv[3])
tuned = {k.replace(".parametrizations.weight.original", ".weight"): v for k, v in tuned.items()}
missing = stock.keys() - tuned.keys()
if missing:
    raise SystemExit(f"tuned model lacks {sorted(missing)[:5]}")
out = {}
for k, v in stock.items():
    out[k] = (share * tuned[k].float() + (1 - share) * v.float()).contiguous() if v.is_floating_point() else v
save_file(out, sys.argv[4])
