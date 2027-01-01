"""Export a fine-tuned checkpoint of the six-language pack to an INT4 .tzf file.

Wraps the upstream exporter, which (at the version we use) imports a function that does not exist and assumes one
tokenizer block per language. The result is checked against the stock model's settings before it is accepted.
"""
import os, pathlib, struct, sys

hf, ckpt, stock, out = map(pathlib.Path, sys.argv[1:5])
sys.path[:0] = [str(hf / "train"), str(hf / "train/support")]
import checkpoint, model_io


def load_model_state(path):
    state = {}
    for k, v in checkpoint.load(path).items():
        k = k.removeprefix("module.")
        if k.endswith(".parametrizations.weight.original"):
            k = k.replace(".parametrizations.weight.original", ".weight")
        elif ".parametrizations." in k:
            continue
        state[k] = v
    return state


model_io.load_model_state = load_model_state
import export_tzf_zapformer as ex

langs = os.environ["MODEL_LANGS"].split(",")
size = len((pathlib.Path(os.environ["TOK_DIR"]) / "tok_indic_e/tokenizer.vocab").read_text(encoding="utf-8").splitlines())
ex.export_zap(str(ckpt), os.environ["TOK_DIR"], str(out), langs, size, os.environ["V5_OWN_PIECES"],
              os.environ["V5_TOK_ALIAS"], use_int8=False, use_int4=True)

want = {"shared": 32 + size, "lang_size": 0, "first_block_all": 1}
b = bytearray(out.read_bytes())
n, pos = struct.unpack_from("<I", b, 4)[0], 8
for _ in range(n):
    length = struct.unpack_from("<H", b, pos)[0]
    key = b[pos + 2 : pos + 2 + length].decode()
    pos += 2 + length
    if key in want:
        struct.pack_into("<i", b, pos, want.pop(key))
    pos += 4
assert not want, want
out.write_bytes(b)

(a, sa), (c, sc) = model_io.read_tzf(stock), model_io.read_tzf(out)
bad = [k for k in ("format", "runtime_config", "text_config", "tokens", "tensor_storage") if a[k] != c[k]]
for k in bad:
    if isinstance(a[k], dict):
        print("DIFF", k, [(x, str(a[k].get(x))[:80], str(c[k].get(x))[:80]) for x in {**a[k], **c[k]} if a[k].get(x) != c[k].get(x)][:12])
    else:
        print("DIFF", k, len(a[k]), len(c[k]), [(i, x, y) for i, (x, y) in enumerate(zip(a[k], c[k])) if x != y][:12])
print("tensor names equal:", sa.keys() == sc.keys(), "| settings that differ from stock:", bad)
