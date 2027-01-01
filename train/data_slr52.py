"""Download OpenSLR 52 parts and write train.jsonl and dev.jsonl from data/train_split.tsv.

Dev speakers are never trained on. The public test sets are not touched here: scripts/make_split.py removed them.
"""
import argparse, csv, json, pathlib, random, subprocess, zipfile
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

p = argparse.ArgumentParser()
p.add_argument("--parts", default="0123456789abcdef")
p.add_argument("--limit", type=int, default=0, help="most training clips to keep, 0 for all")
p.add_argument("--dev-speakers", type=int, default=10)
p.add_argument("--dev-clips", type=int, default=400)
p.add_argument("--max-seconds", type=float, default=12, help="one long clip pads its whole batch and fills the GPU")
p.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/slr52"))
a = p.parse_args()

a.out.mkdir(parents=True, exist_ok=True)
audio = {}


def fetch(part):
    z = a.out / f"asr_sinhala_{part}.zip"
    if not (a.out / f"{part}.done").exists():
        subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", "-sS", "-o", str(z),
                        f"https://openslr.elda.org/resources/52/asr_sinhala_{part}.zip"], check=True)
        with zipfile.ZipFile(z) as f:
            f.extractall(a.out)
        z.unlink()
        (a.out / f"{part}.done").touch()


def punctuate(text):
    """Most transcripts have no end mark, and training on them teaches the model to stop writing one.
    A final word ending in the question particle gets a question mark, anything else a full stop."""
    text = text.strip()
    if text[-1] in ".?!,:;\"'":
        return text
    return text + ("?" if text.endswith("\u0daf") else ".")


with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch, a.parts))
for f in a.out.rglob("*.flac"):
    audio[f.stem] = f.resolve()

rows = [r for r in csv.reader(open("data/train_split.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE) if r[0] in audio]
rng = random.Random(1)
speakers = sorted({r[1] for r in csv.reader(open("data/train_split.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)})
dev_speakers = set(rng.sample(speakers, a.dev_speakers))
rng.shuffle(rows)
dev = [r for r in rows if r[1] in dev_speakers][: a.dev_clips]
train = [r for r in rows if r[1] not in dev_speakers]
if a.limit:
    train = train[: a.limit]
for name, part in (("train", train), ("dev", dev)):
    hours = skipped = 0
    with open(a.out / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for clip, who, text in part:
            i = sf.info(audio[clip])
            if i.samplerate != 16000 or i.channels != 1 or not 1 <= i.duration <= a.max_seconds or not text.strip():
                skipped += 1
                continue
            hours += i.duration / 3600
            f.write(json.dumps({"id": clip, "audio": str(audio[clip]), "text": punctuate(text)}, ensure_ascii=False) + "\n")
    print(f"{name}: {len(part) - skipped} clips, {hours:.2f} hours, {skipped} skipped")
