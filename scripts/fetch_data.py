"""Download the public Sinhala test clips at fixed revisions and write 16 kHz WAV files plus manifests.

pip install pyarrow soundfile numpy huggingface_hub
"""
import argparse, io, json, pathlib, random

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download, snapshot_download

READ = ("heymeowcat/SinhalaASR-Bench", "58da2188f2080ec31afbdab7e8cf352db6c0b44f")
WILD = ("shanaka95/SiWild", "bd9585c3c5af6099fec55993271a806dd639078b")
OUT = pathlib.Path("data")


def save(src, dest):
    pcm, rate = sf.read(src, dtype="float32", always_2d=True)
    if rate != 16000:
        raise SystemExit(f"{dest}: expected 16000 Hz, got {rate}")
    sf.write(dest, np.clip(pcm.mean(axis=1), -1, 1), 16000, subtype="PCM_16")


def write_manifest(name, rows):
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), "clips")


def read_speech(count):
    repo, rev = READ
    shards = [hf_hub_download(repo, f"data/read-0000{i}-of-00002.parquet", repo_type="dataset", revision=rev) for i in range(2)]
    ids = [i for s in shards for i in pq.read_table(s, columns=["id"])["id"].to_pylist()]
    keep = set(random.Random(1).sample(sorted(ids), min(count, len(ids))))
    (OUT / "read").mkdir(parents=True, exist_ok=True)
    rows = []
    for s in shards:
        for batch in pq.ParquetFile(s).iter_batches(batch_size=64):
            for r in batch.to_pylist():
                if r["id"] in keep:
                    dest = OUT / "read" / f"{r['id']}.wav"
                    save(io.BytesIO(r["audio"]["bytes"]), dest)
                    rows.append({"id": r["id"], "audio": str(dest), "text": r["text"], "text_eval": r["text_eval"]})
    write_manifest("read", rows)
    path = hf_hub_download(repo, "predictions/whisper-small-sinhala.jsonl", repo_type="dataset", revision=rev)
    (OUT / "whisper-small-sinhala.jsonl").write_bytes(pathlib.Path(path).read_bytes())


def wild_speech():
    repo, rev = WILD
    root = pathlib.Path(snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=["audio/*"])) / "audio"
    (OUT / "wild").mkdir(parents=True, exist_ok=True)
    rows = []
    for line in (root / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        dest = OUT / "wild" / f"{r['id']}.wav"
        save(str(root / r["file_name"]), dest)
        rows.append({"id": r["id"], "audio": str(dest), "text": r["text"]})
    write_manifest("wild", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--read", type=int, default=2000, help="how many read-speech clips (9292 is all)")
    a = p.parse_args()
    read_speech(a.read)
    wild_speech()
