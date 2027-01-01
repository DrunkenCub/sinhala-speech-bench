"""Everyday Sinhala speech from YODAS v3.1 (CC BY, YouTube). Three steps: cut, then label with the stock model, then pick.

cut   download, cut captioned speech into 4-15 s clips, write talk/all.jsonl and talk/dev.jsonl
pick  keep clips whose caption roughly agrees with the stock model's answer, write talk/plain.jsonl and talk/english.jsonl
Captions are mostly automatic, so the agreement check removes music, bad timing and bad captions.
"""
import json, pathlib, random, re, subprocess, sys, tarfile
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import snapshot_download

REV = "0f84863482334602de47c4bfe2ff8f0b1dd25a46"
OUT = pathlib.Path("data/talk")
HOURS, DEV_VIDEOS, DEV_CLIPS = 170, 40, 400


def clean(s):
    return re.sub(r"[^a-z0-9\u0d80-\u0df3]", "", s.lower())


def english(s):
    return len(re.findall(r"[A-Za-z]{2,}", s))


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diag, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diag, row[j] = row[j], min(diag + (x != y), row[j] + 1, row[j - 1] + 1)
    return row[-1]


def chunks(segments):
    """Cut the timed words at the longest pause that leaves a clip of 4 to 15 seconds."""
    words = []
    for s in segments:
        if s["text"].startswith("[") or "words" not in s:
            words.append((s["start"], None))
            continue
        words += [(s["start"] + w["t"], w["w"].strip()) for w in s["words"] if w["w"].strip()]
    words.sort(key=lambda w: w[0])
    i = 0
    while i < len(words):
        if words[i][1] is None or words[i][1].startswith("["):
            i += 1
            continue
        best, j = None, i + 1
        while j < len(words) and words[j][0] - words[i][0] <= 15000:
            gap = words[j][0] - words[j - 1][0]
            tag = words[j][1] is None or words[j][1].startswith("[")
            if words[j][0] - words[i][0] >= 4000 and (best is None or gap > best[0]):
                best = (gap, j)
            if tag:
                break
            j += 1
        if best is None:
            i = max(j, i + 1)
            continue
        k = best[1]
        text = " ".join(w[1] for w in words[i:k])
        start, end = max(0, words[i][0] - 100), words[k][0] - 40
        if len(clean(text)) / ((end - start) / 1000) >= 4 and len(clean(text)) >= 15:
            yield start / 1000, end / 1000, text
        i = k


def cut():
    root = pathlib.Path(snapshot_download("espnet/yodas3.1", repo_type="dataset", revision=REV,
                                          allow_patterns=["data/si/*"], local_dir="data/yodas")) / "data/si"
    raw = pathlib.Path("data/yodas/raw")
    raw.mkdir(exist_ok=True)
    for t in sorted((root / "audio").glob("*.tar")):
        with tarfile.open(t) as f:
            f.extractall(raw, filter="data")
        t.unlink()
    files = {p.name.split(".")[0]: p for p in raw.rglob("*") if p.is_file() and p.suffix != ".json"}
    rows = [r for p in sorted((root / "metadata").glob("*.parquet")) for r in pq.read_table(p).to_pylist()]
    rows = [r for r in rows if r["transcript"] and r["id"] in files]
    print("videos with audio and captions", len(rows), "audio files", len(files))
    rng = random.Random(1)
    rng.shuffle(rows)
    picked, seconds = [], 0
    for n, r in enumerate(rows):
        c = [(r["id"], i, *x) for i, x in enumerate(chunks(json.loads(r["transcript"])))]
        rng.shuffle(c)
        picked.append((n < DEV_VIDEOS, sorted(c, key=lambda x: english(x[4]) == 0)))
    # clips with English first within each video, and no video may supply more than 45 minutes
    todo = {}
    for dev, c in picked:
        used = 0
        for x in c:
            if used > (120 if dev else 2700) or (not dev and seconds > HOURS * 3600):
                break
            used += x[3] - x[2]
            seconds += 0 if dev else x[3] - x[2]
            todo.setdefault(x[0], []).append((dev, x))
    (OUT / "wav").mkdir(parents=True, exist_ok=True)

    def one(vid):
        full = OUT / f"{vid}.full.wav"
        ok = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(files[vid]), "-ac", "1", "-ar", "16000", str(full)]).returncode == 0
        done = []
        if ok:
            pcm, _ = sf.read(full, dtype="int16")
            for dev, (_, i, a, b, text) in todo[vid]:
                part = pcm[int(a * 16000) : int(b * 16000)]
                if len(part) < 16000 * 3:
                    continue
                p = (OUT / "wav" / f"{vid}_{i}.wav").resolve()
                sf.write(p, part, 16000, subtype="PCM_16")
                done.append((dev, {"id": p.stem, "audio": str(p), "text": text}))
        full.unlink(missing_ok=True)
        return done

    with ThreadPoolExecutor(12) as pool:
        clips = [c for d in pool.map(one, todo) for c in d]
    dev = [c for d, c in clips if d]
    rng.shuffle(dev)
    for name, part in (("all", [c for d, c in clips if not d]), ("dev", dev[:DEV_CLIPS])):
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in part)
        print(name, len(part), "clips,", sum(english(c["text"]) > 0 for c in part), "with English")


def pick():
    answers = {}
    for p in (OUT / "labels").glob("*.jsonl"):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            answers[r["id"]] = r["hyp"]
    out = {k: open(OUT / f"{k}.jsonl", "w", encoding="utf-8") for k in ("plain", "english")}
    count, shown = {"plain": 0, "english": 0, "dropped": 0, "model text": 0}, 0
    for line in open(OUT / "all.jsonl", encoding="utf-8"):
        c = json.loads(line)
        hyp = answers.get(c["id"], "")
        a, b = clean(c["text"]), clean(hyp)
        en_cap, en_hyp = english(c["text"]), english(hyp)
        # English spelled in two scripts looks like a mismatch, so allow for the English letters
        slack = sum(map(len, re.findall(r"[A-Za-z]+", hyp + " " + c["text"])))
        d = distance(a, b) if a and b else 999
        if d > 0.2 * len(a) + slack or len(b) < 0.6 * len(a):
            count["dropped"] += 1
            continue
        garbled = re.search(r"[A-Za-z][\u0d80-\u0dff]|[\u0d80-\u0dff][A-Za-z]", c["text"])
        if en_hyp > en_cap or garbled:
            # captions garble English or spell it in Sinhala letters, and the model spells it better: take its text,
            # unless it skipped speech
            if not en_hyp or len(b) < 0.85 * len(a):
                count["dropped"] += 1
                continue
            c["text"] = hyp
            count["model text"] += 1
        c["text"] = c["text"].strip()
        if c["text"][-1] not in ".?!,":
            c["text"] += "."
        kind = "english" if english(c["text"]) else "plain"
        if kind == "english" and shown < 12:
            shown += 1
            print("CAP", line[line.index("text") + 8 :].strip()[:200], "\nMOD", hyp[:200], "\n")
        count[kind] += 1
        out[kind].write(json.dumps(c, ensure_ascii=False) + "\n")
    print(count)


{"cut": cut, "pick": pick}[sys.argv[1]]()
