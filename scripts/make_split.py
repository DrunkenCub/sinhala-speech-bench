"""Choose training clips from OpenSLR 52 that share no clip, speaker or sentence with the read-speech test set.

Standard library only. Writes data/train_split.tsv (clip id, speaker, text) and prints what was dropped.
The whole 9,292-clip test set is held out, not just the 2,000 clips we score.
"""
import csv, json, pathlib, re, unicodedata, urllib.request

TSV = "https://www.openslr.org/resources/52/utt_spk_text.tsv"
TEST = ("https://huggingface.co/datasets/heymeowcat/SinhalaASR-Bench/resolve/"
        "58da2188f2080ec31afbdab7e8cf352db6c0b44f/predictions/whisper-small-sinhala.jsonl")
OUT = pathlib.Path("data/train_split.tsv")


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "sinhala-speech-bench"})
    return urllib.request.urlopen(req, timeout=300).read().decode("utf-8")


def key(text):
    """A sentence without spaces, punctuation or joiners, so near-identical copies match."""
    text = unicodedata.normalize("NFC", text).lower()
    return "".join(c for c in text if c.isalnum() or ("\u0d80" <= c <= "\u0dff" and c != "\u0df4"))


def main():
    clips = [r[:3] for r in csv.reader(fetch(TSV).splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE) if len(r) >= 3]
    test = [json.loads(line) for line in fetch(TEST).splitlines() if line.strip()]
    test_ids = {re.sub("^slr52_", "", t["id"]) for t in test}
    speaker = {c[0]: c[1] for c in clips}
    missing = [i for i in test_ids if i not in speaker]
    if missing:
        raise SystemExit(f"{len(missing)} test clips are not in OpenSLR 52, e.g. {missing[:3]}: cannot hold out their speakers")
    test_speakers = {speaker[i] for i in test_ids}
    test_sentences = {key(t["ref"]) for t in test}

    kept, by_speaker, by_sentence = [], 0, 0
    for clip, who, text in clips:
        if who in test_speakers:
            by_speaker += 1
        elif key(text) in test_sentences or not key(text):
            by_sentence += 1
        else:
            kept.append((clip, who, text))
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, quotechar=None, escapechar="\\").writerows(kept)
    print(f"all clips {len(clips)}, speakers {len(set(speaker.values()))}")
    print(f"test clips {len(test_ids)}, test speakers {len(test_speakers)}")
    print(f"dropped: {by_speaker} by test speaker, {by_sentence} by test sentence or empty text")
    print(f"kept for training: {len(kept)} clips, {len({k[1] for k in kept})} speakers")


if __name__ == "__main__":
    main()
