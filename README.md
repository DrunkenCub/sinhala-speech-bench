# sinhala-speech-bench

A small Rust tool that measures how accurate and how fast Sinhala speech recognition is, on the same clips and the same machine.

## First results

GitHub-hosted machines, one thread, 1 January 2027. Lower errors are better, higher speed is better.

| Clips | Engine | Word errors | Letter errors | Speed, AMD EPYC 9V74 | Speed, ARM Neoverse-N2 |
|---|---|---:|---:|---:|---:|
| Read speech (2,000) | TinyASR, beam 1 | 24.3% | 6.6% | 19.5x real time | 16.1x |
| Read speech (2,000) | TinyASR, beam 4 | 23.4% | 6.3% | 18.4x | 15.6x |
| Read speech (2,000) | Whisper small, Sinhala fine-tune | 17.7% | 3.9% | not measured | not measured |
| Noisy YouTube (65) | TinyASR, beam 1 | 29.9% | 15.4% | 19.3x | 16.2x |
| Noisy YouTube (65) | TinyASR, beam 4 | 31.7% | 19.1% | 18.3x | 15.7x |

Error rates are from the AMD run; the ARM run is within 0.1 points. Full tables with 95% ranges are in [results](results).

## Read this before quoting the numbers

- The Whisper row scores answers its author published for these clips. It was trained on other recordings from the same collection (OpenSLR 52), which helps it here. We did not run it, so it has no speed.
- The read-speech clips are a fixed random sample of 2,000 out of 9,292.
- The YouTube set is only 65 clips, so its ranges are wide. The gap between beam 1 and beam 4 there is not proof that one is better.
- The YouTube references write English words in Latin letters. An engine that writes them in Sinhala letters is marked wrong even when it heard them correctly.
- These are shared cloud machines. Compare engines within one run, not with speeds published elsewhere.

## How it scores

Both texts are cleaned the same way: punctuation and joiners removed, split vowel signs composed, Latin letters lowercased. The cleaned references match the data set's own cleaned text on 1,995 of the 2,000 clips. The tool also reports letter errors without spaces, because Sinhala word breaks are written unevenly. A missing answer stops the run instead of being skipped.

## Run it

```bash
scripts/get_tinyasr.sh
cargo build --release
pip install pyarrow soundfile numpy huggingface_hub
python scripts/fetch_data.py --read 2000
scripts/bench.sh
```

Or start the `bench` workflow on GitHub.

To score another engine, write one line per clip as `{"id": "...", "hyp": "..."}` and use the `score` command.

## Next: a faster Sinhala model

Not built yet. It passes only if, on the same machine and clips, it is:

- at least 2 times as fast as TinyASR beam 1 on one thread, and
- no worse than 23.4% word errors on read speech and 29.9% on the YouTube set.

No clip or speaker from the test sets may be used for training.

## Credits and licences

Code: Apache 2.0. Audio is downloaded, not stored here.

- [SinhalaASR-Bench](https://huggingface.co/datasets/heymeowcat/SinhalaASR-Bench), from [OpenSLR 52](https://www.openslr.org/52/): CC BY-SA 4.0
- [SiWild](https://huggingface.co/datasets/shanaka95/SiWild): CC BY 4.0
- [TinyASR](https://github.com/dkaraush/tinyasr): Apache 2.0
