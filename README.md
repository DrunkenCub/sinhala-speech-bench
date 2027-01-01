# Sinhala Tiny

A 38 MB speech-to-text model for Sinhala that runs on an ordinary processor, with no internet or graphics card. This repository also holds the Rust tool that scores it and the scripts that trained it.

It is a fine-tuned version of an existing open model, not one trained from scratch. Credits are in [NOTICE](NOTICE).

## Results

1 January 2027, GitHub-hosted machines, one thread. Lower errors are better, higher speed is better.

| Clips | Model | Word errors | Letter errors | Speed, Intel Xeon 8573C | Speed, ARM Neoverse-N2 |
|---|---|---:|---:|---:|---:|
| Read speech (2,000) | **Sinhala Tiny**, beam 4 | **22.3%** | **4.8%** | 19.8x real time | 15.5x |
| Read speech (2,000) | Starting model, beam 4 | 23.4% | 6.3% | 19.7x | 15.5x |
| Read speech (2,000) | Whisper small, Sinhala fine-tune | 17.7% | 3.9% | not measured | not measured |
| Noisy YouTube (65) | **Sinhala Tiny**, beam 4 | **26.5%** | **13.0%** | 19.2x | 15.7x |
| Noisy YouTube (65) | Starting model, beam 4 | 31.7% | 19.1% | 18.9x | 15.7x |
| Noisy YouTube (65) | Starting model, beam 1 | 29.9% | 15.4% | 20.1x | 16.2x |

Error rates are from the Intel run; the ARM run is within 0.1 points. Full tables with 95% ranges, including beam 1, are in [results](results).

## Limits

- About one word in four or five is still wrong. Check the text before relying on it.
- The much larger Whisper small fine-tune is more accurate on read speech. That row scores answers its author published; we did not run it. It was trained on other recordings from the same collection as the read-speech test, and so was our model.
- The YouTube set has only 65 clips, so its ranges are wide.
- Training clips share no clip, speaker or sentence with the read-speech test. For the YouTube test we found no matching text in the training clips, but the training set hides video names, so we cannot rule out a shared speaker.
- The model file still contains five other languages. We only tested Sinhala, and the others may have got worse.
- We first aimed for 17.7% word errors on read speech and did not reach it.

## Try it

```bash
scripts/get_engine.sh
cargo build --release
echo '{"id": "my-clip", "audio": "my-clip.wav"}' > my.jsonl
target/release/sinhala-speech-bench run --manifest my.jsonl --model models/sinhala-tiny.tzf \
  --vad models/silero_vad.onnx --beam 4 --threads 1 --out answers.jsonl --speed speed.json
```

Audio must be 16 kHz mono 16-bit WAV: `ffmpeg -i input.mp3 -ac 1 -ar 16000 -c:a pcm_s16le my-clip.wav`. The text is written to `answers.jsonl`.

## Repeat the test

```bash
pip install pyarrow soundfile numpy huggingface_hub
python scripts/fetch_data.py --read 2000
scripts/bench.sh
```

Or start the `bench` workflow on GitHub. To score another engine, write one line per clip as `{"id": "...", "hyp": "..."}` and use the `score` command.

Both texts are cleaned the same way before scoring: punctuation and joiners removed, split vowel signs composed, Latin letters lowercased. Sinhala word breaks are written unevenly, so the full tables also give letter errors without spaces. A missing answer stops the run instead of being skipped.

## How it was trained

- 192 hours of read speech from OpenSLR 52 and 118 hours of everyday speech from the Sinhala part of YODAS v3.1.
- YouTube captions were kept only where they roughly agreed with the starting model. Where captions garbled English words, the starting model's text was used.
- 10,000 training steps, then 1,500 more while shrinking to INT4, on one RTX 4090.
- The result was averaged with the starting model, 75% to 25%. That share was chosen on separate clips, not on the two tests above.

The steps are in [train/trial2.sh](train/trial2.sh).

## Licence

Code and model: Apache 2.0. Training and test audio have their own licences and are not included. See [NOTICE](NOTICE).
