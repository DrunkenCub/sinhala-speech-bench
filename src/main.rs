use serde_json::{json, Value};
use sinhala_speech_bench::{norm::normalize, score, wav};
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

type Res<T> = Result<T, String>;

const HELP: &str = "sinhala-speech-bench <command> [--option value]...

  run    --manifest F --model F.tzf --vad F.onnx --beam N --threads N --out F.jsonl --speed F.json
         transcribe every clip with tinyasr and time it
  score  --manifest F --answers F.jsonl --name S --set S [--speed F.json] --out F.json
         compare answers ({\"id\", \"hyp\"} per line) with the references
  check  --manifest F
         compare our text cleaning with the data set's own cleaned text
  table  F.json...
         print results as a Markdown table";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let done = match args.first().map(String::as_str) {
        Some("run") => run(&options(&args[1..])),
        Some("score") => score_cmd(&options(&args[1..])),
        Some("check") => check(&options(&args[1..])),
        Some("table") => table(&args[1..]),
        _ => Err(HELP.into()),
    };
    if let Err(e) = done {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

type Opts = HashMap<String, String>;

fn options(args: &[String]) -> Opts {
    args.chunks(2).filter(|p| p.len() == 2).map(|p| (p[0].trim_start_matches('-').to_string(), p[1].clone())).collect()
}

fn need<'a>(o: &'a Opts, k: &str) -> Res<&'a str> {
    o.get(k).map(String::as_str).ok_or_else(|| format!("missing --{k}"))
}

fn number(o: &Opts, k: &str) -> Res<usize> {
    need(o, k)?.parse().map_err(|_| format!("--{k} must be a number"))
}

fn read(p: &str) -> Res<Vec<u8>> {
    std::fs::read(p).map_err(|e| format!("{p}: {e}"))
}

fn write(p: &str, s: &str) -> Res<()> {
    std::fs::write(p, s).map_err(|e| format!("{p}: {e}"))
}

fn lines(p: &str) -> Res<Vec<Value>> {
    let text = String::from_utf8(read(p)?).map_err(|e| format!("{p}: {e}"))?;
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).map_err(|e| format!("{p}: {e}"))).collect()
}

fn text<'a>(v: &'a Value, k: &str) -> Res<&'a str> {
    v[k].as_str().ok_or_else(|| format!("missing \"{k}\" in {v}"))
}

fn run(o: &Opts) -> Res<()> {
    let (beam, threads) = (number(o, "beam")?, number(o, "threads")?);
    let mut models = tinyasr::Models::load_file(need(o, "model")?, need(o, "vad")?)?;
    models.set_threads(threads);
    let clips: Vec<(String, Vec<f32>)> = lines(need(o, "manifest")?)?
        .iter()
        .map(|c| {
            let path = text(c, "audio")?;
            Ok((text(c, "id")?.to_string(), wav::parse(&read(path)?).map_err(|e| format!("{path}: {e}"))?))
        })
        .collect::<Res<_>>()?;
    let first = clips.first().ok_or("no clips")?;
    transcribe(&models, &first.1, beam)?; // warm-up, not timed

    let out = need(o, "out")?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).map_err(|e| format!("{out}: {e}"))?);
    let mut ms: Vec<f64> = Vec::with_capacity(clips.len());
    for (id, pcm) in &clips {
        let t = Instant::now();
        let hyp = transcribe(&models, pcm, beam)?;
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
        writeln!(f, "{}", json!({"id": id, "hyp": hyp})).map_err(|e| e.to_string())?;
    }
    f.flush().map_err(|e| e.to_string())?;

    let audio_s: f64 = clips.iter().map(|c| c.1.len() as f64 / tinyasr::SAMPLE_RATE as f64).sum();
    let work_s = ms.iter().sum::<f64>() / 1000.0;
    ms.sort_by(f64::total_cmp);
    let at = |p: f64| ms[((ms.len() - 1) as f64 * p) as usize];
    let speed = json!({
        "audio_s": audio_s, "work_s": work_s, "times_realtime": audio_s / work_s,
        "clip_ms_p50": at(0.5), "clip_ms_p95": at(0.95), "threads": threads, "beam": beam,
        "arch": std::env::consts::ARCH,
    });
    println!("{speed}");
    write(need(o, "speed")?, &speed.to_string())
}

fn transcribe(m: &tinyasr::Models, pcm: &[f32], beam: usize) -> Res<String> {
    let mut t = tinyasr::Transcription::new(m, "si", beam)?;
    t.push(pcm);
    t.finish();
    let mut s = String::new();
    for word in t.flatten() {
        if !word.join && !s.is_empty() {
            s.push(' ');
        }
        s.push_str(&word.text);
    }
    Ok(s)
}

fn score_cmd(o: &Opts) -> Res<()> {
    let answers: HashMap<String, String> =
        lines(need(o, "answers")?)?.iter().map(|a| Ok((text(a, "id")?.to_string(), text(a, "hyp")?.to_string()))).collect::<Res<_>>()?;
    let mut counts = Vec::new();
    for c in lines(need(o, "manifest")?)? {
        let id = text(&c, "id")?;
        // a missing answer is an error, not a skip: skipping hard clips would flatter the score
        let hyp = answers.get(id).ok_or_else(|| format!("no answer for clip {id}"))?;
        counts.push(score::count(text(&c, "text")?, hyp));
    }
    let s = score::summarize(&counts);
    let speed: Value = match o.get("speed") {
        Some(p) => serde_json::from_slice(&read(p)?).map_err(|e| format!("{p}: {e}"))?,
        None => Value::Null,
    };
    let r = json!({
        "name": need(o, "name")?, "set": need(o, "set")?, "clips": s.clips, "empty": s.empty, "wer": s.wer,
        "wer_low": s.wer_ci.0, "wer_high": s.wer_ci.1, "cer": s.cer, "cer_ns": s.cer_ns, "speed": speed,
    });
    println!("{r}");
    write(need(o, "out")?, &r.to_string())
}

fn check(o: &Opts) -> Res<()> {
    let (mut n, mut differ) = (0, 0);
    for c in lines(need(o, "manifest")?)? {
        let Some(theirs) = c["text_eval"].as_str() else { continue };
        n += 1;
        let ours = normalize(text(&c, "text")?);
        // only joiners may be dropped from theirs, so any other difference shows up
        let theirs: String = theirs.chars().filter(|&ch| ch != '\u{200D}' && ch != '\u{200C}').collect();
        if ours != theirs {
            differ += 1;
            if differ <= 10 {
                println!("ours:   {ours}\ntheirs: {theirs}\n");
            }
        }
    }
    println!("text cleaning differs on {differ} of {n} clips");
    Ok(())
}

fn table(files: &[String]) -> Res<()> {
    println!("| Clips | Engine | Word errors % (95% range) | Letter errors % | Letter errors %, no spaces | Empty | Speed (x real time) | p95 per clip |");
    println!("|---|---|---:|---:|---:|---:|---:|---:|");
    for p in files {
        let r: Value = serde_json::from_slice(&read(p)?).map_err(|e| format!("{p}: {e}"))?;
        let f = |k: &str| r[k].as_f64().unwrap_or(0.0);
        let (fast, p95) = match r["speed"]["times_realtime"].as_f64() {
            Some(x) => (format!("{x:.1}"), format!("{:.0} ms", r["speed"]["clip_ms_p95"].as_f64().unwrap_or(0.0))),
            None => ("not measured".into(), "not measured".into()),
        };
        println!(
            "| {} ({}) | {} | {:.1} ({:.1}-{:.1}) | {:.1} | {:.1} | {} | {fast} | {p95} |",
            r["set"].as_str().unwrap_or(""), r["clips"], r["name"].as_str().unwrap_or(""),
            f("wer"), f("wer_low"), f("wer_high"), f("cer"), f("cer_ns"), r["empty"]
        );
    }
    Ok(())
}
