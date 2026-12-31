use std::env;
use std::fs;
use std::process;
use std::thread;

fn default_threads() -> usize {
    thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(2)
}

fn read_pcm_f32le(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read PCM file '{path}': {e}"))?;
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "PCM file '{path}' byte length ({}) is not a multiple of 4",
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn parse_flag_value(args: &[String], flag: &str) -> Option<String> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == flag {
            return iter.next().cloned();
        }
    }
    None
}

fn require_flag(args: &[String], flag: &str) -> Result<String, String> {
    parse_flag_value(args, flag).ok_or_else(|| format!("missing required flag {flag}"))
}

fn parse_threads(args: &[String]) -> Result<usize, String> {
    match parse_flag_value(args, "--threads") {
        Some(raw) => raw
            .parse::<usize>()
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| format!("invalid --threads value: {raw}")),
        None => Ok(default_threads()),
    }
}

fn cmd_detect(args: &[String]) -> Result<(), String> {
    let lid_path = require_flag(args, "--lid")?;
    let vad_path = require_flag(args, "--vad")?;
    let pcm_path = require_flag(args, "--pcm")?;
    let langs_csv = require_flag(args, "--langs")?;
    let threads = parse_threads(args)?;

    let candidates: Vec<&str> = langs_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if candidates.is_empty() {
        return Err("no candidate languages provided via --langs".to_string());
    }

    let vad_bytes = fs::read(&vad_path).map_err(|e| format!("cannot read VAD '{vad_path}': {e}"))?;
    let mut lid = tinyasr::lid::Model::from_file(&lid_path)
        .map_err(|e| format!("failed to load tinylid model: {e}"))?;
    lid.set_vad(&vad_bytes)
        .map_err(|e| format!("failed to load VAD into tinylid: {e}"))?;
    lid.set_threads(threads);

    let pcm = read_pcm_f32le(&pcm_path)?;
    // Use up to the first 120 seconds for language detection to stay fast on long videos.
    let max_detect_samples = (tinyasr::SAMPLE_RATE as usize) * 120;
    let sample = &pcm[..pcm.len().min(max_detect_samples)];

    match lid.detect(sample, &candidates) {
        Some((lang, prob)) => {
            println!("{{\"lang\":\"{}\",\"prob\":{prob:.6}}}", json_escape(&lang));
        }
        None => {
            println!("{{\"lang\":null,\"prob\":0.0}}");
        }
    }
    Ok(())
}

fn cmd_transcribe(args: &[String]) -> Result<(), String> {
    let asr_path = require_flag(args, "--asr")?;
    let vad_path = require_flag(args, "--vad")?;
    let lang = require_flag(args, "--lang")?;
    let pcm_path = require_flag(args, "--pcm")?;
    let threads = parse_threads(args)?;

    let mut models = tinyasr::Models::load_file(&asr_path, &vad_path)
        .map_err(|e| format!("failed to load tinyasr models: {e}"))?;
    models.set_threads(threads);

    let pcm = read_pcm_f32le(&pcm_path)?;
    let mut tx = tinyasr::Transcription::new(&models, &lang, tinyasr::DEFAULT_BEAM)?;

    let mut chunks: Vec<Vec<tinyasr::Word>> = Vec::new();
    let chunk_size = (tinyasr::SAMPLE_RATE as usize) * 10;
    for slice in pcm.chunks(chunk_size) {
        tx.push(slice);
        for words in tx.by_ref() {
            if !words.is_empty() {
                chunks.push(words);
            }
        }
    }
    tx.finish();
    for words in tx {
        if !words.is_empty() {
            chunks.push(words);
        }
    }

    let mut out = String::from("{\"chunks\":[");
    for (ci, words) in chunks.iter().enumerate() {
        if ci > 0 {
            out.push(',');
        }
        out.push('[');
        for (wi, w) in words.iter().enumerate() {
            if wi > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"text\":\"{}\",\"start\":{:.3},\"end\":{:.3},\"join\":{}}}",
                json_escape(&w.text),
                w.start,
                w.end,
                if w.join { "true" } else { "false" }
            ));
        }
        out.push(']');
    }
    out.push_str("]}");
    println!("{out}");
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        return Err(
            "usage: tinyasr-runner <detect|transcribe> [flags...]".to_string(),
        );
    }
    match args[1].as_str() {
        "detect" => cmd_detect(&args[2..]),
        "transcribe" => cmd_transcribe(&args[2..]),
        other => Err(format!("unknown subcommand: {other}")),
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("tinyasr-runner error: {err}");
        process::exit(1);
    }
}
