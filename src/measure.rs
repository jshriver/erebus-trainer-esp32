//! `--measure-filter <binpack> [max_positions]`: run the training filter over a binpack
//! and report how much it keeps, to set FILTER_KEEP_FRAC in main.rs.

use std::{fs::File, io::BufReader, time::Instant};

use sfbinpack::CompressedTrainingDataEntryReader;

use crate::filter::{self, DESIRED_DISTRIBUTION};

const DEFAULT_MAX: u64 = 50_000_000;
const BAR_WIDTH: usize = 30;

fn bar(frac: f64, width: usize) -> String {
    let filled = ((frac.clamp(0.0, 1.0) * width as f64).round() as usize).min(width);
    format!("{}{}", "█".repeat(filled), "░".repeat(width - filled))
}

fn fmt_count(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 { out.push('_'); }
        out.push(c);
    }
    out
}

pub fn run(args: &[String]) -> ! {
    let Some(path) = args.first() else {
        eprintln!("usage: erebus-trainer-esp32 --measure-filter <file.binpack> [max_positions]");
        std::process::exit(2);
    };
    let max: u64 = args.get(1).map_or(DEFAULT_MAX, |s| {
        s.replace('_', "").parse().unwrap_or_else(|e| crate::die(format!("max_positions: {e}")))
    });

    let file = File::open(path).unwrap_or_else(|e| crate::die(format!("open {path}: {e}")));
    let file_len = file.metadata().map_or(0, |m| m.len());
    let mut reader = CompressedTrainingDataEntryReader::new(BufReader::with_capacity(1 << 20, file))
        .unwrap_or_else(|e| crate::die(format!("read {path}: {e:?}")));

    println!("🔬 measuring filter on {path}");
    println!("   up to {} positions  ·  min ply {}  ·  rebalance {}  ·  random skip {:.0}%",
        fmt_count(max), filter::MIN_PLY, filter::PIECE_COUNT_REBALANCE, filter::RANDOM_SKIP_PROB * 100.0);
    println!("══════════════════════════════════════════════════════════════");

    let (mut seen, mut base_kept, mut kept) = (0u64, 0u64, 0u64);
    let mut base_pc = [0u64; 33];
    let mut kept_pc = [0u64; 33];
    let t0 = Instant::now();

    while reader.has_next() && seen < max {
        let entry = reader.next();
        seen += 1;
        let pc = entry.pos.occupied().count() as usize;
        if filter::base_filter(&entry) {
            base_kept += 1;
            base_pc[pc] += 1;
        }
        // Full filter re-runs base_filter; it must see every position the trainer would.
        if filter::filter(&entry) {
            kept += 1;
            kept_pc[pc] += 1;
        }

        if seen % 1_000_000 == 0 {
            let by_count = seen as f64 / max as f64;
            let by_bytes = if file_len > 0 { reader.read_bytes() as f64 / file_len as f64 } else { 0.0 };
            let done = by_count.max(by_bytes).min(1.0);
            let secs = t0.elapsed().as_secs_f64();
            let eta = if done > 0.0 { secs * (1.0 - done) / done } else { 0.0 };
            print!("\r⏳ {} {:5.1}%  {:>14} seen  keep {:5.1}%  {:4.1}M pos/s  ETA {:4.0}s ",
                bar(done, BAR_WIDTH), done * 100.0, fmt_count(seen),
                kept as f64 / seen as f64 * 100.0, seen as f64 / secs / 1e6, eta);
            use std::io::Write;
            let _ = std::io::stdout().flush();
        }
    }
    println!();
    if seen == 0 { crate::die("no positions read"); }

    let pct = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 * 100.0 };
    println!("══════════════════════════════════════════════════════════════");
    println!("📊 piece-count distribution  (base filter → final, vs target)");
    println!("   pcs   base%   final%  target%");
    for pc in 2..=32 {
        let b = pct(base_pc[pc], base_kept);
        let k = pct(kept_pc[pc], kept);
        let t = DESIRED_DISTRIBUTION[pc] * 100.0;
        println!("   {pc:>3}  {b:6.2}  {k:6.2}  {t:6.2}  {}", bar(k / 5.0, 20));
    }
    println!("══════════════════════════════════════════════════════════════");
    println!("🧮 positions read : {}  in {:.1}s", fmt_count(seen), t0.elapsed().as_secs_f64());
    println!("🧹 base filter    : {} kept ({:.2}%)", fmt_count(base_kept), pct(base_kept, seen));
    println!("⚖️  final filter   : {} kept ({:.2}%)", fmt_count(kept), pct(kept, seen));
    println!("✨ suggested       : const FILTER_KEEP_FRAC: f64 = {:.3};", kept as f64 / seen as f64);
    println!("👋 done — paste that into src/main.rs if this binpack is typical of the corpus.");
    std::process::exit(0);
}
