//! erebus-trainer-esp32 -- bullet trainer for the erebus-esp32 NNUE arch.
//!
//! Network topology:  (768x16hm -> 512)x2 -> 32 -> 32 -> 1, 8 output buckets
//!
//!   Inputs per perspective: HalfKAv2_hm, 768 × 16 king buckets = 12 288 features
//!
//!   Feature transformer (per perspective, shared weights):
//!     Sparse Linear [12288 → L0_SIZE] → SCReLU
//!
//!   Concat STM + NTM → [2×L0_SIZE = 1024]
//!
//!   Subnet (each layer selected by material-count output bucket):
//!     Dense [1024 → 32] → SCReLU
//!     Dense [32   → 32] → SCReLU
//!     Dense [32   → 1]
//!
//!   Quantised size ≈ 12.9 MB (FT 12 288×512 i16 = 12.58 MB dominates).
//!
//! Produces `<OUT_DIR>/<NET_ID>-<N>/quantised.bin`.
//!
//! Usage:
//!   cargo build --release --features cuda
//!   ./erebus-trainer-esp32 <data.binpack | data-dir> [more paths...]

mod filter;
mod inputs;
mod loader;
mod measure;

use std::sync::{Arc, Mutex};

use bullet_lib::{
    game::{
        formats::bulletformat::ChessBoard,
        inputs::SparseInputType,
        outputs::{MaterialCount, OutputBuckets},
    },
    trainer::schedule::lr::{self, LrScheduler},
    value::save::save_to_checkpoint,
};
use bullet_trainer::{
    model::{InitSettings, ModelDefinition, ModelInputs, ModelInputsMapper, ModelWeights, SavedFormat},
    optimiser::{
        Optimiser,
        adam::{AdamW, AdamWParams},
    },
    reader::ReadMapLoader,
    run::{DefaultDevice, TrainingSchedule, TrainingSteps, train},
};
use inputs::HalfKAv2Hm;
use loader::ResumableBinpackLoader;

// ========================= CONFIG -- edit, then `cargo build --release` =========================

/// Accumulator size PER PERSPECTIVE (no pairwise activation; FT outputs L0_SIZE directly).
const L0_SIZE: usize = 512;

/// Width of the first dense hidden layer.
const L1_SIZE: usize = 32;

/// Width of the second dense hidden layer.
const L2_SIZE: usize = 32;

/// Material-count output buckets. MUST equal the engine constant.
const OUTPUT_BUCKETS: usize = 8;

/// Feature-transformer quantisation. Saved as i16.
const QA: i16 = 255;

/// Quantisation for the dense layers following the FT (i8 save).
const QB: i16 = 64;

/// Weight clip for the FT weights and the shared factoriser.
/// Keeps |merged weight| × QA inside i16 even with the factoriser added.
const L0_CLIP: f32 = 0.99;

const NET_ID: &str = "erebus-esp32";
const OUT_DIR: &str = "checkpoints";

/// Fraction of the (filtered) corpus to train on.  0.3841 × 0.558 keep × 218.8B raw
/// = ~47B positions = 469 superbatches, the size this net is expected to saturate at.
/// Each session still reads its whole file.  469 (not 470) makes the plan end exactly
/// at the end of file 18 of train-order.txt: files 1-2 ran under the old 0.215-keep
/// filter (SB 1..=16), files 3-18 under this one (SB 17..=469).
const TOTAL_PASSES: f64 = 0.3841;
const PASS_FRACTION_PER_FILE: f64 = 1.0;

/// Known raw position counts keyed by binpack basename.
/// Sum = 218_849_949_380 over 41 files (from binpack_counter).
const POSITION_COUNTS: &[(&str, u64)] = &[
    ("test60-2021-11-nov-12tb7p.min-v2.relabel-BT4-tf13tune.binpack", 1_452_424_355),
    ("test60-2021-12-dec-12tb7p.min-v2.relabel-BT4-tf13tune.binpack", 1_363_206_227),
    ("test77-2021-12-dec-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack", 6_286_624_013),
    ("test78-2022-01-to-05-jantomay-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack", 7_419_909_666),
    ("test78-2022-06-to-09-juntosep-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack", 3_574_170_531),
    ("test79-2022-04-apr-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack", 2_930_087_205),
    ("test79-2022-05-may-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack", 2_284_179_270),
    ("test80-2022-06-jun-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack", 4_488_679_928),
    ("test80-2022-07-jul-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack", 4_835_573_847),
    ("test80-2022-08-aug-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack", 3_801_599_910),
    ("test80-2022-09-sep-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack", 4_171_904_814),
    ("test80-2022-10-oct-16tb7p.v6-dd.relabel-BT4-tf13tune.part_0.binpack", 2_030_804_185),
    ("test80-2022-10-oct-16tb7p.v6-dd.relabel-BT4-tf13tune.part_1.binpack", 2_030_725_513),
    ("test80-2022-11-nov-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack", 4_608_318_891),
    ("test80-2023-01-jan-16tb7p.v6-sk20.min.relabel-BT4-tf13tune.binpack", 4_707_093_556),
    ("test80-2023-02-feb-16tb7p.v6-dd.min.relabel-BT4-tf13tune.binpack", 3_626_845_354),
    ("test80-2023-03-mar-2tb7p.v6-sk16.min.relabel-BT4-tf13tune.binpack", 5_520_899_664),
    ("test80-2023-04-apr-2tb7p.v6-sk16.min.relabel-BT4-tf13tune.binpack", 5_653_619_110),
    ("test80-2023-05-may-2tb7p.v6.min.relabel-BT4-tf13tune.binpack", 5_600_480_538),
    ("test80-2023-06-jun-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack", 6_756_356_195),
    ("test80-2023-07-jul-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack", 6_212_977_488),
    ("test80-2023-08-aug-2tb7p.v6.min.relabel-BT4-tf13tune.binpack", 2_693_519_136),
    ("test80-2023-09-sep-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack", 3_257_611_143),
    ("test80-2023-10-oct-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack", 3_012_783_968),
    ("test80-2023-11-nov-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack", 2_724_311_169),
    ("test80-2023-12-dec-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack", 3_016_184_922),
    ("leela96-filt-v2.min.split_0.relabel-BT4-tf13tune.binpack", 5_681_356_602),
    ("leela96-filt-v2.min.split_1.relabel-BT4-tf13tune.binpack", 5_679_303_898),
    ("leela96-filt-v2.min.split_2.relabel-BT4-tf13tune.binpack", 5_680_096_474),
    ("leela96-filt-v2.min.split_3.relabel-BT4-tf13tune.binpack", 5_681_363_129),
    ("leela96-filt-v2.min.split_4.relabel-BT4-tf13tune.binpack", 5_680_919_670),
    ("T60T70wIsRightFarseerT60T74T75T76.split_0.relabel-BT4-tf13tune.binpack", 9_133_725_682),
    ("T60T70wIsRightFarseerT60T74T75T76.split_1.relabel-BT4-tf13tune.binpack", 9_150_872_906),
    ("T60T70wIsRightFarseerT60T74T75T76.split_2.relabel-BT4-tf13tune.binpack", 9_136_446_438),
    ("T60T70wIsRightFarseerT60T74T75T76.split_3.relabel-BT4-tf13tune.binpack", 9_128_728_654),
    ("T60T70wIsRightFarseerT60T74T75T76.split_4.relabel-BT4-tf13tune.binpack", 9_160_229_495),
    ("dfrc_n5000.relabel-BT4-tf13tune.binpack", 12_353_351_142),
    ("fishpack32.relabel-BT4-tf13tune.binpack", 2_555_358_353),
    ("multinet_pv-2_diff-100_nodes-5000.relabel-BT4-tf13tune.binpack", 9_485_503_089),
    ("nodes5000pv2_UHO.relabel-BT4-tf13tune.binpack", 13_937_427_120),
    ("wrongIsRight_nodes5000pv2.relabel-BT4-tf13tune.binpack", 2_344_376_130),
];

/// Fraction of raw positions that survive `filter::filter` (base filter + piece-count
/// rebalancing + random skip).  Sizes the plan: global_end counts *kept* positions.
/// Measure with `erebus-trainer-esp32 --measure-filter <file.binpack>`.
/// 0.558 measured on 8.6M positions of a test80 (2024-04) binpack with the base filter
/// only (rebalancing and random skip off).  Re-measure if filter.rs changes.
const FILTER_KEEP_FRAC: f64 = 0.558;
const MAX_SUPERBATCH: usize = 5000;

const BATCH_SIZE: usize = 16_384;
const BATCHES_PER_SUPERBATCH: usize = 6104;
const SAVE_RATE: usize = 2;

const LR_START: f32 = 0.001;
const LR_FINAL: f32 = 2.5e-6;

/// Linear WDL blend: lambda = WDL_START + t*(WDL_END-WDL_START) over 1..=global_end.
const WDL_START: f32 = 0.2;
const WDL_END: f32 = 0.6;

const EVAL_SCALE: f32 = 400.0;

const ROTATE_DATA_EACH_SESSION: bool = true;

const DATA_THREADS: usize = 4;
const SHUFFLE_BUFFER_MB: usize = 4096;

// =============================================================================================

/// Number of FT inputs per perspective (HalfKAv2_hm).
const NUM_HALFKA_INPUTS: usize = 768 * inputs::NUM_HALFKA_BUCKETS;

pub(crate) fn die(msg: impl AsRef<str>) -> ! {
    eprintln!("erebus-trainer-esp32: {}", msg.as_ref());
    std::process::exit(1);
}

fn nothing_to_do(msg: impl AsRef<str>) -> ! {
    println!("{}", msg.as_ref());
    std::process::exit(3);
}

fn usage() -> ! {
    eprintln!(
        "erebus-trainer-esp32 -- erebus-esp32 NNUE trainer\n\
         \n\
         usage:  erebus-trainer-esp32 <PATH>...\n\
         \n\
         Each PATH is a .binpack file or a directory (all *.binpack inside,\n\
         sorted by name).\n\
         \n\
         erebus-trainer-esp32 --measure-filter <file.binpack> [max_positions]\n\
         measures the filter's keep rate (for FILTER_KEEP_FRAC).\n\
         \n\
         All hyper-parameters are compiled in -- see the\n\
         CONFIG block in src/main.rs.  Resume from {OUT_DIR}/{NET_ID}-<N>/ is\n\
         automatic."
    );
    std::process::exit(2);
}

fn collect_data_paths(inputs: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for inp in inputs {
        let p = std::path::Path::new(inp);
        if p.is_dir() {
            let mut found: Vec<String> = std::fs::read_dir(p)
                .unwrap_or_else(|e| die(format!("read_dir {inp}: {e}")))
                .flatten()
                .map(|e| e.path())
                .filter(|q| q.extension().map(|x| x == "binpack").unwrap_or(false))
                .map(|q| q.to_string_lossy().into_owned())
                .collect();
            found.sort();
            if found.is_empty() { die(format!("no *.binpack files in directory {inp}")); }
            out.extend(found);
        } else if p.is_file() {
            out.push(inp.clone());
        } else {
            die(format!("data path does not exist: {inp}"));
        }
    }
    out
}

fn basename(path: &str) -> String {
    std::path::Path::new(path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string())
}

fn count_for(path: &str) -> u64 {
    let side = format!("{path}.count");
    if let Ok(raw) = std::fs::read_to_string(&side) {
        let digits: String = raw.chars().filter(char::is_ascii_digit).collect();
        return digits.parse().unwrap_or_else(|e| die(format!("{side}: no valid integer ({e})")));
    }
    let base = basename(path);
    match POSITION_COUNTS.iter().find(|(name, _)| *name == base) {
        Some((_, n)) => *n,
        None => die(format!(
            "no position count for '{base}': add it to POSITION_COUNTS in src/main.rs, \
             or drop a '{side}' sidecar file next to it, or set EREBUS_ESP32_END_SB=N"
        )),
    }
}

fn corpus_positions() -> u64 {
    POSITION_COUNTS.iter().map(|(_, n)| *n).sum()
}

fn session_path() -> String { format!("{OUT_DIR}/{NET_ID}.session") }

fn read_session() -> Option<(usize, usize)> {
    let s = std::fs::read_to_string(session_path()).ok()?;
    let mut it = s.split_whitespace();
    Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
}

fn write_session(began: usize, stop: usize) {
    let _ = std::fs::create_dir_all(OUT_DIR);
    if let Err(e) = std::fs::write(session_path(), format!("{began} {stop}\n")) {
        eprintln!("erebus-trainer-esp32: warning: could not write session file: {e}");
    }
}

/// Saved next to each checkpoint: "<binpack basename> <byte offset>" of the next
/// unread chunk, so a resume can seek straight back to where the loader was.
const DATA_POS_FILE: &str = "data_pos";

fn read_data_pos(checkpoint_dir: &str) -> Option<(String, u64)> {
    let s = std::fs::read_to_string(format!("{checkpoint_dir}/{DATA_POS_FILE}")).ok()?;
    let (name, offset) = s.trim().rsplit_once(' ')?;
    Some((name.to_string(), offset.parse().ok()?))
}

fn latest_checkpoint() -> Option<(String, usize)> {
    let prefix = format!("{NET_ID}-");
    let mut best: Option<(String, usize)> = None;
    for ent in std::fs::read_dir(OUT_DIR).ok()?.flatten() {
        let path = ent.path();
        if !path.is_dir() { continue; }
        let name = ent.file_name();
        let name = name.to_string_lossy();
        let Some(num) = name.strip_prefix(&prefix) else { continue };
        let Ok(n) = num.parse::<usize>() else { continue };
        if !path.join("optimiser_state").is_dir() { continue; }
        if best.as_ref().map_or(true, |(_, b)| n > *b) {
            best = Some((path.to_string_lossy().into_owned(), n));
        }
    }
    best
}

fn wdl_lambda(superbatch: usize, global_end: usize) -> f32 {
    let denom = global_end.saturating_sub(1).max(1) as f32;
    let t = (superbatch.saturating_sub(1) as f32 / denom).clamp(0.0, 1.0);
    WDL_START + t * (WDL_END - WDL_START)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") { usage(); }
    if args[0] == "--measure-filter" { measure::run(&args[1..]); }

    // ---- feature-set instances ----
    let psqt = HalfKAv2Hm::new();
    let output_buckets = MaterialCount::<OUTPUT_BUCKETS>;

    // ---- resume ----
    let (resume_dir, start_superbatch) = match latest_checkpoint() {
        Some((dir, n)) => {
            println!("resume: {dir} (completed superbatch {n}) -> continuing from {}", n + 1);
            (Some(dir), n + 1)
        }
        None => {
            println!("resume: no '{OUT_DIR}/{NET_ID}-<N>' checkpoint -> starting fresh");
            (None, 1)
        }
    };

    // ---- data files ----
    let mut files = collect_data_paths(&args);
    let saved_pos = resume_dir.as_deref().and_then(read_data_pos).and_then(|(name, offset)| {
        files.iter().position(|f| basename(f) == name).map(|i| (i, offset))
    });
    let start_pos = if let Some((i, offset)) = saved_pos {
        // Continue where the loader was.  Rotation is skipped: the file order is a
        // cycle either way, so starting at file i keeps the same sequence.
        println!("resume: data position {} @ byte {offset}", files[i]);
        (i, offset)
    } else {
        if resume_dir.is_some() {
            println!("resume: no saved data position for these files -> reading them from the start");
        }
        if ROTATE_DATA_EACH_SESSION && files.len() > 1 {
            let k = (start_superbatch - 1) % files.len();
            if k != 0 {
                files.rotate_left(k);
                println!("rotated {} file(s) left by {k}", files.len());
            }
        }
        (0, 0)
    };
    let paths_ref: Vec<&str> = files.iter().map(String::as_str).collect();

    // ---- plan + session window ----
    let pos_per_superbatch = BATCHES_PER_SUPERBATCH * BATCH_SIZE;
    let global_end = ((TOTAL_PASSES * corpus_positions() as f64 * FILTER_KEEP_FRAC
        / pos_per_superbatch as f64)
        .round() as usize)
        .max(1);

    let end_superbatch: usize = if let Ok(v) = std::env::var("EREBUS_ESP32_END_SB") {
        let n = v.trim().parse::<usize>().unwrap_or_else(|e| die(format!("EREBUS_ESP32_END_SB not a number: {e}")));
        if start_superbatch > n {
            nothing_to_do(format!("'{NET_ID}': EREBUS_ESP32_END_SB={n} but already at {start_superbatch}."));
        }
        write_session(start_superbatch, n);
        println!("session {start_superbatch}..={n}  (EREBUS_ESP32_END_SB override; global end {global_end})");
        n
    } else if start_superbatch > global_end {
        nothing_to_do(format!(
            "'{NET_ID}' completed its {TOTAL_PASSES}-pass plan ({global_end} superbatches). \
             Raise TOTAL_PASSES and rebuild to train longer."
        ))
    } else if let Some((began, stop)) =
        read_session().filter(|&(b, s)| start_superbatch >= b && start_superbatch <= s)
    {
        let stop = stop.min(global_end);
        println!("session {began}..={stop} resumed at {start_superbatch}  (global end {global_end})");
        stop
    } else {
        let passed: u64 = files.iter().map(|f| count_for(f)).sum();
        let budget = ((PASS_FRACTION_PER_FILE * passed as f64 * FILTER_KEEP_FRAC
            / pos_per_superbatch as f64)
            .round() as usize)
            .clamp(1, MAX_SUPERBATCH);
        let stop = (start_superbatch - 1 + budget).min(global_end);
        write_session(start_superbatch, stop);
        println!(
            "session {start_superbatch}..={stop}  (+{budget} sb from {passed} positions in {} file(s); global end {global_end})",
            files.len()
        );
        stop
    };

    // ---- arch summary ----
    let ft_params = NUM_HALFKA_INPUTS * L0_SIZE + L0_SIZE;
    let l1_params = OUTPUT_BUCKETS * (2 * L0_SIZE * L1_SIZE + L1_SIZE);
    let l2_params = OUTPUT_BUCKETS * (L1_SIZE * L2_SIZE + L2_SIZE);
    let out_params = OUTPUT_BUCKETS * (L2_SIZE + 1);
    // FT is i16; dense weights i8, dense biases f32.
    let net_bytes = 2 * ft_params
        + OUTPUT_BUCKETS * (2 * L0_SIZE * L1_SIZE + L1_SIZE * L2_SIZE + L2_SIZE)
        + 4 * OUTPUT_BUCKETS * (L1_SIZE + L2_SIZE + 1);
    println!("══════════════════════════════════════════════════════════════");
    println!("🧠 arch          : erebus-esp32  ({} [{NUM_HALFKA_INPUTS}] → {L0_SIZE})×2 → {L1_SIZE} → {L2_SIZE} → 1  ×{OUTPUT_BUCKETS} buckets", psqt.shorthand());
    println!("📦 params        : FT {ft_params}  L1 {l1_params}  L2 {l2_params}  out {out_params}");
    println!("💾 quantised.bin : ≈ {:.2} MB ({:.2} MiB)", net_bytes as f64 / 1e6, net_bytes as f64 / (1u64 << 20) as f64);
    println!("🔢 quantisation  : QA={QA} QB={QB} eval_scale={EVAL_SCALE}");
    println!("🗺️  plan          : {TOTAL_PASSES} pass(es) -> global end {global_end} superbatches");
    println!("🏃 this session  : {start_superbatch}..={end_superbatch}  ({BATCHES_PER_SUPERBATCH} × {BATCH_SIZE})");
    println!("📉 lr            : {LR_START} -> {LR_FINAL} cosine over 1..={global_end}");
    println!("⚖️  wdl lambda    : {WDL_START} -> {WDL_END} linear over 1..={global_end}");
    println!("💾 save rate     : every {SAVE_RATE} superbatches -> {OUT_DIR}/");
    println!("📂 data          : {} files, {DATA_THREADS} decode threads, {SHUFFLE_BUFFER_MB} MiB buffer", files.len());
    println!("══════════════════════════════════════════════════════════════");

    // ---- model inputs spec ----
    // Add order: stm, ntm, bucket, target  ->  (((stm, ntm), bucket), target)
    let model_inputs = ModelInputs::default()
        .add_sparse("stm",    (psqt.num_inputs(), 1), psqt.max_active())
        .add_sparse("ntm",    (psqt.num_inputs(), 1), psqt.max_active())
        .add_sparse("bucket", (OUTPUT_BUCKETS, 1), 1)
        .add_dense( "target", (1, 1));

    // ---- model definition ----
    let defn = ModelDefinition::build(
        &model_inputs,
        move |builder, (((stm, ntm), bucket), target)| {
            // ---- Feature transformer ----
            // Shared factoriser: 768 columns broadcast across all king buckets.
            // Merged into l0w at save time; never used by the engine.
            let l0f = builder.new_weights("l0f", (L0_SIZE, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", NUM_HALFKA_INPUTS, L0_SIZE);
            l0.init_with_effective_input_size(32);
            l0.weights = l0.weights + l0f.repeat(inputs::NUM_HALFKA_BUCKETS);

            // ---- Dense layers (one set per output bucket) ----
            let l1    = builder.new_affine("l1",    2 * L0_SIZE, OUTPUT_BUCKETS * L1_SIZE);
            let l2    = builder.new_affine("l2",    L1_SIZE,     OUTPUT_BUCKETS * L2_SIZE);
            let l_out = builder.new_affine("l_out", L2_SIZE,     OUTPUT_BUCKETS);

            // ---- Per-perspective FT ----
            let stm_ft = l0.forward(stm).screlu();
            let ntm_ft = l0.forward(ntm).screlu();
            let acc    = stm_ft.concat(ntm_ft);                       // [2 * L0_SIZE]

            // ---- Subnet ----
            let h1     = l1.forward(acc).select(bucket).screlu();     // [L1_SIZE]
            let h2     = l2.forward(h1).select(bucket).screlu();      // [L2_SIZE]
            let output = l_out.forward(h2).select(bucket);            // [1]

            let loss = output.sigmoid().squared_error(target);
            (Some(loss.reduce_sum_batch()), vec![("output".to_string(), output)])
        },
    );

    // ---- optimiser ----
    let weights = ModelWeights::new(&defn, 12345678);
    let device  = DefaultDevice::new(0).unwrap_or_else(|e| die(format!("GPU init failed: {e:?}")));
    let mut optimiser = Optimiser::<_, AdamW<_>>::new(defn, weights, device, AdamWParams::default())
        .unwrap_or_else(|e| die(format!("optimiser init: {e:?}")));

    let l0_clip = AdamWParams { max_weight: L0_CLIP, min_weight: -L0_CLIP, ..Default::default() };
    optimiser.set_params_for_weight("l0w", l0_clip);
    optimiser.set_params_for_weight("l0f", l0_clip);

    if let Some(dir) = &resume_dir {
        optimiser.load_from_checkpoint(&format!("{dir}/optimiser_state"))
            .unwrap_or_else(|e| die(format!("load checkpoint '{dir}': {e:?}")));
    }

    // ---- save format ----
    // quantised.bin layout, in order:
    //   l0w    i16  [NUM_HALFKA_INPUTS][L0_SIZE]   (factoriser merged; one 512-wide column per feature)
    //   l0b    i16  [L0_SIZE]
    //   l1w    i8   [OUTPUT_BUCKETS*L1_SIZE][2*L0_SIZE]   (transposed: row per output neuron)
    //   l1b    f32  [OUTPUT_BUCKETS*L1_SIZE]
    //   l2w    i8   [OUTPUT_BUCKETS*L2_SIZE][L1_SIZE]
    //   l2b    f32  [OUTPUT_BUCKETS*L2_SIZE]
    //   l_outw i8   [OUTPUT_BUCKETS][L2_SIZE]
    //   l_outb f32  [OUTPUT_BUCKETS]
    let saved_format = vec![
        SavedFormat::id("l0w")
            .transform(|store, weights| {
                let fac = store.get("l0f").values.f32().repeat(inputs::NUM_HALFKA_BUCKETS);
                assert_eq!(weights.len(), fac.len());
                weights.iter().zip(fac).map(|(&a, b)| a + b).collect()
            })
            .round()
            .quantise::<i16>(QA),
        SavedFormat::id("l0b").round().quantise::<i16>(QA),
        SavedFormat::id("l1w").round().quantise::<i8>(QB).transpose(),
        SavedFormat::id("l1b"),
        SavedFormat::id("l2w").round().quantise::<i8>(QB).transpose(),
        SavedFormat::id("l2b"),
        SavedFormat::id("l_outw").round().quantise::<i8>(QB).transpose(),
        SavedFormat::id("l_outb"),
    ];

    // ---- mapper ----
    let psqt_map = psqt.clone();

    let mapper = ModelInputsMapper::build(
        &model_inputs,
        move |pos: &ChessBoard, step, (((stm, ntm), bucket), target)| {
            let mut cnt = 0;
            psqt_map.map_features(pos, |s, n| {
                stm[cnt] = s.try_into().unwrap();
                ntm[cnt] = n.try_into().unwrap();
                cnt += 1;
            });
            if cnt < psqt_map.max_active() {
                stm[cnt] = -1;
                ntm[cnt] = -1;
            }

            bucket[0] = i32::from(output_buckets.bucket(pos));

            let result = f32::from(pos.result) / 2.0;
            let score  = 1.0 / (1.0 + (f32::from(-pos.score) / EVAL_SCALE).exp());
            let lambda = wdl_lambda(step.superbatch(), global_end);
            target[0]  = lambda * result + (1.0 - lambda) * score;
        },
    );

    // ---- training loop ----
    let read_progress = Arc::new(Mutex::new(start_pos));
    let data_loader = ResumableBinpackLoader::new(
        &paths_ref,
        start_pos,
        SHUFFLE_BUFFER_MB,
        DATA_THREADS,
        filter::filter,
        read_progress.clone(),
    );

    let schedule = TrainingSchedule {
        steps: TrainingSteps {
            batch_size: BATCH_SIZE,
            batches_per_superbatch: BATCHES_PER_SUPERBATCH,
            start_superbatch,
            end_superbatch,
        },
        lr_schedule: lr::CosineDecayLR {
            initial_lr:      LR_START,
            final_lr:        LR_FINAL,
            final_superbatch: global_end,
        }
        .boxed(),
        log_rate: 128,
        // Per-weight gradient norm logging (adds backward-pass work); off like bullet's own trainers.
        track_grad_norms: false,
    };

    train(
        &mut optimiser,
        schedule,
        ReadMapLoader::new(data_loader, mapper, DATA_THREADS as u8),
        |_, _, _| {},
        |optimiser, step| {
            let sb = step.superbatch();
            if sb.is_multiple_of(SAVE_RATE) || sb == step.final_superbatch() {
                let name = format!("{NET_ID}-{sb}");
                let path = format!("{OUT_DIR}/{name}");
                std::fs::create_dir_all(&path).ok();
                save_to_checkpoint(optimiser, &saved_format, &path);
                let (idx, offset) = *read_progress.lock().unwrap();
                let pos = format!("{} {offset}\n", basename(&files[idx]));
                if let Err(e) = std::fs::write(format!("{path}/{DATA_POS_FILE}"), pos) {
                    eprintln!("erebus-trainer-esp32: warning: could not write data position: {e}");
                }
                println!("💾 Saved [{name}]");
            }
        },
    )
    .unwrap_or_else(|e| die(format!("training error: {e:?}")));

    // ---- verify completion ----
    let reached = latest_checkpoint().map_or(0, |(_, n)| n);
    if reached < end_superbatch {
        die(format!(
            "session ended early: last checkpoint is superbatch {reached}, expected {end_superbatch}. \
             Check the log for a data-loader panic (e.g. a truncated binpack)."
        ));
    }

    let _ = std::fs::remove_file(session_path());

    if end_superbatch >= global_end {
        println!(
            "🎉 done -- {TOTAL_PASSES}-pass plan complete at superbatch {global_end}.\n\
             net: {OUT_DIR}/{NET_ID}-{global_end}/quantised.bin"
        );
    } else {
        println!("✅ session done at {end_superbatch}/{global_end}. run the next binpack to continue.");
    }
}
