# erebus-trainer-esp32

NNUE trainer for the Erebus chess engine's ESP32 network, built on the [bullet](https://github.com/jw1912/bullet) training framework. The net is sized to fit in under 15 MB of flash.

## Network Architecture

**Inputs per perspective: 12,288** (HalfKAv2_hm: 768 features × 16 horizontally-mirrored king buckets)

King buckets (a–d files, e–h mirrored): ranks 1–2 one bucket per square (8), ranks 3–4 one per file (4), ranks 5–8 one per file (4). See `HALFKA_BUCKET_LAYOUT` in [`src/inputs.rs`](src/inputs.rs). The engine must use the same table.

**Network topology:** `(768x16hm -> 512)x2 -> 32 -> 32 -> 1`, 8 output buckets

```
[12,288 sparse inputs] × 2 perspectives
        ↓ sparse linear (shared weights) → SCReLU
   [512] STM   [512] NTM
        ↓ concat
      [1024]
        ↓ L1 dense (32)  → SCReLU     ┐
        ↓ L2 dense (32)  → SCReLU     ├ one weight set per material-count bucket (8)
        ↓ output linear → [1]         ┘
```

A shared 768-wide factoriser weight is broadcast across all king buckets in the feature transformer and merged into the saved weights at checkpoint time.

### quantised.bin size

| Tensor | Type | Shape | Bytes |
|---|---|---|---|
| `l0w` | i16 | 12,288 × 512 | 12,582,912 |
| `l0b` | i16 | 512 | 1,024 |
| `l1w` | i8 | 8×32 × 1024 | 262,144 |
| `l1b` | f32 | 8×32 | 1,024 |
| `l2w` | i8 | 8×32 × 32 | 8,192 |
| `l2b` | f32 | 8×32 | 1,024 |
| `l_outw` | i8 | 8 × 32 | 256 |
| `l_outb` | f32 | 8 | 32 |
| **Total** | | | **≈ 12.86 MB (12.26 MiB)** |

## Requirements

- Rust 1.87+
- CUDA toolkit (for GPU training)

## Building

```bash
# GPU build (required for training)
cargo build --release --features cuda

# Syntax check without GPU
cargo check --no-default-features
```

## Running

```bash
./target/release/erebus-trainer-esp32 <PATH>...
```

Each `PATH` is a `.binpack` file or a directory. Directories are scanned for `*.binpack` files sorted by name. Multiple paths are accepted.

```bash
# single file
./target/release/erebus-trainer-esp32 /data/jan2024.binpack

# whole directory
./target/release/erebus-trainer-esp32 /data/binpacks/

# mix of files and directories
./target/release/erebus-trainer-esp32 /data/extra.binpack /data/binpacks/
```

## Configuration

All hyper-parameters are compile-time constants in the `CONFIG` block at the top of [`src/main.rs`](src/main.rs). Recompile after any changes.

| Constant | Default | Description |
|---|---|---|
| `L0_SIZE` | 512 | Accumulator width per perspective |
| `L1_SIZE` | 32 | First dense hidden layer width |
| `L2_SIZE` | 32 | Second dense hidden layer width |
| `OUTPUT_BUCKETS` | 8 | Material-count output buckets |
| `QA` | 255 | Feature transformer quantisation scale (saved as i16) |
| `QB` | 64 | Dense layer quantisation scale (saved as i8) |
| `TOTAL_PASSES` | 0.97864 | Fraction of the filtered corpus to train on (1195 superbatches = all 41 files of `train-order.txt`, each position once) |
| `BATCH_SIZE` | 16,384 | Positions per batch |
| `BATCHES_PER_SUPERBATCH` | 6,104 | Batches per superbatch (~100M positions) |
| `SAVE_RATE` | 2 | Checkpoint every N superbatches (and always at the end of a session) |
| `LR_START` / `LR_FINAL` | 1e-3 / 2.5e-6 | Cosine LR schedule bounds |
| `WDL_START` / `WDL_END` | 0.2 / 0.6 | Linear WDL blend across the full plan |
| `FILTER_KEEP_FRAC` | 0.558 | Share of raw positions the filter keeps; sizes the plan (measure with `--measure-filter`) |
| `DATA_THREADS` | 4 | Parallel data loading threads |

## Position filter

[`src/filter.rs`](src/filter.rs) applies bullet's standard binpack filter: ply ≥ 16, not in check, |score| ≤ 10000, and a quiet non-special move. It also has optional piece-count rebalancing and random skipping (ported from bullet's `examples/advanced/filter.rs`), both **off**. Measured on this corpus, they discarded about 61% of the positions that pass the base filter, without improving the balance across output buckets.

To measure how much a binpack keeps (no GPU needed, a `--no-default-features` build works):

```bash
cargo build --release --no-default-features
./target/release/erebus-trainer-esp32 --measure-filter /data/file.binpack [max_positions]
```

It prints the piece-count distribution before and after, plus a suggested `FILTER_KEEP_FRAC`.

## Position counts

`POSITION_COUNTS` in `src/main.rs` maps each binpack filename (basename only) to its raw position count. This drives the global training plan and per-session budgets. Alternatively, place a `<file>.binpack.count` sidecar file (containing just the integer) next to each binpack.

To cap a session manually:

```bash
EREBUS_ESP32_END_SB=200 ./target/release/erebus-trainer-esp32 /data/binpacks/
```

## Resume

Training resumes automatically from the latest checkpoint found in `checkpoints/`. A `.session` file tracks the active session window and is cleaned up on normal completion.

Each checkpoint also records the data loader's position (`data_pos`: binpack name + byte offset). On resume, if that binpack is among the paths passed, reading continues from that offset instead of restarting the file. The saved offset marks the end of the last shuffle buffer that was fully trained, so a resume never skips data; it re-reads at most one shuffle buffer (~67M positions at the default 4096 MiB). Checkpoints without `data_pos`, or a binpack that isn't passed this run, read from the start as before.

## Checkpoints

Saved to `checkpoints/erebus-esp32-<N>/`:

| File | Contents |
|---|---|
| `quantised.bin` | Quantised network ready for the engine |
| `raw.bin` | Full-precision weights |
| `optimiser_state/` | Adam optimiser state for seamless resume |
| `data_pos` | Data loader position for resume |
