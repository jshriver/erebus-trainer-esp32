//! Position filter: bullet's standard SF-binpack filter, then piece-count rebalancing and
//! random skipping, ported from bullet's `examples/advanced/filter.rs` (viriformat) to
//! sfbinpack entries.
//!
//! Both extras are off by default (see their constants): measured on this corpus they
//! discarded ~61% of base-filtered positions without improving output-bucket balance.

use std::{
    cell::{Cell, RefCell},
    sync::atomic::{AtomicU64, Ordering},
};

use bullet_lib::value::loader::sfbinpack::{MoveType, PieceType, TrainingDataEntry};
use oorandom::Rand64;

// ========================= CONFIG =========================

/// Skip positions before this ply (opening-book territory, near-duplicates).
pub const MIN_PLY: u16 = 16;

/// Drop positions whose |score| exceeds this (cp).
pub const MAX_SCORE: u16 = 10_000;

/// Reshape the piece-count distribution towards `DESIRED_DISTRIBUTION`.
/// Off: on the relabelled Leela corpus the per-output-bucket shares are already
/// 8-15% after the base filter, and rebalancing (whose 0.5 factor discards at least
/// half of everything) took data away from the rarest buckets (2-5 and 30-32 pieces).
pub const PIECE_COUNT_REBALANCE: bool = false;

/// Drop this fraction of the remaining positions at random, to decorrelate positions
/// from the same game.  0.0 turns it off.  Off: the 4 GiB shuffle buffer (~67M
/// positions) already mixes games well.
pub const RANDOM_SKIP_PROB: f64 = 0.0;

/// Target share of positions per piece count (index = pieces on board, 0..=32).
/// Same curve as bullet's advanced example: a bell centred on 16 pieces.
#[rustfmt::skip]
pub const DESIRED_DISTRIBUTION: [f64; 33] = [
    0.018411966423, 0.020641545085, 0.022727271053,
    0.024669162740, 0.026467201733, 0.028121406444,
    0.029631758462, 0.030998276198, 0.032220941240,
    0.033299772000, 0.034234750067, 0.035025893853,
    0.035673184944, 0.036176641754, 0.036536245870,
    0.036752015705, 0.036823932846, 0.036752015705,
    0.036536245870, 0.036176641754, 0.035673184944,
    0.035025893853, 0.034234750067, 0.033299772000,
    0.032220941240, 0.030998276198, 0.029631758462,
    0.028121406444, 0.026467201733, 0.024669162740,
    0.022727271053, 0.020641545085, 0.018411966423,
];

// ==========================================================

/// bullet's SF-binpack filter (examples/simple.rs): quiet, not in check, sane score.
pub fn base_filter(entry: &TrainingDataEntry) -> bool {
    entry.ply >= MIN_PLY
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= MAX_SCORE
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

thread_local! {
    // Piece-count frequencies of positions that passed `base_filter`, per thread.  The
    // loader recreates its decode threads for every shuffle buffer (millions of
    // positions each), so these restart there; the estimate settles within a few
    // thousand positions.
    static PIECE_COUNT_STATS: RefCell<[u64; 33]> = const { RefCell::new([0; 33]) };
    static PIECE_COUNT_TOTAL: Cell<u64> = const { Cell::new(0) };
    static RNG: RefCell<Rand64> = RefCell::new(Rand64::new(thread_seed()));
}

fn thread_seed() -> u128 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    nanos ^ (u128::from(COUNTER.fetch_add(1, Ordering::Relaxed)) << 64)
}

fn random_f64() -> f64 {
    RNG.with_borrow_mut(Rand64::rand_float)
}

/// Keep probability for a position with `pc` pieces: 0.5 × desired / observed share,
/// so over-represented counts are thinned and rare ones are kept whenever possible.
fn piece_count_acceptance(pc: usize) -> f64 {
    let count = PIECE_COUNT_STATS.with_borrow_mut(|stats| {
        stats[pc] += 1;
        stats[pc]
    });
    let total = PIECE_COUNT_TOTAL.with(|t| {
        let total = t.get() + 1;
        t.set(total);
        total
    });
    let frequency = count as f64 / total as f64;
    (0.5 * DESIRED_DISTRIBUTION[pc] / frequency).clamp(0.0, 1.0)
}

/// The filter the trainer uses.
pub fn filter(entry: &TrainingDataEntry) -> bool {
    if !base_filter(entry) {
        return false;
    }
    if RANDOM_SKIP_PROB > 0.0 && random_f64() < RANDOM_SKIP_PROB {
        return false;
    }
    if PIECE_COUNT_REBALANCE {
        let pc = entry.pos.occupied().count() as usize;
        return random_f64() < piece_count_acceptance(pc);
    }
    true
}
