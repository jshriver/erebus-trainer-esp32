//! Input features for the erebus-esp32 NNUE architecture.
//!
//! HalfKAv2_hm with 16 king buckets: 768 × 16 = 12 288 inputs per perspective.

use bullet_lib::game::inputs::{ChessBucketsMirrored, SparseInputType, get_num_buckets};

/// King-square → bucket for the a-d half of the board (e-h is mirrored onto it).
/// Row-major from rank 1 (a1 b1 c1 d1) to rank 8.  16 buckets:
///   - ranks 1-2: one bucket per square (where the king spends most games)
///   - ranks 3-4: one bucket per file
///   - ranks 5-8: one bucket per file
///
/// MUST match the engine's bucket table.
#[rustfmt::skip]
pub const HALFKA_BUCKET_LAYOUT: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  9, 10, 11,
     8,  9, 10, 11,
    12, 13, 14, 15,
    12, 13, 14, 15,
    12, 13, 14, 15,
    12, 13, 14, 15,
];
pub const NUM_HALFKA_BUCKETS: usize = get_num_buckets(&HALFKA_BUCKET_LAYOUT);
const _: () = assert!(NUM_HALFKA_BUCKETS == 16);

#[derive(Clone)]
pub struct HalfKAv2Hm(ChessBucketsMirrored);

impl HalfKAv2Hm {
    pub fn new() -> Self {
        Self(ChessBucketsMirrored::new(HALFKA_BUCKET_LAYOUT))
    }
}

impl SparseInputType for HalfKAv2Hm {
    type RequiredDataType = <ChessBucketsMirrored as SparseInputType>::RequiredDataType;

    fn num_inputs(&self) -> usize { self.0.num_inputs() }
    fn max_active(&self) -> usize { self.0.max_active() }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, f: F) {
        self.0.map_features(pos, f);
    }

    fn shorthand(&self) -> String { format!("768x{}hm", NUM_HALFKA_BUCKETS) }
    fn description(&self) -> String {
        format!("HalfKAv2_hm: 768 features × {NUM_HALFKA_BUCKETS} king-position buckets, horizontally mirrored")
    }
}
