//! `SFNN_halfkahm2_1536_15_32_k3k3`: the `HalfKA_hm2` feature set, a 1536-wide
//! feature transformer, dense layers of 15 (+ 1 shortcut), 32 and 1 outputs,
//! and nine layer stacks picked by the ranks of the two kings.

use attic_state::{Color, Position, Square};

pub const NUM_FEATURES: usize = 73_305;

/// Every legal shogi position has exactly 40 pieces across board and hands
/// (`PIECE_NUMBER_NB`).
pub const MAX_ACTIVE_FEATURES: usize = 40;

pub const HIDDEN_SIZE: usize = 1_536;
pub const HIDDEN1_DIMS: usize = 15;
pub const HIDDEN2_DIMS: usize = 32;
pub const FC_0_HAS_SHORTCUT: bool = true;
pub const LAYER_STACKS: usize = 9;

pub const NNUE_HASH_VALUE: u32 = 0x3C20_3B32;
pub const FT_HASH: u32 = 0x5F13_4AB8;
pub const NET_HASH: u32 = 0x6333_718A;
pub const ARCH_STRING: &str = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm(Friend)[73305->1536x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-15](ClippedReLU[15](AffineTransform[15<-3072](InputSlice[3072(0:3072)]))))){LayerStack=9}";

/// `k*ToIndex` tables from `stack_index_for_nnue`: the own-king rank contributes
/// the coarse third `{0,3,6}`, the enemy-king rank the fine third `{0,1,2}`.
const F_RANK_TO_INDEX: [usize; 9] = [0, 0, 0, 3, 3, 3, 6, 6, 6];
const E_RANK_TO_INDEX: [usize; 9] = [0, 0, 0, 1, 1, 1, 2, 2, 2];

/// Select the layer-stack (bucket) index for `pos`.
///
/// `stack_index_for_nnue`: the own-king rank is taken in the side-to-move's
/// forward frame and the enemy-king rank in the opposite one, then combined
/// through the `k*ToIndex` tables and clamped to `[0, LAYER_STACKS)`.
///
/// A missing king counts as standing on Black's rank 0 before the flip, for
/// either colour, as in YaneuraOu.
pub fn layer_stack_index(pos: &Position) -> usize {
    let stm = pos.side_to_move();
    let king_rank = |color: Color| pos.king_square(color).map_or(0, Square::rank);
    let f_king_rank = king_rank(stm);
    let e_king_rank = king_rank(stm.flip());

    // White flips ranks, so that both colours reason in an own-side-forward
    // frame.
    let flip = |rank: u8| (Square::RANKS - 1 - rank) as usize;
    let f_rank = match stm {
        Color::Black => f_king_rank as usize,
        Color::White => flip(f_king_rank),
    };
    let e_rank = match stm {
        Color::Black => flip(e_king_rank),
        Color::White => e_king_rank as usize,
    };

    (F_RANK_TO_INDEX[f_rank] + E_RANK_TO_INDEX[e_rank]).min(LAYER_STACKS - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::{
        FC_0_INPUT_DIMS, FC_0_OUTPUT_DIMS, FC_0_PADDED_INPUT_DIMS, FC_1_INPUT_DIMS,
        FC_1_OUTPUT_DIMS, FC_1_PADDED_INPUT_DIMS, FC_2_INPUT_DIMS, FC_2_OUTPUT_DIMS,
        FC_2_PADDED_INPUT_DIMS,
    };
    use attic_state::parse_sfen;

    #[test]
    fn hidden_size_matches_sfnnwop1536() {
        assert_eq!(HIDDEN_SIZE, 1536);
    }

    #[test]
    fn num_features_matches_half_ka_hm() {
        assert_eq!(NUM_FEATURES, 5 * 9 * 1629);
    }

    #[test]
    fn layer_stacks_is_nine() {
        assert_eq!(LAYER_STACKS, 9);
    }

    #[test]
    fn fc_0_shapes_match_spec() {
        assert_eq!(FC_0_OUTPUT_DIMS, 16);
        assert_eq!(FC_0_INPUT_DIMS, 1536);
        assert_eq!(FC_0_PADDED_INPUT_DIMS, 1536);
    }

    #[test]
    fn fc_1_shapes_match_spec() {
        assert_eq!(FC_1_OUTPUT_DIMS, 32);
        assert_eq!(FC_1_INPUT_DIMS, 30);
        assert_eq!(FC_1_PADDED_INPUT_DIMS, 32);
    }

    #[test]
    fn fc_2_shapes_match_spec() {
        assert_eq!(FC_2_OUTPUT_DIMS, 1);
        assert_eq!(FC_2_INPUT_DIMS, 32);
        assert_eq!(FC_2_PADDED_INPUT_DIMS, 32);
    }

    /// An SFEN-parsing oracle for the bucket index, sharing no code with
    /// [`layer_stack_index`].
    fn oracle_bucket(sfen: &str) -> usize {
        let mut parts = sfen.split_whitespace();
        let board = parts.next().unwrap();
        let stm = parts.next().unwrap();

        let mut bk = None;
        let mut wk = None;
        for (rank_idx, rank_str) in board.split('/').enumerate() {
            let mut chars = rank_str.chars().peekable();
            while let Some(c) = chars.next() {
                match c {
                    '1'..='9' => {}
                    '+' => {
                        let _ = chars.next();
                    }
                    'K' => bk = Some(rank_idx),
                    'k' => wk = Some(rank_idx),
                    _ => {}
                }
            }
        }
        let bk = bk.unwrap();
        let wk = wk.unwrap();
        let (f_rank, e_rank) = match stm {
            "b" => (bk, 8 - wk),
            "w" => (8 - wk, bk),
            _ => unreachable!(),
        };
        (F_RANK_TO_INDEX[f_rank] + E_RANK_TO_INDEX[e_rank]).min(LAYER_STACKS - 1)
    }

    const BUCKET_FIXTURES: &[(usize, &str)] = &[
        (0, "8K/9/9/9/9/9/9/9/8k b - 1"),
        (1, "8K/9/9/9/9/8k/9/9/9 b - 1"),
        (2, "8K/9/k8/9/9/9/9/9/9 b - 1"),
        (3, "9/9/9/8K/9/9/9/9/8k b - 1"),
        (4, "9/9/9/8K/9/8k/9/9/9 b - 1"),
        (5, "9/9/k8/8K/9/9/9/9/9 b - 1"),
        (6, "9/9/9/9/9/9/8K/9/8k b - 1"),
        (7, "9/9/9/9/9/k8/8K/9/9 b - 1"),
        (8, "9/9/8k/9/9/9/8K/9/9 b - 1"),
    ];

    #[test]
    fn layer_stack_index_matches_oracle_on_each_bucket() {
        for (expected, sfen) in BUCKET_FIXTURES {
            let oracle = oracle_bucket(sfen);
            assert_eq!(oracle, *expected, "oracle disagrees on `{sfen}`");
            let pos = parse_sfen(sfen).unwrap();
            assert_eq!(
                layer_stack_index(&pos),
                *expected,
                "layer_stack_index mismatch on `{sfen}`"
            );
        }
    }

    #[test]
    fn layer_stack_index_white_to_move_mirrors_ranks() {
        let sfen = "8k/9/9/9/9/9/9/9/8K w - 1";
        assert_eq!(oracle_bucket(sfen), 8);
        assert_eq!(layer_stack_index(&parse_sfen(sfen).unwrap()), 8);
    }

    #[test]
    fn layer_stack_index_startpos_is_eight() {
        let startpos = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
        assert_eq!(oracle_bucket(startpos), 8);
        assert_eq!(layer_stack_index(&parse_sfen(startpos).unwrap()), 8);
    }

    #[test]
    fn layer_stack_index_reads_a_missing_king_as_rank_zero() {
        // The kings present stand on their own back ranks, own third 6 and
        // enemy third 2. Rank 0 is the far third for a missing Black king and
        // the back rank for a missing White one.
        for (sfen, want) in [
            ("4k4/9/9/9/9/9/9/9/9 b - 1", 2),
            ("4k4/9/9/9/9/9/9/9/9 w - 1", 6),
            ("9/9/9/9/9/9/9/9/4K4 b - 1", 8),
            ("9/9/9/9/9/9/9/9/4K4 w - 1", 8),
        ] {
            assert_eq!(
                layer_stack_index(&parse_sfen(sfen).unwrap()),
                want,
                "{sfen}"
            );
        }
    }

    #[test]
    fn layer_stack_index_is_always_in_range() {
        for (_, sfen) in BUCKET_FIXTURES {
            let got = layer_stack_index(&parse_sfen(sfen).unwrap());
            assert!(got < LAYER_STACKS);
        }
    }
}
