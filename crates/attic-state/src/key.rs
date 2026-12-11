//! Zobrist position hashing for [`crate::position::Position`].
//!
//! `key = board_key ^ hand_key` (the reference's `board_key` / `hand_key`
//! members). `hand_key` accumulates by **addition** of a per-`(color, kind)`
//! step ([`hand_step`]) once per held copy, not by XOR, so hand counts compose
//! arithmetically.
//!
//! The concrete 64-bit constants **must** equal the reference's, not merely
//! share its structure: the pawn history and the four correction histories are
//! hash tables indexed by `pawn_key`/`non_pawn_key`/`minor_piece_key` masked to
//! a handful of low bits, so a privately generated table aliases differently
//! and diverges the search on the first collision that flips a quiet's
//! ordering. The tables are reproduced bit-for-bit from `Position::init`: the
//! same `xorshift64*` PRNG (seed `20151225`), the same `set_rand` (four draws,
//! keep the first shifted left by one — `SET_HASH` for the 64-bit key config),
//! and the same draw order (`psq[pc][sq]` over `Piece() × SQ`, then
//! `hand[c][pr]`).
//!
//! Bit zero of every drawn term is clear, and the side-to-move term is the
//! constant `1`, so bit zero of `board_key` — and of `key`, since adding hand
//! steps whose bit zero is clear never carries into it — is the side to move
//! (`1` for White). The transposition table partitions its clusters by that
//! bit, and the partial-key accessors on
//! [`crate::position::Position`] fold the same bit in.

use crate::color::Color;
use crate::piece::{Piece, PieceKind};
use crate::square::Square;

/// Distinct piece codes: `promoted(2) × color(2) × kind(8)`. A promoted King or
/// Gold is never realised on a board but keeps a slot, so that [`piece_code`]
/// stays a branch-free index computation.
const PIECE_CODES: usize = 2 * Color::COUNT * PieceKind::COUNT;

/// The reference Zobrist PRNG seed.
const REF_SEED: u64 = 20151225;

/// The `xorshift64*` output multiplier.
const REF_MULT: u64 = 2685821657736338717;

/// One `PRNG::rand64()` step. Returns `(next_state, value)`; the next draw
/// consumes `next_state`, **not** `value`.
const fn rand64(s: u64) -> (u64, u64) {
    let mut x = s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    (x, x.wrapping_mul(REF_MULT))
}

/// The reference `set_rand`: draw four words and keep the first, shifted left
/// by one so that bit zero stays free for the side to move. `SET_HASH` for the
/// 64-bit key config discards the other three, but all four still advance the
/// stream.
const fn set_rand(s: u64) -> (u64, u64) {
    let (s, v) = rand64(s);
    let (s, _) = rand64(s);
    let (s, _) = rand64(s);
    let (s, _) = rand64(s);
    (s, v << 1)
}

/// Map a reference `Piece` code to this port's [`piece_code`] slot, or `None`
/// for a code never realised on a board — the unnamed `16` gap between
/// `B_GOLDS` and `W_PAWN`, and the `GOLDS` meta pieces. `None` codes are still
/// *drawn*, to keep the PRNG stream aligned, but not stored.
const fn ref_code_to_slot(pc: usize) -> Option<usize> {
    if pc == 16 {
        return None;
    }
    let (color, local) = if pc <= 15 { (0, pc) } else { (1, pc - 16) };
    if local == 15 {
        return None; // B_GOLDS / W_GOLDS.
    }
    let (promo, ref_pt) = if local <= 8 {
        (0, local)
    } else {
        (1, local - 8)
    };
    let kind = match ref_kind_to_index(ref_pt) {
        Some(k) => k,
        None => return None,
    };
    Some((promo * Color::COUNT + color) * PieceKind::COUNT + kind)
}

/// Reference `PieceType` (`1..=8`) → this port's [`PieceKind::index`]. The
/// reference order (`PAWN, LANCE, KNIGHT, SILVER, BISHOP, ROOK, GOLD, KING`)
/// differs from [`PieceKind`]'s, where `Gold` precedes `Bishop`.
const fn ref_kind_to_index(ref_pt: usize) -> Option<usize> {
    match ref_pt {
        1 => Some(0), // PAWN
        2 => Some(1), // LANCE
        3 => Some(2), // KNIGHT
        4 => Some(3), // SILVER
        5 => Some(5), // BISHOP
        6 => Some(6), // ROOK
        7 => Some(4), // GOLD
        8 => Some(7), // KING
        _ => None,
    }
}

/// All Zobrist tables, generated once at compile time.
struct Zobrist {
    /// Per-`(piece code, square)` term, XORed into `board_key`. The partial keys
    /// (`pawn_key` / `minor_piece_key` / `non_pawn_key`) reuse this same table.
    psq: [[u64; Square::COUNT]; PIECE_CODES],
    /// Per-`(color, hand-kind)` step, added to `hand_key` once per held copy.
    /// Indexed by [`PieceKind::index`]; the King slot is present but unused.
    hand: [[u64; PieceKind::COUNT]; Color::COUNT],
}

/// Side-to-move term, XORed into `board_key` while White is to move. It is
/// exactly bit zero, the bit no other term sets.
const SIDE: u64 = 1;

const fn build() -> Zobrist {
    let mut psq = [[0u64; Square::COUNT]; PIECE_CODES];
    let mut hand = [[0u64; PieceKind::COUNT]; Color::COUNT];

    // `Zobrist::zero` and `Zobrist::side` are set from literals (`SET_HASH`,
    // no draw), so the first live draw is `psq[1][0]`.
    let mut s = REF_SEED;

    // `pc` runs `1..=31`; every non-zero code consumes four words per square
    // even when it never lands on a board, so the stream stays aligned with the
    // reference.
    let mut pc = 1;
    while pc <= 31 {
        let mut sq = 0;
        while sq < Square::COUNT {
            let r = set_rand(s);
            s = r.0;
            if let Some(slot) = ref_code_to_slot(pc) {
                psq[slot][sq] = r.1;
            }
            sq += 1;
        }
        pc += 1;
    }

    // `PIECE_HAND_NB == KING == 8`, so `pr` runs `1..=7`; no king in hand.
    let mut c = 0;
    while c < Color::COUNT {
        let mut pr = 1;
        while pr <= 7 {
            let r = set_rand(s);
            s = r.0;
            if let Some(kind) = ref_kind_to_index(pr) {
                hand[c][kind] = r.1;
            }
            pr += 1;
        }
        c += 1;
    }

    Zobrist { psq, hand }
}

static ZOBRIST: Zobrist = build();

/// Encode a piece into its Zobrist table index (`0..PIECE_CODES`).
const fn piece_code(piece: Piece) -> usize {
    let promo = if piece.promoted { 1 } else { 0 };
    (promo * Color::COUNT + piece.color.index()) * PieceKind::COUNT + piece.kind.index()
}

/// `board_key` term for `piece` sitting on `sq`. XOR to place, XOR again to
/// remove.
pub(crate) fn psq(piece: Piece, sq: Square) -> u64 {
    ZOBRIST.psq[piece_code(piece)][sq.index() as usize]
}

/// `hand_key` step for one held `kind` of color `color`. Add once per copy
/// gained, subtract once per copy lost.
pub(crate) fn hand_step(color: Color, kind: PieceKind) -> u64 {
    ZOBRIST.hand[color.index()][kind.index()]
}

/// Side-to-move term, XORed into `board_key` while White is to move.
pub(crate) const fn side() -> u64 {
    SIDE
}

/// The side-to-move bit for `color`: the value bit zero of every key takes
/// with `color` to move.
pub(crate) const fn side_bit(color: Color) -> u64 {
    color.index() as u64
}

/// Whether `piece` is a *minor piece* for the `minor_piece_key`: lance, knight,
/// silver, gold, or a promoted pawn/lance/knight/silver. Mirrors the reference
/// `minor_piece_table`: bishop, rook, horse, dragon, king and pawn are **not**
/// minor.
pub(crate) fn is_minor_piece(piece: Piece) -> bool {
    if piece.promoted {
        matches!(
            piece.kind,
            PieceKind::Pawn | PieceKind::Lance | PieceKind::Knight | PieceKind::Silver
        )
    } else {
        matches!(
            piece.kind,
            PieceKind::Lance | PieceKind::Knight | PieceKind::Silver | PieceKind::Gold
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The four never-realised promoted-Gold / promoted-King codes (`20`, `23`,
    /// `28`, `31`) stay zero: the reference never draws them.
    #[test]
    fn all_reachable_table_entries_are_nonzero() {
        const KINDS: [PieceKind; 8] = [
            PieceKind::Pawn,
            PieceKind::Lance,
            PieceKind::Knight,
            PieceKind::Silver,
            PieceKind::Gold,
            PieceKind::Bishop,
            PieceKind::Rook,
            PieceKind::King,
        ];
        for color in [Color::Black, Color::White] {
            for kind in KINDS {
                let mut pieces = vec![Piece::new(kind, color)];
                if let Some(p) = Piece::promoted(kind, color) {
                    pieces.push(p);
                }
                for piece in pieces {
                    let code = piece_code(piece);
                    for (s, &step) in ZOBRIST.psq[code].iter().enumerate() {
                        assert_ne!(step, 0, "psq[{code}][{s}] ({piece:?}) is zero");
                    }
                }
                if kind != PieceKind::King {
                    assert_ne!(
                        ZOBRIST.hand[color.index()][kind.index()],
                        0,
                        "hand[{}][{}] ({kind:?}) is zero",
                        color.index(),
                        kind.index()
                    );
                }
            }
        }
    }

    /// Bit zero of every drawn term is clear, which keeps it free for the side
    /// to move under both XOR and the additive hand steps.
    #[test]
    fn drawn_terms_leave_bit_zero_clear() {
        for row in ZOBRIST.psq.iter() {
            for &term in row.iter() {
                assert_eq!(term & 1, 0);
            }
        }
        for row in ZOBRIST.hand.iter() {
            for &step in row.iter() {
                assert_eq!(step & 1, 0);
            }
        }
        assert_eq!(side(), 1);
        assert_eq!(side_bit(Color::Black), 0);
        assert_eq!(side_bit(Color::White), side());
    }

    #[test]
    fn is_minor_piece_matches_reference_table() {
        use Color::Black;
        assert!(!is_minor_piece(Piece::new(PieceKind::Pawn, Black)));
        assert!(is_minor_piece(Piece::new(PieceKind::Lance, Black)));
        assert!(is_minor_piece(Piece::new(PieceKind::Knight, Black)));
        assert!(is_minor_piece(Piece::new(PieceKind::Silver, Black)));
        assert!(is_minor_piece(Piece::new(PieceKind::Gold, Black)));
        assert!(!is_minor_piece(Piece::new(PieceKind::Bishop, Black)));
        assert!(!is_minor_piece(Piece::new(PieceKind::Rook, Black)));
        assert!(!is_minor_piece(Piece::new(PieceKind::King, Black)));
        for kind in [
            PieceKind::Pawn,
            PieceKind::Lance,
            PieceKind::Knight,
            PieceKind::Silver,
        ] {
            assert!(is_minor_piece(Piece::promoted(kind, Black).unwrap()));
        }
        assert!(!is_minor_piece(
            Piece::promoted(PieceKind::Bishop, Black).unwrap()
        ));
        assert!(!is_minor_piece(
            Piece::promoted(PieceKind::Rook, Black).unwrap()
        ));
    }

    #[test]
    fn piece_code_is_a_bijection_over_realised_pieces() {
        let mut seen = std::collections::HashSet::new();
        for promoted in [false, true] {
            for color in [Color::Black, Color::White] {
                for kind in [
                    PieceKind::Pawn,
                    PieceKind::Lance,
                    PieceKind::Knight,
                    PieceKind::Silver,
                    PieceKind::Gold,
                    PieceKind::Bishop,
                    PieceKind::Rook,
                    PieceKind::King,
                ] {
                    let piece = Piece {
                        kind,
                        color,
                        promoted,
                    };
                    let code = piece_code(piece);
                    assert!(code < PIECE_CODES);
                    assert!(seen.insert(code), "duplicate code {code} for {piece:?}");
                }
            }
        }
        assert_eq!(seen.len(), PIECE_CODES);
    }

    #[test]
    fn distinct_pieces_have_distinct_psq_on_same_square() {
        let sq = Square::new(4, 4).unwrap();
        let a = psq(Piece::new(PieceKind::Pawn, Color::Black), sq);
        let b = psq(Piece::new(PieceKind::Pawn, Color::White), sq);
        let c = psq(Piece::new(PieceKind::Rook, Color::Black), sq);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);
    }
}
