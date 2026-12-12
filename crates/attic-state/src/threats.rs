//! The squares the side **not** to move attacks, split by the kind of attacker.
//!
//! The search reads these maps to tell whether a capture lands on a defended
//! square and whether a quiet move leaves or enters a square a cheaper enemy
//! piece attacks. The side to move's own king is taken off the board for the
//! sliding attacks, so a square behind it on an enemy line counts as attacked.

use crate::bitboard::{
    Bitboard, bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, king_attacks,
    knight_attacks, lance_attacks, pawn_attacks, rook_attacks, silver_attacks,
};
use crate::board::{PATTERN_COUNT, pat, pattern_of};
use crate::piece::Piece;
use crate::position::Position;
use crate::see::piece_value;
use crate::square::Square;

/// The enemy attack maps of one position, one per attack pattern (gold and the
/// four promoted minors share one), plus their union.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Threats {
    by_pattern: [Bitboard; PATTERN_COUNT],
    all: Bitboard,
}

impl Threats {
    /// The maps of `pos`, for the side not to move.
    pub fn of(pos: &Position) -> Self {
        let board = pos.board();
        let us = pos.side_to_move();
        let them = us.flip();
        let occ = board.occupied() & !board.pieces_pattern(us, pat::KING);
        #[inline(always)]
        fn union_of(pieces: Bitboard, attacks: impl Fn(Square) -> Bitboard) -> Bitboard {
            let mut m = Bitboard::EMPTY;
            for sq in pieces.squares() {
                m |= attacks(sq);
            }
            m
        }
        let pieces = |pattern| board.pieces_pattern(them, pattern);
        let mut by_pattern = [Bitboard::EMPTY; PATTERN_COUNT];
        by_pattern[pat::PAWN] = union_of(pieces(pat::PAWN), |sq| pawn_attacks(them, sq));
        by_pattern[pat::LANCE] = union_of(pieces(pat::LANCE), |sq| lance_attacks(them, sq, occ));
        by_pattern[pat::KNIGHT] = union_of(pieces(pat::KNIGHT), |sq| knight_attacks(them, sq));
        by_pattern[pat::SILVER] = union_of(pieces(pat::SILVER), |sq| silver_attacks(them, sq));
        by_pattern[pat::GOLD] = union_of(pieces(pat::GOLD), |sq| gold_attacks(them, sq));
        by_pattern[pat::BISHOP] = union_of(pieces(pat::BISHOP), |sq| bishop_attacks(sq, occ));
        by_pattern[pat::ROOK] = union_of(pieces(pat::ROOK), |sq| rook_attacks(sq, occ));
        by_pattern[pat::HORSE] = union_of(pieces(pat::HORSE), |sq| horse_attacks(sq, occ));
        by_pattern[pat::DRAGON] = union_of(pieces(pat::DRAGON), |sq| dragon_attacks(sq, occ));
        by_pattern[pat::KING] = union_of(pieces(pat::KING), |sq| king_attacks(them, sq));
        let mut all = Bitboard::EMPTY;
        for m in by_pattern {
            all |= m;
        }
        Threats { by_pattern, all }
    }

    /// Every square the side not to move attacks.
    pub fn all(&self) -> Bitboard {
        self.all
    }

    /// Whether the side not to move attacks `sq`.
    pub fn attacks(&self, sq: Square) -> bool {
        self.all.test(sq)
    }

    /// The squares attacked by enemy pieces of the given attack pattern.
    fn pattern(&self, pattern: usize) -> Bitboard {
        self.by_pattern[pattern]
    }

    /// For each attack pattern, the squares attacked by an enemy piece worth
    /// strictly less than a piece of that pattern. The king's entry is empty.
    pub fn by_lesser(&self) -> LesserThreats {
        // Patterns in ascending piece value. Gold and the promoted minors are
        // worth the same, and a horse is worth less than a rook.
        const ORDER: [usize; 9] = [
            pat::PAWN,
            pat::LANCE,
            pat::KNIGHT,
            pat::SILVER,
            pat::GOLD,
            pat::BISHOP,
            pat::HORSE,
            pat::ROOK,
            pat::DRAGON,
        ];
        let mut lesser = [Bitboard::EMPTY; PATTERN_COUNT];
        let mut below = Bitboard::EMPTY;
        for pattern in ORDER {
            lesser[pattern] = below;
            below |= self.pattern(pattern);
        }
        LesserThreats { lesser }
    }
}

/// Enemy attacks by cheaper pieces, per attack pattern: see
/// [`Threats::by_lesser`].
#[derive(Debug, Clone, Copy)]
pub struct LesserThreats {
    lesser: [Bitboard; PATTERN_COUNT],
}

impl LesserThreats {
    /// Whether an enemy piece worth less than `piece` attacks `sq`.
    pub fn threatens(&self, piece: Piece, sq: Square) -> bool {
        self.lesser[pattern_of(piece)].test(sq)
    }

    /// The quiet-ordering term for a move of `before` from `from` (or a drop,
    /// with `from` `None`) that puts `after` on `to`: the piece value times 20
    /// for leaving a square a cheaper piece attacks, and minus that for
    /// entering one. A promotion tests the square it leaves against the
    /// unpromoted piece and the square it enters against the promoted one.
    pub fn quiet_bonus(&self, before: Option<(Piece, Square)>, after: Piece, to: Square) -> i32 {
        let leaves = before.is_some_and(|(p, from)| self.threatens(p, from));
        let enters = self.threatens(after, to);
        piece_value(after) * 20 * (leaves as i32 - enters as i32)
    }
}

/// Lazily computed [`Threats`] of one search node: the maps are built the
/// first time a caller needs them and reused for the rest of the node.
#[derive(Debug, Clone, Copy, Default)]
pub struct LazyThreats {
    threats: Option<Threats>,
}

impl LazyThreats {
    /// An empty cache.
    pub const fn new() -> Self {
        LazyThreats { threats: None }
    }

    /// The maps of `pos`, computed on the first call. Every call must pass the
    /// same position.
    #[inline]
    pub fn get(&mut self, pos: &Position) -> &Threats {
        self.threats.get_or_insert_with(|| Threats::of(pos))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Color;
    use crate::movegen::is_attacked_by;
    use crate::piece::PieceKind;
    use crate::sfen::parse_sfen;
    use crate::square::Square;

    fn all_squares() -> impl Iterator<Item = Square> {
        (0..81u8).map(|i| Square::from_index(i).unwrap())
    }

    /// The union map agrees with a direct attack test on every square, the
    /// side to move's king taken off the board.
    #[test]
    fn union_matches_attack_test_with_own_king_removed() {
        for sfen in [
            crate::sfen::STARTPOS_SFEN,
            "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
            "4k4/9/9/9/4r4/9/9/9/4K4 b - 1",
            "8l/9/9/9/9/9/9/9/k1K6 w - 1",
        ] {
            let pos = parse_sfen(sfen).unwrap();
            let t = Threats::of(&pos);
            let us = pos.side_to_move();
            let mut board = *pos.board();
            if let Some(k) = pos.king_square(us) {
                board.set(k, None);
            }
            for sq in all_squares() {
                assert_eq!(
                    t.attacks(sq),
                    is_attacked_by(&board, sq, us.flip()),
                    "{sfen} {sq:?}"
                );
            }
        }
    }

    /// A rook checking along a file attacks the square behind the king too.
    #[test]
    fn slider_sees_through_the_side_to_moves_king() {
        let pos = parse_sfen("4k4/9/9/9/4r4/9/9/9/4K4 b - 1").unwrap();
        let t = Threats::of(&pos);
        let behind = Square::new(4, 8).unwrap();
        assert_eq!(pos.king_square(Color::Black), Some(behind));
        assert!(t.attacks(behind));
        let pos = parse_sfen("4k4/9/9/9/4r4/9/9/4K4/9 b - 1").unwrap();
        assert!(Threats::of(&pos).attacks(Square::new(4, 8).unwrap()));
    }

    /// A position without the side to move's king still yields the maps.
    #[test]
    fn missing_king_of_the_side_to_move() {
        let pos = parse_sfen("4k4/9/9/9/9/9/9/9/9 b - 1").unwrap();
        let t = Threats::of(&pos);
        assert!(t.attacks(Square::new(4, 1).unwrap()));
        assert_eq!(t.all().squares().count(), 5);
    }

    /// The lesser maps stack up in piece value: a pawn's attack threatens
    /// everything above it, a gold's attack threatens a bishop but not a
    /// silver, and nothing threatens a pawn or a king.
    #[test]
    fn lesser_maps_follow_piece_value() {
        // White pawn on 5e attacks 5f; white gold on 1e attacks 1f, 2f, 1d...
        let pos = parse_sfen("4k4/9/9/9/4p3g/9/9/9/4K4 b - 1").unwrap();
        let l = Threats::of(&pos).by_lesser();
        let pawn_sq = Square::new(4, 5).unwrap();
        let gold_sq = Square::new(0, 5).unwrap();
        let p = |k: PieceKind, promoted: bool| Piece {
            kind: k,
            promoted,
            color: Color::Black,
        };
        assert!(!l.threatens(p(PieceKind::Pawn, false), pawn_sq));
        assert!(l.threatens(p(PieceKind::Lance, false), pawn_sq));
        assert!(l.threatens(p(PieceKind::Rook, true), pawn_sq));
        assert!(!l.threatens(p(PieceKind::King, false), pawn_sq));
        assert!(!l.threatens(p(PieceKind::Silver, false), gold_sq));
        assert!(!l.threatens(p(PieceKind::Gold, false), gold_sq));
        assert!(!l.threatens(p(PieceKind::Pawn, true), gold_sq));
        assert!(l.threatens(p(PieceKind::Bishop, false), gold_sq));
        assert!(l.threatens(p(PieceKind::Bishop, true), gold_sq));
    }

    /// Leaving a threatened square earns the bonus, entering one costs it, and
    /// a drop only pays for where it lands.
    #[test]
    fn quiet_bonus_signs() {
        let pos = parse_sfen("4k4/9/9/9/4p4/9/9/9/4K4 b - 1").unwrap();
        let l = Threats::of(&pos).by_lesser();
        let silver = Piece {
            kind: PieceKind::Silver,
            promoted: false,
            color: Color::Black,
        };
        let attacked = Square::new(4, 5).unwrap();
        let safe = Square::new(2, 7).unwrap();
        let v = piece_value(silver) * 20;
        assert_eq!(l.quiet_bonus(Some((silver, attacked)), silver, safe), v);
        assert_eq!(l.quiet_bonus(Some((silver, safe)), silver, attacked), -v);
        assert_eq!(l.quiet_bonus(Some((silver, attacked)), silver, attacked), 0);
        assert_eq!(l.quiet_bonus(None, silver, attacked), -v);
        assert_eq!(l.quiet_bonus(None, silver, safe), 0);
    }

    #[test]
    fn lazy_cache_computes_once_and_matches() {
        let pos = Position::startpos();
        let mut lazy = LazyThreats::new();
        let a = *lazy.get(&pos);
        assert_eq!(a, Threats::of(&pos));
        assert_eq!(*lazy.get(&pos), a);
    }
}
