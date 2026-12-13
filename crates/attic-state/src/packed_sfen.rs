//! PackedSfen — the 256-bit (32-byte) Huffman position encoding, ported
//! bit-for-bit from `SfenPacker::pack`.
//!
//! The `.ybb` opening-book index keys positions by this exact encoding, so any
//! single-bit divergence from the reference writer makes the index binary
//! search miss.
//!
//! Bits are packed least-significant-first within each byte, bytes ascending:
//! stream bit 0 is bit 0 (LSB) of `data[0]`. The trailing "piece box" pass —
//! every piece neither on the board nor in a hand — pads the stream so that any
//! position within the standard piece complement and with both kings lands on
//! exactly 256 bits. A position with one king or none (a mate problem, say)
//! runs one bit longer per missing king, and the reference folds those bits
//! into the king fields to keep 32 bytes.

use crate::color::Color;
use crate::piece::{Piece, PieceKind};
use crate::position::Position;
use crate::square::Square;

/// Length in bytes of a [`PackedSfen`].
pub const PACKED_SFEN_LEN: usize = 32;

/// A shogi position packed into 32 bytes, identical to YaneuraOu's `PackedSfen`.
///
/// The encoding covers side-to-move, both king squares, the board, and both
/// hands — but **not** the game ply. Two positions that differ only in ply pack
/// to identical bytes (the `.ybb` index carries ply separately).
pub type PackedSfen = [u8; PACKED_SFEN_LEN];

/// Piece kinds in the reference's "Apery" enumeration order, used for both the
/// hand and the piece-box passes (`to_apery_pieces[]`).
const HAND_ORDER: [PieceKind; 7] = [
    PieceKind::Pawn,
    PieceKind::Lance,
    PieceKind::Knight,
    PieceKind::Silver,
    PieceKind::Gold,
    PieceKind::Bishop,
    PieceKind::Rook,
];

/// Starting piece-box counts, indexed by `PieceKind::index()` for
/// `Pawn..=Rook`. King is never boxed.
const PIECE_BOX_START: [i32; 7] = [18, 4, 4, 4, 4, 2, 2];

/// Stream length of a position with both kings on the board.
const FULL_BITS: usize = PACKED_SFEN_LEN * 8;

/// A missing king's 7-bit square field holds `SQ_NB` in the stream.
const NO_KING: u32 = Square::COUNT as u32;

/// LSB-first bit writer. Each missing king adds one empty-square bit to the
/// stream, so the buffer has room for two bits past the 256 of a two-king
/// position; [`compact`] folds those back into the 32 bytes.
struct BitWriter {
    data: [u8; PACKED_SFEN_LEN + 1],
    cursor: usize,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            data: [0; PACKED_SFEN_LEN + 1],
            cursor: 0,
        }
    }

    #[inline]
    fn write_one_bit(&mut self, b: bool) {
        let byte = self.cursor / 8;
        // An over-populated (illegal) position runs past the buffer; dropping
        // the overflow keeps the encoder total, and its output is only
        // meaningful for legal inputs anyway.
        if b && byte < self.data.len() {
            self.data[byte] |= 1 << (self.cursor & 7);
        }
        self.cursor += 1;
    }

    #[inline]
    fn write_n_bit(&mut self, d: u32, n: u32) {
        for i in 0..n {
            self.write_one_bit((d & (1 << i)) != 0);
        }
    }
}

/// `(code, bits)` for the on-board / hand Huffman code of a raw piece kind
/// (`huffman_table[]`).
fn huffman_board(kind: PieceKind) -> (u32, u32) {
    match kind {
        PieceKind::Pawn => (0x01, 2),
        PieceKind::Lance => (0x03, 4),
        PieceKind::Knight => (0x0b, 4),
        PieceKind::Silver => (0x07, 4),
        PieceKind::Gold => (0x0f, 5),
        PieceKind::Bishop => (0x1f, 6),
        PieceKind::Rook => (0x3f, 6),
        PieceKind::King => unreachable!("king is not Huffman-coded as a board/hand piece"),
    }
}

/// `(code, bits)` for the piece-box Huffman code of a raw piece kind
/// (`huffman_table_piecebox[]`).
fn huffman_piece_box(kind: PieceKind) -> (u32, u32) {
    match kind {
        PieceKind::Pawn => (0x02, 2),
        PieceKind::Lance => (0x09, 4),
        PieceKind::Knight => (0x0d, 4),
        PieceKind::Silver => (0x0b, 4),
        PieceKind::Gold => (0x1b, 5),
        PieceKind::Bishop => (0x2f, 6),
        PieceKind::Rook => (0x3f, 6),
        PieceKind::King => unreachable!("king is never in the piece box"),
    }
}

/// A board piece, Huffman-coded (`write_board_piece_to_stream`): code, then a
/// promote bit (except Gold), then a color bit.
fn write_board_piece(w: &mut BitWriter, piece: Piece) {
    let (code, bits) = huffman_board(piece.kind);
    w.write_n_bit(code, bits);
    if piece.kind != PieceKind::Gold {
        w.write_one_bit(piece.promoted);
    }
    w.write_one_bit(piece.color == Color::White);
}

/// A hand piece, Huffman-coded (`write_hand_piece_to_stream`): the board code
/// with its low bit dropped, then a forced-unpromoted bit (except Gold), then a
/// color bit.
fn write_hand_piece(w: &mut BitWriter, kind: PieceKind, color: Color) {
    let (code, bits) = huffman_board(kind);
    w.write_n_bit(code >> 1, bits - 1);
    if kind != PieceKind::Gold {
        w.write_one_bit(false);
    }
    w.write_one_bit(color == Color::White);
}

/// A piece-box piece, Huffman-coded (`write_piecebox_piece_to_stream`): the
/// piece-box code, then a zero color bit (except Gold, which encodes its color
/// implicitly).
fn write_piece_box_piece(w: &mut BitWriter, kind: PieceKind) {
    let (code, bits) = huffman_piece_box(kind);
    w.write_n_bit(code, bits);
    if kind != PieceKind::Gold {
        w.write_one_bit(false);
    }
}

/// Locate a color's king by scanning the board in index order; `SQ_NB` (81) if
/// the king is absent (mirrors `pos.square<KING>(c)` returning `SQ_NB`).
fn king_square(pos: &Position, color: Color) -> u32 {
    for index in 0..Square::COUNT as u8 {
        let sq = Square::from_index(index).expect("index < COUNT");
        if let Some(p) = pos.board().get(sq)
            && p.kind == PieceKind::King
            && p.color == color
        {
            return sq.index() as u32;
        }
    }
    NO_KING
}

/// Pack a [`Position`] into its 32-byte [`PackedSfen`], bit-identical to the
/// reference `Position::sfen_pack`.
pub fn sfen_pack(pos: &Position) -> PackedSfen {
    compact(&write_stream(pos))
}

fn write_stream(pos: &Position) -> BitWriter {
    let mut w = BitWriter::new();

    w.write_one_bit(pos.side_to_move() == Color::White);

    w.write_n_bit(king_square(pos, Color::Black), 7);
    w.write_n_bit(king_square(pos, Color::White), 7);

    // Kings carry their square above, so the board pass skips them.
    let mut box_count = PIECE_BOX_START;
    for index in 0..Square::COUNT as u8 {
        let sq = Square::from_index(index).expect("index < COUNT");
        match pos.board().get(sq) {
            Some(p) if p.kind == PieceKind::King => {}
            Some(p) => {
                write_board_piece(&mut w, p);
                box_count[p.kind.index()] -= 1;
            }
            None => w.write_one_bit(false),
        }
    }

    for color in [Color::Black, Color::White] {
        for kind in HAND_ORDER {
            let n = pos.hand(color).count(kind);
            for _ in 0..n {
                write_hand_piece(&mut w, kind, color);
            }
            box_count[kind.index()] -= i32::from(n);
        }
    }

    for kind in HAND_ORDER {
        let leftover = box_count[kind.index()].max(0);
        for _ in 0..leftover {
            write_piece_box_piece(&mut w, kind);
        }
    }
    w
}

fn bit(data: &[u8], n: usize) -> bool {
    (data[n / 8] >> (n % 8)) & 1 != 0
}

fn set_bit(data: &mut [u8], n: usize, value: bool) {
    let mask = 1u8 << (n % 8);
    if value {
        data[n / 8] |= mask;
    } else {
        data[n / 8] &= !mask;
    }
}

fn king_field(data: &[u8], offset: usize) -> u32 {
    (0..7).fold(0, |v, i| v | (u32::from(bit(data, offset + i)) << i))
}

fn set_king_field(data: &mut [u8], offset: usize, value: u32) {
    for i in 0..7 {
        set_bit(data, offset + i, (value >> i) & 1 != 0);
    }
}

/// Fold the stream of a position with one or no king into 32 bytes, the
/// reference packer's layout for such positions. Bit 0 holds the side to move
/// in every case, and the board bits that do not fit go into the absent kings'
/// fields:
///
/// - one king: the absent side's king field holds `81 + first board bit`;
/// - no king: the black and white king fields hold `81 + first board bit` and
///   `81 + second board bit`.
///
/// In both cases bits 15..256 carry the rest of the stream. A two-king stream
/// is already 256 bits and is returned as it stands. A stream of any other
/// length comes from an illegal position, for which the reference packer
/// aborts; here its first 32 bytes are returned, keeping the encoder total.
fn compact(w: &BitWriter) -> PackedSfen {
    let stream = &w.data;
    let mut out: PackedSfen = stream[..PACKED_SFEN_LEN]
        .try_into()
        .expect("buffer is longer than 32 bytes");
    let black = king_field(stream, 1);
    let white = king_field(stream, 8);
    let missing = usize::from(black == NO_KING) + usize::from(white == NO_KING);
    if missing == 0 || w.cursor != FULL_BITS + missing {
        debug_assert_eq!(
            w.cursor,
            FULL_BITS + missing,
            "packed sfen must be exactly 256 bits plus one per missing king for a legal position"
        );
        return out;
    }
    if missing == 1 {
        let absent = if black == NO_KING { 1 } else { 8 };
        set_king_field(&mut out, absent, NO_KING + u32::from(bit(stream, 15)));
    } else {
        set_king_field(&mut out, 1, NO_KING + u32::from(bit(stream, 15)));
        set_king_field(&mut out, 8, NO_KING + u32::from(bit(stream, 16)));
    }
    for i in 0..FULL_BITS - 15 {
        set_bit(&mut out, 15 + i, bit(stream, 15 + missing + i));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sfen::parse_sfen;

    /// Parse an SFEN that may omit the trailing ply field (the reference's own
    /// PackedSfen test vectors are 3-field). Ply does not affect packing.
    fn parse(sfen: &str) -> Position {
        let with_ply = if sfen.split(' ').count() == 3 {
            format!("{sfen} 1")
        } else {
            sfen.to_string()
        };
        parse_sfen(&with_ply).expect("valid sfen")
    }

    /// Vectors transcribed from the reference's PackedSfen unit test, whose
    /// bytes were produced by cshogi (`board.to_psfen`) — an implementation
    /// independent of both.
    #[test]
    fn matches_reference_cshogi_vectors() {
        let cases: [(&str, [u8; 32]); 4] = [
            (
                "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w -",
                [
                    89, 164, 81, 34, 12, 171, 68, 252, 44, 167, 68, 56, 94, 137, 240, 72, 132, 87,
                    34, 60, 167, 68, 56, 86, 137, 248, 88, 70, 137, 48, 188, 126,
                ],
            ),
            (
                "lns1kgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w -",
                [
                    89, 164, 81, 34, 12, 171, 68, 252, 44, 167, 68, 56, 94, 137, 240, 72, 4, 18,
                    225, 57, 37, 194, 177, 74, 196, 199, 50, 74, 132, 97, 191, 126,
                ],
            ),
            (
                "lnsgkgsnl/9/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGK4 w -",
                [
                    89, 164, 81, 34, 88, 37, 226, 199, 41, 17, 188, 18, 129, 68, 120, 37, 194, 115,
                    74, 132, 99, 149, 136, 143, 101, 148, 8, 67, 106, 107, 191, 126,
                ],
            ),
            (
                "lnsgk4/9/ppppppppp/9/9/9/PPPPPPPPP/9/LNSGK4 w GBRgbr",
                [
                    89, 36, 18, 1, 137, 128, 68, 64, 34, 144, 8, 175, 68, 120, 78, 137, 112, 172,
                    18, 97, 25, 37, 194, 112, 30, 159, 251, 252, 166, 212, 218, 90,
                ],
            ),
        ];

        for (sfen, expected) in cases {
            let pos = parse(sfen);
            let packed = sfen_pack(&pos);
            assert_eq!(packed, expected, "packed sfen mismatch for {sfen}");
        }
    }

    #[test]
    fn ply_does_not_affect_packing() {
        let a =
            parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1").unwrap();
        let b =
            parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 99").unwrap();
        assert_eq!(sfen_pack(&a), sfen_pack(&b));
    }

    #[test]
    fn side_to_move_flips_bit0() {
        let black =
            parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1").unwrap();
        let white =
            parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 1").unwrap();
        assert_eq!(sfen_pack(&black)[0] & 1, 0);
        assert_eq!(sfen_pack(&white)[0] & 1, 1);
    }

    #[test]
    fn fixture_sfens_pack_to_full_width() {
        // Promoted board pieces, both-color hands and sparse boards must pack
        // without tripping the 256-bit debug assert; the cshogi vectors above
        // do not reach them.
        for sfen in [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
            "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
            "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
            "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
            "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
        ] {
            let pos = parse_sfen(sfen).unwrap();
            let packed = sfen_pack(&pos);
            assert_eq!(packed.len(), 32, "sfen {sfen}");
        }
    }

    /// The boards of the reference's missing-king round-trip test.
    const MISSING_KING_BOARDS: [&str; 7] = [
        "4k4/9/4P4/9/9/9/9/9/9",
        "9/9/4P4/9/9/9/9/9/4K4",
        "9/9/4P4/9/9/9/9/9/9",
        "8P/9/9/9/9/9/9/9/9",
        "9/8P/9/9/9/9/9/9/9",
        "8P/8P/9/9/9/9/9/9/9",
        "8L/9/9/9/9/9/9/9/9",
    ];

    /// Undo [`compact`] the way the reference unpacker does: rebuild the
    /// stream of `256 + missing` bits from the 32 bytes.
    fn expand(packed: &PackedSfen) -> (Vec<u8>, usize) {
        let black = king_field(packed, 1);
        let white = king_field(packed, 8);
        let missing = usize::from(black >= NO_KING) + usize::from(white >= NO_KING);
        let mut stream = vec![0u8; PACKED_SFEN_LEN + 1];
        stream[..PACKED_SFEN_LEN].copy_from_slice(packed);
        for i in (0..FULL_BITS - 15).rev() {
            let b = bit(packed, 15 + i);
            set_bit(&mut stream, 15 + missing + i, b);
        }
        match missing {
            1 => set_bit(&mut stream, 15, black.max(white) - NO_KING != 0),
            2 => {
                set_bit(&mut stream, 15, black - NO_KING != 0);
                set_bit(&mut stream, 16, white - NO_KING != 0);
            }
            _ => {}
        }
        if black >= NO_KING {
            set_king_field(&mut stream, 1, NO_KING);
        }
        if white >= NO_KING {
            set_king_field(&mut stream, 8, NO_KING);
        }
        (stream, FULL_BITS + missing)
    }

    #[test]
    fn missing_kings_fold_into_32_bytes_and_expand_back_to_the_stream() {
        for board in MISSING_KING_BOARDS {
            for turn in ["b", "w"] {
                let sfen = format!("{board} {turn} - 1");
                let pos = parse_sfen(&sfen).unwrap();
                let w = write_stream(&pos);
                let packed = sfen_pack(&pos);
                let (stream, len) = expand(&packed);
                assert_eq!(len, w.cursor, "stream length of {sfen}");
                for n in 0..len {
                    assert_eq!(bit(&stream, n), bit(&w.data, n), "bit {n} of {sfen}");
                }
            }
        }
    }

    #[test]
    fn one_king_keeps_the_side_to_move_in_bit_zero_and_the_first_board_bit_in_the_absent_field() {
        // The absent side, the first board bit (a pawn on 1a or not) and the
        // side to move vary independently, so a field that mixed any two of
        // them up would fail one of the eight cases.
        for (absent_offset, king) in [(1, "4k4"), (8, "4K4")] {
            for first_bit in [0u32, 1] {
                for (turn, stm) in [("b", 0u8), ("w", 1)] {
                    let top = if first_bit == 1 { "8P" } else { "9" };
                    let sfen = format!("{top}/9/9/9/{king}/9/9/9/9 {turn} - 1");
                    let packed = sfen_pack(&parse_sfen(&sfen).unwrap());
                    assert_eq!(packed[0] & 1, stm, "side to move of {sfen}");
                    assert_eq!(
                        king_field(&packed, absent_offset),
                        NO_KING + first_bit,
                        "absent king field of {sfen}"
                    );
                    let present = if absent_offset == 1 { 8 } else { 1 };
                    assert_eq!(king_field(&packed, present), 40, "king on 5e in {sfen}");
                }
            }
        }
    }

    #[test]
    fn zero_kings_put_the_first_two_board_bits_in_the_king_fields() {
        // The reference's own check: every combination of the first two board
        // bits shows up as `81 + bit` in the two king fields.
        let cases = [
            ("9/9/9/9/9/9/9/9/9", (0, 0)),
            ("9/8P/9/9/9/9/9/9/9", (0, 1)),
            ("8P/9/9/9/9/9/9/9/9", (1, 0)),
            ("8L/9/9/9/9/9/9/9/9", (1, 1)),
        ];
        for (board, (first, second)) in cases {
            let pos = parse_sfen(&format!("{board} b - 1")).unwrap();
            let packed = sfen_pack(&pos);
            assert_eq!(u32::from(packed[0] >> 1), 81 + first, "{board}");
            assert_eq!(u32::from(packed[1] & 127), 81 + second, "{board}");
            assert_eq!(packed[0] & 1, 0, "side to move stays in bit 0");
        }
    }

    /// Keys of positions with one king or none: with one king, each absent side
    /// with both sides to move and the first board square empty and occupied,
    /// plus one position per absent side with every other piece in hand; with
    /// no king, all four combinations of the first two board bits and one
    /// position with White to move. A `.ybb` book indexed by these bytes was
    /// loaded into the reference engine, with its flipped-position fallback
    /// off, and the engine, which packs its query with its own encoder,
    /// returned the stored book move for every one; a single differing bit
    /// would have missed.
    #[test]
    fn missing_king_keys_match_the_reference_book_probe() {
        let cases: [(&str, [u8; 32]); 15] = [
            (
                "9/4g4/9/9/4k4/9/9/4G4/9 b - 1",
                [
                    162, 40, 0, 0, 0, 0, 120, 225, 1, 0, 0, 0, 0, 146, 36, 73, 146, 36, 73, 82, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "9/4g4/9/9/4k4/9/9/4G4/9 w - 1",
                [
                    163, 40, 0, 0, 0, 0, 120, 225, 1, 0, 0, 0, 0, 146, 36, 73, 146, 36, 73, 82, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "8l/4g4/9/9/4k4/9/9/4G4/9 b - 1",
                [
                    164, 168, 8, 0, 0, 0, 0, 47, 60, 0, 0, 0, 0, 64, 146, 36, 73, 146, 36, 73, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "8l/4g4/9/9/4k4/9/9/4G4/9 w - 1",
                [
                    165, 168, 8, 0, 0, 0, 0, 47, 60, 0, 0, 0, 0, 64, 146, 36, 73, 146, 36, 73, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "9/4g4/9/9/4K4/9/9/4G4/9 b - 1",
                [
                    80, 81, 0, 0, 0, 0, 120, 225, 1, 0, 0, 0, 0, 146, 36, 73, 146, 36, 73, 82, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "9/4g4/9/9/4K4/9/9/4G4/9 w - 1",
                [
                    81, 81, 0, 0, 0, 0, 120, 225, 1, 0, 0, 0, 0, 146, 36, 73, 146, 36, 73, 82, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "8l/4g4/9/9/4K4/9/9/4G4/9 b - 1",
                [
                    80, 210, 8, 0, 0, 0, 0, 47, 60, 0, 0, 0, 0, 64, 146, 36, 73, 146, 36, 73, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "8l/4g4/9/9/4K4/9/9/4G4/9 w - 1",
                [
                    81, 210, 8, 0, 0, 0, 0, 47, 60, 0, 0, 0, 0, 64, 146, 36, 73, 146, 36, 73, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "4k4/9/4P4/9/9/9/9/9/9 b G2r2b3g4s4n4l17p 1",
                [
                    162, 36, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 14, 73, 146, 36, 73, 146, 36, 99, 140,
                    177, 214, 90, 231, 156, 243, 222, 251, 124, 126, 191,
                ],
            ),
            (
                "9/9/9/9/9/9/4p4/9/4K4 w g2R2B3G4S4N4L17P 1",
                [
                    89, 81, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 66, 8, 165, 148,
                    50, 198, 24, 231, 156, 199, 227, 243, 185,
                ],
            ),
            (
                "9/4g4/9/9/9/9/9/4G4/9 b - 1",
                [
                    162, 81, 0, 0, 0, 0, 188, 224, 1, 0, 0, 0, 0, 146, 36, 73, 146, 36, 73, 82, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "9/8l/4g4/9/9/9/9/4G4/9 b - 1",
                [
                    162, 210, 8, 0, 0, 0, 0, 47, 60, 0, 0, 0, 0, 64, 146, 36, 73, 146, 36, 73, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "8l/4g4/9/9/9/9/9/4G4/9 b - 1",
                [
                    164, 82, 4, 0, 0, 0, 128, 23, 60, 0, 0, 0, 0, 64, 146, 36, 73, 146, 36, 73, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "8l/8p/4g4/9/9/9/9/4G4/9 b - 1",
                [
                    164, 82, 76, 0, 0, 0, 0, 120, 225, 1, 0, 0, 0, 0, 146, 36, 73, 146, 36, 73, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
            (
                "8l/8p/4g4/9/9/9/9/4G4/9 w - 1",
                [
                    165, 82, 76, 0, 0, 0, 0, 120, 225, 1, 0, 0, 0, 0, 146, 36, 73, 146, 36, 73, 74,
                    41, 181, 214, 218, 90, 107, 237, 253, 122, 253, 126,
                ],
            ),
        ];
        for (sfen, expected) in cases {
            assert_eq!(sfen_pack(&parse_sfen(sfen).unwrap()), expected, "{sfen}");
        }
    }

    #[test]
    fn one_king_with_every_other_piece_in_hand_packs_into_32_bytes() {
        let pos = parse_sfen("4k4/9/4P4/9/9/9/9/9/9 b G2r2b3g4s4n4l17p 1").unwrap();
        let w = write_stream(&pos);
        assert_eq!(w.cursor, FULL_BITS + 1);
        let (stream, len) = expand(&sfen_pack(&pos));
        for n in 0..len {
            assert_eq!(bit(&stream, n), bit(&w.data, n), "bit {n}");
        }
    }
}
