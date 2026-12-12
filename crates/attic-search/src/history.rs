//! History tables the [`MovePicker`] consults for move ordering, mirroring the
//! reference's own.
//!
//! Each is either zero-filled or filled once with the reference's `clear()`
//! init constant. **Those constants matter for parity**: before any update
//! lands, a uniformly filled table contributes a constant to every score, so
//! first-search move ordering is a pure function of them and the static terms —
//! which is what makes the depth-1 node counts reproducible.
//!
//! `pawnHistory`, `correctionHistory` and `continuationHistory` are shared
//! between the worker threads of one NUMA node, so they sit in
//! [`SharedHistories`] with atomic entries. At a thread count of 1 that type is
//! byte-identical to a per-worker copy, so single-thread node counts are
//! unaffected by the sharing.
//!
//! Every table allocates through the shared huge-page allocator, as the
//! reference allocates its dynamically sized ones with `make_unique_large_page`
//! and carries the fixed-shape ones inside its large-page `Worker`. That
//! affects placement only; element type, index maths, init values and clear
//! semantics are the reference's.

use std::sync::atomic::{AtomicI16, Ordering};

use attic_state::{Color, Move, Piece, Square};
use attic_storage::LargePageAlloc;
use attic_storage::large_page::{zeroed_box, zeroed_slice};

/// Number of low-ply planes the reference keeps (`LOW_PLY_HISTORY_SIZE`):
/// `lowPlyHistory` is indexed by `ply` for `ply < 5`.
pub const LOW_PLY_HISTORY_SIZE: usize = 5;

/// Per-table gravity limits `D` (the `StatsEntry<T, D>` template parameter).
/// See [`apply_gravity`].
pub const MAIN_HISTORY_D: i32 = 7183;
/// `lowPlyHistory` gravity limit (`ButterflyHistory` shares `D = 7183`).
pub const LOW_PLY_HISTORY_D: i32 = 7183;
/// `captureHistory` gravity limit.
pub const CAPTURE_HISTORY_D: i32 = 10692;
/// `continuationHistory` plane gravity limit (`PieceToHistory`).
pub const CONTINUATION_HISTORY_D: i32 = 30000;
/// `pawnHistory` gravity limit.
pub const PAWN_HISTORY_D: i32 = 8192;
/// Correction-history gravity limit `CORRECTION_HISTORY_LIMIT`.
pub const CORRECTION_HISTORY_D: i32 = 1024;
/// `ttMoveHistory` gravity limit.
pub const TT_MOVE_HISTORY_D: i32 = 8192;

/// Number of pawn-structure planes in one [`PawnHistory`] plane block
/// (`PAWN_HISTORY_BASE_SIZE`).
pub const PAWN_HISTORY_BASE_SIZE: usize = 8192;

/// Number of correction-history slots (`CORRHIST_BASE_SIZE`). The slot index
/// takes bit zero of the key, the side to move, so the two sides own
/// disjoint halves of the table.
pub const CORRHIST_BASE_SIZE: usize = 2 * 65536;

/// The reference `StatsEntry::operator<<` gravity update: clamp `bonus` to
/// `[-d, d]`, then `entry += clamped − entry·|clamped|/d` in integer
/// arithmetic, whose division truncates toward zero as Rust's does.
///
/// The result satisfies `|entry| <= d`, so it always fits back into `i16`.
pub fn apply_gravity(entry: i16, bonus: i32, d: i32) -> i16 {
    debug_assert!(d > 0);
    let clamped = bonus.clamp(-d, d);
    let val = entry as i32;
    // `val * clamped.abs()` peaks at `d²`, well within `i32` for every table.
    let updated = val + clamped - val * clamped.abs() / d;
    debug_assert!(updated.abs() <= d, "gravity result {updated} exceeds D={d}");
    updated as i16
}

/// Number of distinct colored piece codes: `(kind, promoted, color)`.
const PIECE_NB: usize = 32;
/// Number of board squares.
const SQ_NB: usize = Square::COUNT;
/// Distinct captured-piece type codes: `(kind, promoted)`.
const CAPTURED_NB: usize = 16;

/// Dense index for a colored, possibly-promoted piece — the `pc` index.
fn piece_code(p: Piece) -> usize {
    p.kind.index() + if p.promoted { 8 } else { 0 } + if p.color == Color::White { 16 } else { 0 }
}

/// Dense index for a captured piece's *type*, collapsing colour but keeping the
/// promoted distinction. Index `0` is reserved for an empty target, as the
/// reference's `type_of(NO_PIECE) == 0` is: the main search reads that slot for
/// a non-capturing check.
fn captured_code(p: Piece) -> usize {
    1 + p.kind.index() + if p.promoted { 8 } else { 0 }
}

/// Offset of the `[pc][to]` entry within one `[pc][to]` plane.
fn piece_to_offset(pc: Piece, to: Square) -> usize {
    piece_code(pc) * SQ_NB + to.index() as usize
}

/// Number of entries in a table indexed by the low 16 bits of a packed move.
const MOVE_PLANE_LEN: usize = 1 << 16;

/// One `[move.raw16]` plane of a move-indexed table — `mainHistory[us]` or
/// `lowPlyHistory[ply]` — resolved once so that a scoring loop indexes it
/// directly.
#[derive(Clone, Copy)]
pub struct MovePlane<'a>(&'a [i16; MOVE_PLANE_LEN]);

impl MovePlane<'_> {
    /// The entry for `m`.
    pub fn get(self, m: Move) -> i32 {
        self.0[(m.to_bits() & 0xFFFF) as usize] as i32
    }
}

/// Number of entries in one `[pc][to]` plane.
const PIECE_TO_PLANE_LEN: usize = PIECE_NB * SQ_NB;

/// One `[pc][to]` plane of a node-shared table — a continuation-history plane
/// or a pawn-history slot — resolved once so that a scoring loop indexes it
/// directly.
#[derive(Clone, Copy)]
pub struct PieceToPlane<'a>(&'a [AtomicI16; PIECE_TO_PLANE_LEN]);

impl PieceToPlane<'_> {
    /// The entry for piece `pc` moving to `to`.
    pub fn get(self, pc: Piece, to: Square) -> i32 {
        self.0[piece_to_offset(pc, to)].load(Ordering::Relaxed) as i32
    }
}

/// `captureHistory[pc][to][attacked][type_of(captured)]` — the capture-ordering
/// bonus for "moved piece `pc` captures a `captured`-type piece on square
/// `to`", kept apart by whether the side not to move attacks `to`.
pub struct CapturePieceToHistory {
    table: Box<[i16], LargePageAlloc>,
}

impl Default for CapturePieceToHistory {
    fn default() -> Self {
        Self {
            table: zeroed_slice(PIECE_NB * SQ_NB * 2 * CAPTURED_NB),
        }
    }
}

impl CapturePieceToHistory {
    /// A fresh, zero-filled table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `-731`.
    pub fn fill(&mut self, v: i16) {
        self.table.iter_mut().for_each(|e| *e = v);
    }

    fn base(moved: Piece, to: Square, attacked: bool) -> usize {
        ((piece_code(moved) * SQ_NB + to.index() as usize) * 2 + attacked as usize) * CAPTURED_NB
    }

    /// The bonus for `moved` capturing `captured` on `to`.
    pub fn get(&self, moved: Piece, to: Square, attacked: bool, captured: Piece) -> i32 {
        self.table[Self::base(moved, to, attacked) + captured_code(captured)] as i32
    }

    /// The entry for `moved` moving to an **empty** `to` — the index-`0` victim
    /// slot the main search reads for a non-capturing check.
    pub fn get_empty(&self, moved: Piece, to: Square, attacked: bool) -> i32 {
        self.table[Self::base(moved, to, attacked)] as i32
    }

    /// Gravity-update the entry for `moved` capturing `captured` on `to`.
    pub fn update(
        &mut self,
        moved: Piece,
        to: Square,
        attacked: bool,
        captured: Piece,
        bonus: i32,
    ) {
        let i = Self::base(moved, to, attacked) + captured_code(captured);
        self.table[i] = apply_gravity(self.table[i], bonus, CAPTURE_HISTORY_D);
    }
}

/// `mainHistory[us][move]` — the butterfly quiet-move history for the side to
/// move, indexed by the low 16 bits of the packed move, which encode exactly
/// the pair the reference's `move.raw()` uses.
pub struct ButterflyHistory {
    table: Box<[i16], LargePageAlloc>,
}

impl Default for ButterflyHistory {
    fn default() -> Self {
        Self {
            table: zeroed_slice(Color::COUNT * MOVE_PLANE_LEN),
        }
    }
}

impl ButterflyHistory {
    /// A fresh, zero-filled table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `0`.
    pub fn fill(&mut self, v: i16) {
        self.table.iter_mut().for_each(|e| *e = v);
    }

    /// Scale every entry by `num / den`, truncating toward zero.
    pub fn scale(&mut self, num: i32, den: i32) {
        self.table
            .iter_mut()
            .for_each(|e| *e = (*e as i32 * num / den) as i16);
    }

    fn index(us: Color, m: Move) -> usize {
        us.index() * MOVE_PLANE_LEN + (m.to_bits() & 0xFFFF) as usize
    }

    /// The quiet-move history for `m` played by `us`.
    pub fn get(&self, us: Color, m: Move) -> i32 {
        self.table[Self::index(us, m)] as i32
    }

    /// The `mainHistory[us]` plane.
    pub fn side(&self, us: Color) -> MovePlane<'_> {
        MovePlane(&self.table.as_chunks::<MOVE_PLANE_LEN>().0[us.index()])
    }

    /// Gravity-update `mainHistory[us][move.raw16]`.
    pub fn update(&mut self, us: Color, m: Move, bonus: i32) {
        let i = Self::index(us, m);
        self.table[i] = apply_gravity(self.table[i], bonus, MAIN_HISTORY_D);
    }
}

/// `PieceToHistory[pc][to]` — one continuation-history plane.
pub struct PieceToHistory {
    table: Box<[i16]>,
}

impl Default for PieceToHistory {
    fn default() -> Self {
        Self {
            table: vec![0i16; PIECE_NB * SQ_NB].into_boxed_slice(),
        }
    }
}

impl PieceToHistory {
    /// A fresh, zero-filled plane.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `-553`.
    pub fn fill(&mut self, v: i16) {
        self.table.iter_mut().for_each(|e| *e = v);
    }

    fn index(pc: Piece, to: Square) -> usize {
        piece_to_offset(pc, to)
    }

    /// The continuation bonus for piece `pc` moving to `to`.
    pub fn get(&self, pc: Piece, to: Square) -> i32 {
        self.table[Self::index(pc, to)] as i32
    }

    /// Gravity-update the `[pc][to]` continuation entry.
    pub fn update(&mut self, pc: Piece, to: Square, bonus: i32) {
        let i = Self::index(pc, to);
        self.table[i] = apply_gravity(self.table[i], bonus, CONTINUATION_HISTORY_D);
    }
}

/// `lowPlyHistory[ply][move]` — the near-root quiet bonus, re-filled per `go`
/// as the reference does. Indexed like [`ButterflyHistory`] but with a ply axis
/// instead of a colour one.
pub struct LowPlyHistory {
    table: Box<[i16], LargePageAlloc>,
}

impl Default for LowPlyHistory {
    fn default() -> Self {
        Self {
            table: zeroed_slice(LOW_PLY_HISTORY_SIZE * MOVE_PLANE_LEN),
        }
    }
}

impl LowPlyHistory {
    /// A fresh, zero-filled table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `105`.
    pub fn fill(&mut self, v: i16) {
        self.table.iter_mut().for_each(|e| *e = v);
    }

    fn index(ply: usize, m: Move) -> usize {
        ply * MOVE_PLANE_LEN + (m.to_bits() & 0xFFFF) as usize
    }

    /// The near-root bonus for `m` at `ply`. The caller guarantees
    /// `ply < LOW_PLY_HISTORY_SIZE`.
    pub fn get(&self, ply: usize, m: Move) -> i32 {
        self.table[Self::index(ply, m)] as i32
    }

    /// The `lowPlyHistory[ply]` plane, or `None` at `ply >= LOW_PLY_HISTORY_SIZE`.
    pub fn plane(&self, ply: usize) -> Option<MovePlane<'_>> {
        self.table
            .as_chunks::<MOVE_PLANE_LEN>()
            .0
            .get(ply)
            .map(MovePlane)
    }

    /// Gravity-update `lowPlyHistory[ply][move.raw16]`. The caller guarantees
    /// `ply < LOW_PLY_HISTORY_SIZE`.
    pub fn update(&mut self, ply: usize, m: Move, bonus: i32) {
        let i = Self::index(ply, m);
        self.table[i] = apply_gravity(self.table[i], bonus, LOW_PLY_HISTORY_D);
    }
}

/// The four correction channels of a `CorrectionBundle`. Each
/// unified-correction slot holds one `i16` per channel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CorrChannel {
    /// By color and pawn structure (`pawn_key`-keyed slot).
    Pawn = 0,
    /// By color and minor-piece positions (`minor_piece_key`-keyed slot).
    Minor = 1,
    /// By White non-pawn positions (`non_pawn_key(WHITE)`-keyed slot).
    NonPawnWhite = 2,
    /// By Black non-pawn positions (`non_pawn_key(BLACK)`-keyed slot).
    NonPawnBlack = 3,
}

impl CorrChannel {
    const COUNT: usize = 4;
    fn index(self) -> usize {
        self as usize
    }
}

/// Reference `clear()` init values of the shared tables: correction entries
/// `-5`, pawn entries `-1292`, continuation entries `-553`.
const CORRECTION_INIT: i16 = -5;
const PAWN_INIT: i16 = -1292;
const CONTINUATION_INIT: i16 = -553;

/// [`apply_gravity`] on an atomic entry: a plain relaxed load-modify-store
/// rather than a CAS loop, because the reference leaves its read-modify-write
/// unguarded too. **Two threads updating the same entry can lose one update**,
/// which is accepted by design — the histories are a heuristic — so this port
/// matches it rather than tightening it.
fn apply_gravity_atomic(cell: &AtomicI16, bonus: i32, d: i32) {
    debug_assert!(d > 0);
    let clamped = bonus.clamp(-d, d);
    let val = cell.load(Ordering::Relaxed) as i32;
    let updated = val + clamped - val * clamped.abs() / d;
    debug_assert!(updated.abs() <= d, "gravity result {updated} exceeds D={d}");
    cell.store(updated as i16, Ordering::Relaxed);
}

/// Number of `i16` channels a correction slot holds.
const CORR_SLOT_LEN: usize = CorrChannel::COUNT;
/// Number of `i16` entries a pawn-history slot holds (`[pc][to]`).
const PAWN_SLOT_LEN: usize = PIECE_TO_PLANE_LEN;

/// The reference `SharedHistories`: the unified correction history, the pawn
/// history and the continuation history, **shared between the worker threads
/// of one NUMA node**. The correction and pawn tables are sized by that node's
/// thread count, so that a larger node gets a proportionally larger,
/// less-contended table; the continuation table has a fixed shape.
///
/// `thread_count` must be a non-zero power of two, which is what makes slot
/// selection a single mask over the full 64-bit key.
pub struct SharedHistories {
    /// The node's thread count, the slot multiplier of both tables.
    thread_count: usize,
    /// Correction table, flat over `[slot][channel]`.
    correction: Box<[AtomicI16], LargePageAlloc>,
    /// `correctionHistory.get_size() - 1` — the correction slot mask.
    corr_mask: usize,
    /// Pawn table, flat over `[plane][pc][to]`.
    pawn: Box<[AtomicI16], LargePageAlloc>,
    /// `pawnHistory.get_size() - 1` — the pawn slot mask.
    pawn_mask: usize,
    /// `continuationHistory[in_check][capture][pc][to]` planes.
    continuation: ContinuationHistory,
}

impl SharedHistories {
    /// Build the shared tables for a node of `thread_count` workers, applying
    /// the reference `clear()` init. `thread_count` must be a non-zero power of
    /// two, as the reference asserts.
    ///
    /// The allocation **and** the initial fill run here, so that calling this
    /// inside a node-bound thread first-touches every page on that node.
    pub fn new(thread_count: usize) -> Self {
        assert!(
            thread_count.is_power_of_two() && thread_count != 0,
            "SharedHistories thread_count must be a non-zero power of two, got {thread_count}"
        );
        let corr_slots = thread_count * CORRHIST_BASE_SIZE;
        let pawn_slots = thread_count * PAWN_HISTORY_BASE_SIZE;
        let out = Self {
            thread_count,
            correction: zeroed_slice(corr_slots * CORR_SLOT_LEN),
            corr_mask: corr_slots - 1,
            pawn: zeroed_slice(pawn_slots * PAWN_SLOT_LEN),
            pawn_mask: pawn_slots - 1,
            continuation: ContinuationHistory::new(),
        };
        // Every fill runs here, so that every page is first-touched on the node.
        out.fill_correction(CORRECTION_INIT);
        out.fill_pawn(PAWN_INIT);
        out.continuation.fill(CONTINUATION_INIT);
        out
    }

    /// The node's thread count (the slot multiplier).
    pub fn thread_count(&self) -> usize {
        self.thread_count
    }

    /// Number of correction slots.
    pub fn correction_slots(&self) -> usize {
        self.corr_mask + 1
    }

    /// Number of pawn slots.
    pub fn pawn_slots(&self) -> usize {
        self.pawn_mask + 1
    }

    /// The node's continuation history.
    pub fn continuation(&self) -> &ContinuationHistory {
        &self.continuation
    }

    /// Overwrite every correction entry with `v`.
    pub fn fill_correction(&self, v: i16) {
        for e in self.correction.iter() {
            e.store(v, Ordering::Relaxed);
        }
    }

    /// Overwrite every pawn entry with `v`.
    pub fn fill_pawn(&self, v: i16) {
        for e in self.pawn.iter() {
            e.store(v, Ordering::Relaxed);
        }
    }

    /// Flat index of the `channel` entry in the slot keyed by `key`:
    /// `slot = key & corr_mask`, then `[channel]`. The partial keys carry the
    /// side to move in bit zero, which the mask keeps.
    fn corr_index(&self, key: u64, channel: CorrChannel) -> usize {
        let slot = (key as usize) & self.corr_mask;
        slot * CorrChannel::COUNT + channel.index()
    }

    /// The `channel` correction value in the slot keyed by `key`.
    pub fn correction_get(&self, key: u64, channel: CorrChannel) -> i32 {
        self.correction[self.corr_index(key, channel)].load(Ordering::Relaxed) as i32
    }

    /// Gravity-update the `channel` entry in the slot keyed by `key`.
    pub fn correction_update(&self, key: u64, channel: CorrChannel, bonus: i32) {
        apply_gravity_atomic(
            &self.correction[self.corr_index(key, channel)],
            bonus,
            CORRECTION_HISTORY_D,
        );
    }

    /// The plane keyed by `pawn_key`: `(pawn_key >> 1) & pawn_mask`. The shift
    /// drops bit zero, the side to move, so both sides share a plane.
    fn pawn_plane_index(&self, pawn_key: u64) -> usize {
        ((pawn_key >> 1) as usize) & self.pawn_mask
    }

    /// Flat index of the `[pc][to]` entry in the plane keyed by `pawn_key`.
    fn pawn_index(&self, pawn_key: u64, pc: Piece, to: Square) -> usize {
        self.pawn_plane_index(pawn_key) * PAWN_SLOT_LEN + piece_to_offset(pc, to)
    }

    /// The pawn-structure bonus for piece `pc` moving to `to` in the plane keyed
    /// by `pawn_key`.
    pub fn pawn_get(&self, pawn_key: u64, pc: Piece, to: Square) -> i32 {
        self.pawn[self.pawn_index(pawn_key, pc, to)].load(Ordering::Relaxed) as i32
    }

    /// The `[pc][to]` plane keyed by `pawn_key` (`pawn_entry(pos)`).
    pub fn pawn_plane(&self, pawn_key: u64) -> PieceToPlane<'_> {
        let plane = self.pawn_plane_index(pawn_key);
        PieceToPlane(&self.pawn.as_chunks::<PAWN_SLOT_LEN>().0[plane])
    }

    /// Gravity-update the `[pc][to]` entry in the plane keyed by `pawn_key`.
    pub fn pawn_update(&self, pawn_key: u64, pc: Piece, to: Square, bonus: i32) {
        apply_gravity_atomic(
            &self.pawn[self.pawn_index(pawn_key, pc, to)],
            bonus,
            PAWN_HISTORY_D,
        );
    }
}

/// `CorrectionHistory<Continuation>`: a `[pc][to]` table whose every cell is
/// itself a `[pc][to]` table. The outer pair selects a *plane*, the inner
/// indexes within it, and [`Self::SENTINEL_PLANE`] is the reference's default
/// for pre-root search-stack cells.
pub struct ContinuationCorrectionHistory {
    /// Flat over `[plane][inner_pc][inner_to]`, with the inner dimensions fixed
    /// so that each access carries a compile-time length.
    table:
        Box<[[[i16; SQ_NB]; PIECE_NB]; ContinuationCorrectionHistory::NUM_PLANES], LargePageAlloc>,
}

impl Default for ContinuationCorrectionHistory {
    fn default() -> Self {
        Self {
            table: zeroed_box(),
        }
    }
}

impl ContinuationCorrectionHistory {
    /// Number of outer planes.
    const NUM_PLANES: usize = PIECE_NB * SQ_NB;
    /// The `[NO_PIECE][0]` sentinel plane, which this port's dense piece
    /// encoding places at index `0`.
    pub const SENTINEL_PLANE: usize = 0;

    /// A fresh, zero-filled table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `6`.
    pub fn fill(&mut self, v: i16) {
        self.table
            .iter_mut()
            .flatten()
            .flatten()
            .for_each(|e| *e = v);
    }

    /// The plane index selected by the outer `[pc][to]`.
    pub fn plane_index(pc: Piece, to: Square) -> usize {
        piece_code(pc) * SQ_NB + to.index() as usize
    }

    /// The inner `[pc][to]` value in `plane`.
    pub fn get_at(&self, plane: usize, pc: Piece, to: Square) -> i32 {
        self.table[plane][piece_code(pc)][to.index() as usize] as i32
    }

    /// Gravity-update the inner `[pc][to]` entry in `plane`.
    pub fn update_at(&mut self, plane: usize, pc: Piece, to: Square, bonus: i32) {
        let cell = &mut self.table[plane][piece_code(pc)][to.index() as usize];
        *cell = apply_gravity(*cell, bonus, CORRECTION_HISTORY_D);
    }
}

/// The `continuationHistory`: planes keyed by `(in_check, capture,
/// moved_piece, to)`, each a `[pc][to]` plane. A search stack cell points at
/// one such plane, and the update primitives write the current move's
/// `[pc][to]` within it.
///
/// It lives in [`SharedHistories`], so its entries are atomic and its methods
/// take `&self`; updates race exactly as `apply_gravity_atomic` describes.
pub struct ContinuationHistory {
    /// Flat over `[plane][inner_pc][inner_to]`.
    table: Box<[AtomicI16], LargePageAlloc>,
}

impl Default for ContinuationHistory {
    fn default() -> Self {
        Self {
            table: zeroed_slice(Self::NUM_PLANES * Self::PLANE_LEN),
        }
    }
}

impl ContinuationHistory {
    /// Entries per plane.
    const PLANE_LEN: usize = PIECE_TO_PLANE_LEN;
    /// Plane count, over `[in_check][capture][pc][to]`.
    const NUM_PLANES: usize = 2 * 2 * PIECE_NB * SQ_NB;

    /// A fresh, zero-filled table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `-553`.
    pub fn fill(&self, v: i16) {
        for e in self.table.iter() {
            e.store(v, Ordering::Relaxed);
        }
    }

    /// The plane index selected by `(in_check, capture, pc, to)`.
    pub fn plane_index(in_check: bool, capture: bool, pc: Piece, to: Square) -> usize {
        let ic = in_check as usize;
        let cap = capture as usize;
        ((ic * 2 + cap) * PIECE_NB + piece_code(pc)) * SQ_NB + to.index() as usize
    }

    fn cell(plane: usize, pc: Piece, to: Square) -> usize {
        plane * Self::PLANE_LEN + piece_to_offset(pc, to)
    }

    /// The inner `[pc][to]` value in `plane`.
    pub fn get_at(&self, plane: usize, pc: Piece, to: Square) -> i32 {
        self.table[Self::cell(plane, pc, to)].load(Ordering::Relaxed) as i32
    }

    /// The `[pc][to]` plane at flat index `plane`.
    pub fn plane(&self, plane: usize) -> PieceToPlane<'_> {
        PieceToPlane(&self.table.as_chunks::<{ Self::PLANE_LEN }>().0[plane])
    }

    /// Gravity-update the inner `[pc][to]` entry in `plane`.
    pub fn update_at(&self, plane: usize, pc: Piece, to: Square, bonus: i32) {
        apply_gravity_atomic(
            &self.table[Self::cell(plane, pc, to)],
            bonus,
            CONTINUATION_HISTORY_D,
        );
    }
}

/// `TTMoveHistory`: a single gravity entry.
pub struct TtMoveHistory {
    entry: i16,
}

/// The value the reference's `clear()` gives `ttMoveHistory`.
const TT_MOVE_HISTORY_INIT: i16 = -40;

impl Default for TtMoveHistory {
    fn default() -> Self {
        Self {
            entry: TT_MOVE_HISTORY_INIT,
        }
    }
}

impl TtMoveHistory {
    /// A fresh entry at the reference's init value.
    pub fn new() -> Self {
        Self::default()
    }

    /// The current value.
    pub fn get(&self) -> i32 {
        self.entry as i32
    }

    /// Gravity-update the entry.
    pub fn update(&mut self, bonus: i32) {
        self.entry = apply_gravity(self.entry, bonus, TT_MOVE_HISTORY_D);
    }
}

#[cfg(test)]
mod shared_tests {
    use super::*;
    use attic_state::PieceKind;
    use std::sync::Arc;

    fn bp() -> Piece {
        Piece::new(PieceKind::Pawn, Color::Black)
    }
    fn to() -> Square {
        Square::new(4, 3).unwrap()
    }
    const CHANNELS: [CorrChannel; 4] = [
        CorrChannel::Pawn,
        CorrChannel::Minor,
        CorrChannel::NonPawnWhite,
        CorrChannel::NonPawnBlack,
    ];

    /// Table sizing scales the slot count by `thread_count` for both tables.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn sizing_scales_with_thread_count() {
        for &tc in &[1usize, 2, 4, 8] {
            let sh = SharedHistories::new(tc);
            assert_eq!(sh.thread_count(), tc);
            assert_eq!(sh.correction_slots(), tc * CORRHIST_BASE_SIZE);
            assert_eq!(sh.pawn_slots(), tc * PAWN_HISTORY_BASE_SIZE);
        }
    }

    /// The `thread_count` power-of-two assert.
    #[test]
    #[should_panic(expected = "power of two")]
    fn rejects_non_power_of_two() {
        let _ = SharedHistories::new(3);
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn rejects_zero_thread_count() {
        let _ = SharedHistories::new(0);
    }

    /// Init values: pawn `-1292`, correction `-5`, continuation `-553`, across
    /// distinct slots.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn init_values() {
        let sh = SharedHistories::new(1);
        assert_eq!(sh.pawn_get(0, bp(), to()), -1292);
        assert_eq!(sh.pawn_get(0xFFFF, bp(), to()), -1292);
        let last_plane = ContinuationHistory::plane_index(true, true, bp(), to());
        assert_eq!(sh.continuation().get_at(0, bp(), to()), -553);
        assert_eq!(sh.continuation().get_at(last_plane, bp(), to()), -553);
        for &ch in &CHANNELS {
            assert_eq!(sh.correction_get(0, ch), -5);
            assert_eq!(sh.correction_get(0x1FFFF, ch), -5);
        }
    }

    /// Bit zero of a key is the side to move: it selects a distinct correction
    /// slot, and is dropped from the pawn-history plane index.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn side_bit_splits_correction_and_not_pawn_history() {
        let sh = SharedHistories::new(1);
        let black = 0x2468u64;
        let white = black | 1;

        let before = sh.correction_get(white, CorrChannel::Pawn);
        sh.correction_update(black, CorrChannel::Pawn, 1_000_000);
        assert_ne!(sh.correction_get(black, CorrChannel::Pawn), before);
        assert_eq!(sh.correction_get(white, CorrChannel::Pawn), before);

        let before = sh.pawn_get(white, bp(), to());
        sh.pawn_update(black, bp(), to(), 1_000_000);
        assert_ne!(sh.pawn_get(white, bp(), to()), before);
    }

    /// Two pawn keys whose plane indices (`key >> 1`) are equal mod the base
    /// size but differ above it must alias at one thread and separate at two.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn pawn_mask_widens_with_thread_count() {
        let key_a = 0u64;
        let key_b = (PAWN_HISTORY_BASE_SIZE as u64) << 1; // plane 8192: equal mod 8192, differ mod 16384

        let one = SharedHistories::new(1);
        let b_before = one.pawn_get(key_b, bp(), to());
        one.pawn_update(key_a, bp(), to(), 1_000_000);
        assert_ne!(
            one.pawn_get(key_b, bp(), to()),
            b_before,
            "thread_count 1: planes 0 and 8192 must coincide"
        );

        let two = SharedHistories::new(2);
        let b_before = two.pawn_get(key_b, bp(), to());
        two.pawn_update(key_a, bp(), to(), 1_000_000);
        assert_ne!(
            two.pawn_get(key_a, bp(), to()),
            b_before,
            "thread_count 2: the updated plane still moved"
        );
        assert_eq!(
            two.pawn_get(key_b, bp(), to()),
            b_before,
            "thread_count 2: planes 0 and 8192 must be distinct"
        );
    }

    /// The same widening for the correction table.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn correction_mask_widens_with_thread_count() {
        let key_a = 0u64;
        let key_b = CORRHIST_BASE_SIZE as u64; // 131072

        let one = SharedHistories::new(1);
        let b_before = one.correction_get(key_b, CorrChannel::Pawn);
        one.correction_update(key_a, CorrChannel::Pawn, 1_000_000);
        assert_ne!(
            one.correction_get(key_b, CorrChannel::Pawn),
            b_before,
            "thread_count 1: correction keys 0 and 131072 share a slot"
        );

        let two = SharedHistories::new(2);
        let b_before = two.correction_get(key_b, CorrChannel::Pawn);
        two.correction_update(key_a, CorrChannel::Pawn, 1_000_000);
        assert_ne!(two.correction_get(key_a, CorrChannel::Pawn), b_before);
        assert_eq!(
            two.correction_get(key_b, CorrChannel::Pawn),
            b_before,
            "thread_count 2: correction keys 0 and 131072 are in distinct slots"
        );
    }

    /// Two threads racing the unguarded load-modify-store on one entry are free
    /// of undefined behaviour (miri's race detector checks this; the full
    /// tables are too large for it), and the entry stays within `[-D, D]`.
    #[test]
    fn racing_gravity_updates_are_data_race_free() {
        let cell = Arc::new(AtomicI16::new(-523));
        let handles = Vec::from_fn(2, |t| {
            let cell = Arc::clone(&cell);
            std::thread::spawn(move || {
                for i in 0..50 {
                    let bonus = if (i + t) % 2 == 0 { 9000 } else { -7000 };
                    apply_gravity_atomic(&cell, bonus, CONTINUATION_HISTORY_D);
                }
            })
        });
        for h in handles {
            h.join().expect("update thread must not panic");
        }
        let v = cell.load(Ordering::Relaxed) as i32;
        assert!(v.abs() <= CONTINUATION_HISTORY_D, "value {v} exceeds D");
    }

    /// Atomicity smoke: two threads hammering the same entry with `<<` terminates
    /// and leaves a value within `[-D, D]` (the reference accepts lost updates but
    /// the gravity bound always holds —).
    #[test]
    #[cfg_attr(miri, ignore)]
    fn concurrent_updates_terminate_within_limit() {
        let sh = Arc::new(SharedHistories::new(2));
        let key = 12_345u64;
        let handles = Vec::from_fn(2, |t| {
            let sh = Arc::clone(&sh);
            std::thread::spawn(move || {
                for i in 0..20_000 {
                    let bonus = if (i + t) % 2 == 0 { 5000 } else { -5000 };
                    sh.pawn_update(key, bp(), to(), bonus);
                    sh.correction_update(key, CorrChannel::Minor, bonus);
                    sh.continuation().update_at(7, bp(), to(), bonus);
                }
            })
        });
        for h in handles {
            h.join().expect("update thread must not panic");
        }
        let pv = sh.pawn_get(key, bp(), to());
        assert!(pv.abs() <= PAWN_HISTORY_D, "pawn value {pv} exceeds D");
        let cv = sh.correction_get(key, CorrChannel::Minor);
        assert!(
            cv.abs() <= CORRECTION_HISTORY_D,
            "correction value {cv} exceeds D"
        );
        let nv = sh.continuation().get_at(7, bp(), to());
        assert!(
            nv.abs() <= CONTINUATION_HISTORY_D,
            "continuation value {nv} exceeds D"
        );
    }
}
