//! History-table **update** machinery, ported from the reference's
//! `update_all_stats`, `update_quiet_histories`,
//! `update_continuation_histories` and `update_correction_history`, which the
//! line numbers in the comments below point into.
//!
//! These functions are decoupled from the search body: they take a
//! [`WorkerHistories`] bundle and a slice of [`SearchStackCell`]s, with the
//! reference's `(ss-N)->continuationHistory` pointers modelled as flat indices.

use std::sync::Arc;

use attic_state::{Color, LazyThreats, Move, Piece, Position, Square};
use attic_storage::Value;

use crate::history::{
    ButterflyHistory, CapturePieceToHistory, ContinuationCorrectionHistory, ContinuationHistory,
    CorrChannel, LOW_PLY_HISTORY_SIZE, LowPlyHistory, SharedHistories, TtMoveHistory,
};

/// Reference `clear()` init constants.
const MAIN_HISTORY_INIT: i16 = -5;
const CAPTURE_HISTORY_INIT: i16 = -731;
const CONTINUATION_CORRECTION_INIT: i16 = 5;
/// The pawn-history and continuation-history inits are applied by
/// [`SharedHistories::new`] instead.
#[cfg(test)]
const PAWN_HISTORY_INIT: i16 = -1292;
#[cfg(test)]
const CONTINUATION_INIT: i16 = -553;

/// Capacity of a searched-move list (`SEARCHEDLIST_CAPACITY`).
pub const SEARCHED_LIST_CAPACITY: usize = 32;

/// A fixed-capacity list of the moves tried at a node (`SearchedList`). Inline,
/// so that it costs no per-node heap allocation; the search only pushes while
/// the move count is under capacity.
#[derive(Clone)]
pub struct SearchedList {
    moves: [Move; SEARCHED_LIST_CAPACITY],
    len: usize,
}

impl Default for SearchedList {
    fn default() -> Self {
        SearchedList {
            moves: [Move::none(); SEARCHED_LIST_CAPACITY],
            len: 0,
        }
    }
}

impl SearchedList {
    /// A new, empty list.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append `mv`. The caller guarantees at most [`SEARCHED_LIST_CAPACITY`]
    /// pushes per node, as the reference's bounded `push_back` does.
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < SEARCHED_LIST_CAPACITY, "searched list overflow");
        self.moves[self.len] = mv;
        self.len += 1;
    }

    /// The pushed moves in order.
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

/// The full set of history tables an update touches: the per-worker ones, plus
/// a handle to the node-shared correction, pawn and continuation tables. At a
/// thread count of 1 the shared ones are byte-identical to per-worker copies,
/// so single-thread search is unaffected by the sharing.
pub struct WorkerHistories {
    /// `mainHistory[us][move.raw16]` (init `0`).
    pub main: ButterflyHistory,
    /// `lowPlyHistory[ply][move.raw16]`. The reference's `clear()` leaves this
    /// alone, refilling it per `go` instead, so this bundle leaves it zero.
    pub low_ply: LowPlyHistory,
    /// `captureHistory[pc][to][captured type]` (init `-731`).
    pub capture: CapturePieceToHistory,
    /// `continuationCorrectionHistory[pc][to]` planes (init `5`).
    pub continuation_correction: ContinuationCorrectionHistory,
    /// `ttMoveHistory` — a single gravity entry (init `0`).
    pub tt_move: TtMoveHistory,
    /// The node-shared `correctionHistory`, `pawnHistory` and
    /// `continuationHistory`, so that an interior update on one worker is
    /// visible to every worker on the node.
    pub shared: Arc<SharedHistories>,
}

impl Default for WorkerHistories {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkerHistories {
    /// A fresh bundle with its own single-thread [`SharedHistories`] and the
    /// reference `clear()` init values. The multi-thread path uses
    /// [`Self::with_shared`] instead.
    pub fn new() -> Self {
        Self::with_shared(Arc::new(SharedHistories::new(1)))
    }

    /// A fresh bundle of per-worker tables attached to the given node-shared
    /// ones.
    pub fn with_shared(shared: Arc<SharedHistories>) -> Self {
        let mut main = ButterflyHistory::new();
        main.fill(MAIN_HISTORY_INIT);
        let mut capture = CapturePieceToHistory::new();
        capture.fill(CAPTURE_HISTORY_INIT);
        let mut continuation_correction = ContinuationCorrectionHistory::new();
        continuation_correction.fill(CONTINUATION_CORRECTION_INIT);
        Self {
            main,
            low_ply: LowPlyHistory::new(),
            capture,
            continuation_correction,
            tt_move: TtMoveHistory::new(),
            shared,
        }
    }

    /// Swap in a different node's shared tables, leaving the per-worker ones
    /// untouched — what a pool rebuild needs, the coordinator's game-scoped
    /// per-worker tables having to survive it.
    pub fn set_shared(&mut self, shared: Arc<SharedHistories>) {
        self.shared = shared;
    }

    /// `continuationHistory[in_check][capture][pc][to]` planes (init `-553`),
    /// the node-shared table.
    #[inline]
    pub fn continuation(&self) -> &ContinuationHistory {
        self.shared.continuation()
    }
}

/// One cell of the search stack. `cont_hist` and `cont_corr` are the flat plane
/// indices the reference stores as *pointers*; both default to the pre-root
/// sentinel plane.
#[derive(Clone, Debug)]
pub struct SearchStackCell {
    /// `ss->currentMove` — the move played from this ply. A null move counts as
    /// not-`is_ok`.
    pub current_move: Move,
    /// `ss->inCheck` — whether the side to move at this ply is in check.
    pub in_check: bool,
    /// `ss->ttHit` — whether the TT probe at this ply hit.
    pub tt_hit: bool,
    /// `ss->ttPv` — whether this ply is on a TT principal variation. Persistent
    /// across probes.
    pub tt_pv: bool,
    /// `ss->moveCount` — moves tried at this ply.
    pub move_count: i32,
    /// `ss->statScore` — the reference default is `0`.
    pub stat_score: i32,
    /// `ss->captureToAttacked` — whether this ply's move captured on a square
    /// the opponent attacked before the move.
    pub capture_to_attacked: bool,
    /// `ss->ply` — distance from the search root.
    pub ply: i32,
    /// `ss->staticEval` — the corrected static evaluation at this ply, read
    /// across plies by the improving, hindsight and fail-low logic.
    pub static_eval: Value,
    /// `ss->reduction` — the reduction applied to this ply's move.
    pub reduction: i32,
    /// `ss->cutoffCnt` — how many beta cutoffs happened at this ply.
    pub cutoff_cnt: i32,
    /// `ss->priorNMPFailHigh` — how many null-move searches failed high at
    /// this ply since the parent node last reset it.
    pub prior_nmp_fail_high: i32,
    /// `ss->excludedMove` — the singular-extension excluded move.
    pub excluded_move: Move,
    /// `ss->followPV` — whether this ply follows the previous iteration's PV.
    pub follow_pv: bool,
    /// `ss->pv` — the principal variation collected from this ply.
    pub pv: Vec<Move>,
    /// Plane index into [`ContinuationHistory`] this cell points at
    /// (`ss->continuationHistory`).
    pub cont_hist: usize,
    /// Plane index into [`ContinuationCorrectionHistory`] this cell points at
    /// (`ss->continuationCorrectionHistory`).
    pub cont_corr: usize,
}

impl Default for SearchStackCell {
    fn default() -> Self {
        Self {
            current_move: Move::none(),
            in_check: false,
            tt_hit: false,
            tt_pv: false,
            move_count: 0,
            stat_score: 0,
            capture_to_attacked: false,
            ply: 0,
            static_eval: 32002,
            reduction: 0,
            cutoff_cnt: 0,
            prior_nmp_fail_high: 0,
            excluded_move: Move::none(),
            follow_pv: false,
            pv: Vec::new(),
            cont_hist: 0,
            cont_corr: ContinuationCorrectionHistory::SENTINEL_PLANE,
        }
    }
}

/// Plies-and-weights for [`update_continuation_histories`]:
/// `{1:511, 2:345, 3:151, 4:257, 6:203}`. Ply 5 is not updated.
const CONTHIST_BONUSES: [(usize, i32); 5] = [(1, 511), (2, 345), (3, 151), (4, 257), (6, 203)];

/// Continuation-history consistency multipliers (`CMHCMultipliers`), indexed by
/// how many of the planes updated so far, the current one included, held a
/// positive value before the update.
const CMHC_MULTIPLIERS: [i32; 6] = [95, 98, 113, 108, 123, 119];

/// A *plain* capture test (`Position::capture`): a non-drop landing on an
/// occupied square. In this engine `capture_stage == capture`, so this is the
/// exact predicate `update_all_stats` uses.
fn is_capture(pos: &Position, m: Move) -> bool {
    !m.is_drop() && pos.board().get(m.to_sq()).is_some()
}

/// `update_continuation_histories(ss, pc, to, bonus)`: fold `bonus` into the
/// continuation planes of the previous plies formed with the current
/// `(pc, to)`.
///
/// `ss` is the index of the *current* cell in `stack`; `(ss - i)` cells are
/// earlier plies. Each write is guarded by `(ss - i)->currentMove` being an ok
/// move; the `i > 2` plies are skipped entirely when the current cell is in
/// check. Each write is scaled by a multiplier that grows with the number of
/// positive entries met so far ([`CMHC_MULTIPLIERS`]). The caller must ensure
/// `ss >= 6` so `stack[ss - i]` is in range (the reference guarantees this with
/// its `stack + 7` sentinel base).
pub fn update_continuation_histories(
    hist: &mut WorkerHistories,
    stack: &[SearchStackCell],
    ss: usize,
    pc: Piece,
    to: Square,
    bonus: i32,
) {
    let in_check = stack[ss].in_check;
    let mut positive_count = 0;
    for (i, weight) in CONTHIST_BONUSES {
        // Only update the first 2 continuation histories if we are in check.
        if in_check && i > 2 {
            break;
        }
        let prev = &stack[ss - i];
        if prev.current_move.is_ok() {
            if hist.continuation().get_at(prev.cont_hist, pc, to) > 0 {
                positive_count += 1;
            }
            let multiplier = CMHC_MULTIPLIERS[positive_count];
            let value = bonus * weight * multiplier / 65536 + 73 * (i < 2) as i32;
            hist.continuation().update_at(prev.cont_hist, pc, to, value);
        }
    }
}

/// `update_quiet_histories(pos, ss, w, move, bonus)`: the reference's
/// quiet-move heuristic bump. `ss` is the current cell index in `stack`.
pub fn update_quiet_histories(
    hist: &mut WorkerHistories,
    pos: &Position,
    stack: &[SearchStackCell],
    ss: usize,
    m: Move,
    bonus: i32,
) {
    let us = pos.side_to_move();
    hist.main.update(us, m, bonus);

    let ply = stack[ss].ply;
    if (ply as usize) < LOW_PLY_HISTORY_SIZE {
        hist.low_ply.update(ply as usize, m, bonus * 734 / 1024);
    }

    // `pos.moved_piece(move)` is `moved_piece_after` in this engine.
    let moved = m.moved_piece_after();
    update_continuation_histories(hist, stack, ss, moved, m.to_sq(), bonus * 795 / 1024);

    // Asymmetric pawn-history bump: 1056/1024 of a bonus above -5, 423/1024 of
    // anything lower.
    let pawn_bonus = bonus * (if bonus > -5 { 1056 } else { 423 }) / 1024;
    hist.shared
        .pawn_update(pos.pawn_key(), moved, m.to_sq(), pawn_bonus);
}

/// `update_all_stats(...)`: the post-search history-statistics update run when
/// a best move is found.
///
/// `ss` is the current cell index in `stack` (`ss >= 7`, so the refutation
/// penalty's `update_continuation_histories(ss - 1, …)` stays in range).
/// `prev_sq` is the previous move's destination (`None` for `SQ_NONE`).
/// `prior_capture` mirrors `pos.captured_piece() != NO_PIECE` — whether the
/// move that reached this node captured. It is a caller argument because this
/// module does not model the Position's captured-piece stack. The best move's
/// bonus grows with the number of moves searched at the node.
#[allow(clippy::too_many_arguments)]
pub fn update_all_stats(
    hist: &mut WorkerHistories,
    pos: &Position,
    stack: &[SearchStackCell],
    ss: usize,
    best_move: Move,
    prev_sq: Option<Square>,
    quiets_searched: &[Move],
    captures_searched: &[Move],
    depth: i32,
    tt_move: Move,
    prior_capture: bool,
    threats: &mut LazyThreats,
) {
    let moved_piece = best_move.moved_piece_after();

    let mut bonus = (133 * depth - 85).min(1379)
        + 378 * (best_move == tt_move) as i32
        + 38 * stack[ss - 1].stat_score / 1024;
    let malus = (968 * depth - 235).min(2244);

    // The reference multiplies in `u64`: a negative bonus wraps, so the
    // quotient rounds toward minus infinity, and the cast back keeps the low
    // 32 bits.
    let searched = (quiets_searched.len() + captures_searched.len()) as u64;
    bonus += ((bonus as u64).wrapping_mul(searched) / 256) as i32;

    if !is_capture(pos, best_move) {
        update_quiet_histories(hist, pos, stack, ss, best_move, bonus * 903 / 1024);

        // Decrease stats for all non-best quiet moves.
        let mut actual_malus = malus * 1168 / 1024;
        for &mv in quiets_searched {
            actual_malus = actual_malus * 922 / 1024;
            update_quiet_histories(hist, pos, stack, ss, mv, -actual_malus);
        }
    } else if let Some(captured) = pos.board().get(best_move.to_sq()) {
        // Increase stats for the best move when it was a capture. A capture's
        // destination is always occupied, so the `if let` never falls through;
        // it just keeps the site panic-free instead of an `expect`.
        let to = best_move.to_sq();
        let attacked = threats.get(pos).attacks(to);
        hist.capture
            .update(moved_piece, to, attacked, captured, bonus * 1423 / 1024);
    }

    // Extra penalty for a quiet early move that was not a TT move in the
    // previous ply when it gets refuted.
    if let Some(prev_sq) = prev_sq
        && stack[ss - 1].move_count == 1 + stack[ss - 1].tt_hit as i32
        && !prior_capture
        && let Some(prev_piece) = pos.board().get(prev_sq)
    {
        update_continuation_histories(
            hist,
            stack,
            ss - 1,
            prev_piece,
            prev_sq,
            -malus * 704 / 1024,
        );
    }

    // Decrease stats for all non-best capture moves.
    for &mv in captures_searched {
        let moved = mv.moved_piece_after();
        if let Some(captured) = pos.board().get(mv.to_sq()) {
            let attacked = threats.get(pos).attacks(mv.to_sq());
            hist.capture
                .update(moved, mv.to_sq(), attacked, captured, -malus * 1380 / 1024);
        }
    }
}

/// `update_correction_history(pos, ss, w, bonus)`: fold `bonus` into the
/// correction channels. `ss` is the current cell index in `stack` (`ss >= 6`).
pub fn update_correction_history(
    hist: &mut WorkerHistories,
    pos: &Position,
    stack: &[SearchStackCell],
    ss: usize,
    bonus: i32,
) {
    hist.shared
        .correction_update(pos.pawn_key(), CorrChannel::Pawn, bonus);
    hist.shared
        .correction_update(pos.minor_piece_key(), CorrChannel::Minor, bonus * 144 / 128);
    hist.shared.correction_update(
        pos.non_pawn_key(Color::White),
        CorrChannel::NonPawnWhite,
        bonus * 179 / 128,
    );
    hist.shared.correction_update(
        pos.non_pawn_key(Color::Black),
        CorrChannel::NonPawnBlack,
        bonus * 179 / 128,
    );

    let m = stack[ss - 1].current_move;
    if m.is_ok() {
        let to = m.to_sq();
        if let Some(pc) = pos.board().get(to) {
            hist.continuation_correction.update_at(
                stack[ss - 2].cont_corr,
                pc,
                to,
                bonus * 124 / 128,
            );
            hist.continuation_correction.update_at(
                stack[ss - 4].cont_corr,
                pc,
                to,
                bonus * 70 / 128,
            );
            hist.continuation_correction.update_at(
                stack[ss - 6].cont_corr,
                pc,
                to,
                bonus * 32 / 128,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::{
        CAPTURE_HISTORY_D, CONTINUATION_HISTORY_D, CORRECTION_HISTORY_D, MAIN_HISTORY_D,
        PAWN_HISTORY_D, apply_gravity,
    };
    use attic_state::{Move, PieceKind, Square, parse_sfen};

    // ---- gravity primitive ------------------------------------------------

    /// A small deterministic xorshift64*, keeping these tests dependency-free
    /// and deterministic.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
    }

    #[test]
    fn gravity_never_exceeds_d_over_random_walk() {
        // Property: repeatedly applying random bonuses keeps |entry| <= D.
        for &d in &[
            MAIN_HISTORY_D,
            CAPTURE_HISTORY_D,
            CONTINUATION_HISTORY_D,
            PAWN_HISTORY_D,
            CORRECTION_HISTORY_D,
        ] {
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ d as u64);
            let mut entry: i16 = 0;
            for _ in 0..5000 {
                // Bonuses spanning well beyond [-D, D] to exercise the clamp.
                let bonus = (rng.next() as i64 % (4 * d as i64 + 1) - 2 * d as i64) as i32;
                entry = apply_gravity(entry, bonus, d);
                assert!(
                    (entry as i32).abs() <= d,
                    "entry {entry} exceeded D={d} after bonus",
                );
            }
        }
    }

    #[test]
    fn gravity_bonus_equal_to_d_pins_entry_to_d() {
        // bonus == D ⇒ entry becomes exactly D (regardless of prior value):
        //   val + D - val*D/D == val + D - val == D.
        for &d in &[MAIN_HISTORY_D, CONTINUATION_HISTORY_D, CORRECTION_HISTORY_D] {
            for &start in &[-d as i16 as i32, -37, 0, 91, d] {
                let e = apply_gravity(start as i16, d, d);
                assert_eq!(e as i32, d, "bonus=D must pin entry to D (start {start})");
                let e = apply_gravity(start as i16, -d, d);
                assert_eq!(
                    e as i32, -d,
                    "bonus=-D must pin entry to -D (start {start})"
                );
            }
        }
    }

    #[test]
    fn gravity_hand_computed_sequence() {
        // D = 1024. Start at 0.
        //   << 512:  0 + 512 - 0        = 512
        //   << 512:  512 + 512 - 512*512/1024 = 1024 - 256 = 768
        //   << -256: 768 - 256 - 768*256/1024 = 512 - 192 = 320
        let d = 1024;
        let mut e = 0i16;
        e = apply_gravity(e, 512, d);
        assert_eq!(e, 512);
        e = apply_gravity(e, 512, d);
        assert_eq!(e, 768);
        e = apply_gravity(e, -256, d);
        assert_eq!(e, 320);
    }

    #[test]
    fn gravity_clamps_out_of_range_bonus() {
        // bonus far above D is clamped to D before the update, so from 0 it
        // still pins to D.
        assert_eq!(apply_gravity(0, 1_000_000, 1024) as i32, 1024);
        assert_eq!(apply_gravity(0, -1_000_000, 1024) as i32, -1024);
    }

    // ---- WorkerHistories init/clear under the large-page allocation -------

    #[test]
    #[cfg_attr(miri, ignore)]
    fn worker_histories_new_applies_reference_init_values() {
        // The tables live on the shared huge-page allocator; this pins that the
        // `clear()`-init values a fresh bundle exposes are byte-for-byte the
        // reference constants across every table, i.e. that the allocation path
        // does not disturb them. A representative index per table is sampled
        // (uniform fills make any index representative).
        let hist = WorkerHistories::new();

        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let bs = Piece::new(PieceKind::Silver, Color::White);
        let to = Square::new(4, 3).unwrap();
        let m = Move::make(Square::new(4, 4).unwrap(), to, bp);

        // mainHistory init -5 (both a low and a high index).
        assert_eq!(hist.main.get(Color::Black, m), MAIN_HISTORY_INIT as i32);
        assert_eq!(hist.main.get(Color::White, m), MAIN_HISTORY_INIT as i32);
        // lowPlyHistory left zero by clear() (per-`go` fill is elsewhere).
        assert_eq!(hist.low_ply.get(0, m), 0);
        assert_eq!(hist.low_ply.get(LOW_PLY_HISTORY_SIZE - 1, m), 0);
        // captureHistory init -731 (occupied-victim and empty-victim slots).
        assert_eq!(
            hist.capture.get(bs, to, false, bp),
            CAPTURE_HISTORY_INIT as i32
        );
        assert_eq!(
            hist.capture.get_empty(bs, to, false),
            CAPTURE_HISTORY_INIT as i32
        );
        // pawnHistory init -1292, across distinct pawn-key planes.
        assert_eq!(hist.shared.pawn_get(0, bs, to), PAWN_HISTORY_INIT as i32);
        assert_eq!(
            hist.shared.pawn_get(0xFFFF, bs, to),
            PAWN_HISTORY_INIT as i32
        );
        // continuationHistory init -553, across distinct planes.
        assert_eq!(
            hist.continuation().get_at(0, bs, to),
            CONTINUATION_INIT as i32
        );
        let last_plane = ContinuationHistory::plane_index(true, true, bs, to);
        assert_eq!(
            hist.continuation().get_at(last_plane, bs, to),
            CONTINUATION_INIT as i32
        );
        // correctionHistory init -5 across all four channels, both sides' slots.
        for &ch in &[
            CorrChannel::Pawn,
            CorrChannel::Minor,
            CorrChannel::NonPawnWhite,
            CorrChannel::NonPawnBlack,
        ] {
            for key in [0, 1, 0xFFFF, 0x1FFFF] {
                assert_eq!(hist.shared.correction_get(key, ch), -5);
            }
        }
        // continuationCorrectionHistory init 6, sentinel and a deep plane.
        assert_eq!(
            hist.continuation_correction.get_at(
                ContinuationCorrectionHistory::SENTINEL_PLANE,
                bs,
                to
            ),
            CONTINUATION_CORRECTION_INIT as i32,
        );
        let deep = ContinuationCorrectionHistory::plane_index(bs, to);
        assert_eq!(
            hist.continuation_correction.get_at(deep, bs, to),
            CONTINUATION_CORRECTION_INIT as i32,
        );
        // ttMoveHistory init -40.
        assert_eq!(hist.tt_move.get(), -40);
    }

    // ---- node sharing of the continuation history -------------------------

    /// A cell pair whose `(ss-1)` cell has an ok move and points at `plane`.
    fn one_prev_ply_stack(plane: usize) -> Vec<SearchStackCell> {
        let mut stack = fresh_stack(8);
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        stack[6].current_move =
            Move::make(Square::new(0, 6).unwrap(), Square::new(0, 5).unwrap(), bp);
        stack[6].cont_hist = plane;
        stack
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn continuation_update_is_seen_by_a_worker_of_the_same_node() {
        let shared = Arc::new(SharedHistories::new(2));
        let mut a = WorkerHistories::with_shared(Arc::clone(&shared));
        let b = WorkerHistories::with_shared(shared);
        let stack = one_prev_ply_stack(9);
        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();

        update_continuation_histories(&mut a, &stack, 7, pc, to, 1000);

        let after = a.continuation().get_at(9, pc, to);
        assert_ne!(after, CONTINUATION_INIT as i32);
        assert_eq!(b.continuation().get_at(9, pc, to), after);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn continuation_update_is_not_seen_by_a_worker_of_another_node() {
        let mut a = WorkerHistories::with_shared(Arc::new(SharedHistories::new(1)));
        let b = WorkerHistories::with_shared(Arc::new(SharedHistories::new(1)));
        let stack = one_prev_ply_stack(9);
        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();

        update_continuation_histories(&mut a, &stack, 7, pc, to, 1000);

        assert_ne!(a.continuation().get_at(9, pc, to), CONTINUATION_INIT as i32);
        assert_eq!(b.continuation().get_at(9, pc, to), CONTINUATION_INIT as i32);
    }

    /// Per-worker tables stay private while the continuation table is shared.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn per_worker_tables_stay_private_on_a_shared_node() {
        let shared = Arc::new(SharedHistories::new(2));
        let mut a = WorkerHistories::with_shared(Arc::clone(&shared));
        let b = WorkerHistories::with_shared(shared);
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let m = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);

        a.main.update(Color::Black, m, 1000);

        assert_ne!(a.main.get(Color::Black, m), MAIN_HISTORY_INIT as i32);
        assert_eq!(b.main.get(Color::Black, m), MAIN_HISTORY_INIT as i32);
    }

    // ---- fixtures for the update-function scenarios -----------------------

    /// A two-king board plus a black pawn on 5e, black to move — a simple,
    /// fully-determined position for the quiet/correction scenarios.
    fn simple_pos() -> Position {
        parse_sfen("4k4/9/9/9/4P4/9/9/9/4K4 b - 1").unwrap()
    }

    /// A minimal stack with `base` sentinel cells before the working cell, all
    /// defaulted. Returns the vector; index `base` is the "current" cell.
    fn fresh_stack(len: usize) -> Vec<SearchStackCell> {
        vec![SearchStackCell::default(); len]
    }

    // ---- update_continuation_histories ------------------------------------

    #[test]
    #[cfg_attr(miri, ignore)]
    fn continuation_histories_writes_expected_cells() {
        // A stack where (ss-1)..(ss-6) all have distinct ok currentMoves and
        // distinct continuation planes, current cell NOT in check. Verify each
        // weighted plane receives the bonus with the +73 only on i==1, and
        // that plane 5 carries no weight. Every entry starts negative, so the
        // multiplier stays at its first value.
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);

        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        let dummy = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), pawn);
        // Give each of the six previous plies an ok move and a unique plane.
        for i in 1..=6 {
            stack[ss - i].current_move = dummy;
            stack[ss - i].cont_hist = i; // distinct planes 1..=6
        }
        stack[ss].in_check = false;

        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        let bonus = 1000;

        // Pre-values are all the -553 continuation init.
        let pre: Vec<i32> = (1..=6)
            .map(|i| hist.continuation().get_at(i, pc, to))
            .collect();

        update_continuation_histories(&mut hist, &stack, ss, pc, to, bonus);

        for (i, weight) in CONTHIST_BONUSES {
            let write = bonus * weight * 95 / 65536 + 73 * (i < 2) as i32;
            let expected = apply_gravity(pre[i - 1] as i16, write, CONTINUATION_HISTORY_D) as i32;
            assert_eq!(
                hist.continuation().get_at(i, pc, to),
                expected,
                "continuation plane {i} mismatch",
            );
        }
        assert_eq!(
            hist.continuation().get_at(5, pc, to),
            CONTINUATION_INIT as i32,
            "plane 5 is not updated"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn continuation_histories_multiplier_counts_positive_entries() {
        // Planes 1 and 3 start positive. The multiplier index counts the
        // positive entries met so far, the current one included: 1 at planes 1
        // and 2, 2 from plane 3 on.
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);
        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        let dummy = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), pawn);
        for i in 1..=6 {
            stack[ss - i].current_move = dummy;
            stack[ss - i].cont_hist = i;
        }
        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        hist.continuation().update_at(1, pc, to, 30000);
        hist.continuation().update_at(3, pc, to, 30000);
        let pre: Vec<i32> = (1..=6)
            .map(|i| hist.continuation().get_at(i, pc, to))
            .collect();
        assert!(pre[0] > 0 && pre[2] > 0 && pre[1] < 0 && pre[3] < 0 && pre[5] < 0);

        let bonus = -700;
        update_continuation_histories(&mut hist, &stack, ss, pc, to, bonus);

        for ((i, weight), multiplier) in CONTHIST_BONUSES.into_iter().zip([98, 98, 113, 113, 113]) {
            let write = bonus * weight * multiplier / 65536 + 73 * (i < 2) as i32;
            assert_eq!(
                hist.continuation().get_at(i, pc, to),
                apply_gravity(pre[i - 1] as i16, write, CONTINUATION_HISTORY_D) as i32,
                "continuation plane {i} mismatch",
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn continuation_histories_skips_deep_plies_when_in_check() {
        // With the current cell in check, only i <= 2 are updated.
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);
        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        let dummy = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), pawn);
        for i in 1..=6 {
            stack[ss - i].current_move = dummy;
            stack[ss - i].cont_hist = i;
        }
        stack[ss].in_check = true;

        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        update_continuation_histories(&mut hist, &stack, ss, pc, to, 1000);

        // Planes 1,2 changed; 3..6 remain at the -553 init.
        assert_ne!(
            hist.continuation().get_at(1, pc, to),
            CONTINUATION_INIT as i32
        );
        assert_ne!(
            hist.continuation().get_at(2, pc, to),
            CONTINUATION_INIT as i32
        );
        for i in 3..=6 {
            assert_eq!(
                hist.continuation().get_at(i, pc, to),
                CONTINUATION_INIT as i32,
                "plane {i} must be untouched in check",
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn continuation_histories_skips_null_prev_moves() {
        // A ply whose currentMove is not ok is skipped.
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);
        // Only (ss-1) has an ok move; the rest keep Move::none().
        let pawn = Piece::new(PieceKind::Pawn, Color::Black);
        stack[ss - 1].current_move =
            Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), pawn);
        stack[ss - 1].cont_hist = 1;

        let pc = Piece::new(PieceKind::Silver, Color::Black);
        let to = Square::new(3, 3).unwrap();
        update_continuation_histories(&mut hist, &stack, ss, pc, to, 1000);

        assert_ne!(
            hist.continuation().get_at(1, pc, to),
            CONTINUATION_INIT as i32
        );
        // Plane 0 (the sentinel the other cells point at) is untouched.
        assert_eq!(
            hist.continuation().get_at(0, pc, to),
            CONTINUATION_INIT as i32
        );
    }

    // ---- update_quiet_histories -------------------------------------------

    #[test]
    #[cfg_attr(miri, ignore)]
    fn quiet_histories_hand_computed() {
        let mut hist = WorkerHistories::new();
        let pos = simple_pos();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);
        stack[ss].ply = 2; // < LOW_PLY_HISTORY_SIZE, so lowPlyHistory updates.
        // Give (ss-1) an ok move + plane so a continuation write lands.
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        stack[ss - 1].current_move =
            Move::make(Square::new(0, 6).unwrap(), Square::new(0, 5).unwrap(), bp);
        stack[ss - 1].cont_hist = 3;

        // The quiet move under test: black pawn 5e->5d (quiet, no capture).
        let mv = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        let bonus = 800;

        let us = pos.side_to_move();
        let pk = pos.pawn_key();
        let moved = mv.moved_piece_after();
        let to = mv.to_sq();

        let main_pre = hist.main.get(us, mv) as i16;
        let low_pre = hist.low_ply.get(2, mv) as i16;
        let pawn_pre = hist.shared.pawn_get(pk, moved, to) as i16;
        let cont_pre = hist.continuation().get_at(3, moved, to) as i16;

        update_quiet_histories(&mut hist, &pos, &stack, ss, mv, bonus);

        assert_eq!(
            hist.main.get(us, mv),
            apply_gravity(main_pre, bonus, MAIN_HISTORY_D) as i32,
        );
        assert_eq!(
            hist.low_ply.get(2, mv),
            apply_gravity(low_pre, bonus * 734 / 1024, MAIN_HISTORY_D) as i32,
        );
        // continuation write uses bonus*795/1024 (+73 since i==1) at plane 3.
        let cont_write = bonus * 795 / 1024 * CONTHIST_BONUSES[0].1 * 95 / 65536 + 73;
        assert_eq!(
            hist.continuation().get_at(3, moved, to),
            apply_gravity(cont_pre, cont_write, CONTINUATION_HISTORY_D) as i32,
        );
        // pawn write: bonus>0 ⇒ *1056/1024.
        assert_eq!(
            hist.shared.pawn_get(pk, moved, to),
            apply_gravity(pawn_pre, bonus * 1056 / 1024, PAWN_HISTORY_D) as i32,
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn quiet_histories_negative_bonus_uses_423_pawn_scale() {
        let mut hist = WorkerHistories::new();
        let pos = simple_pos();
        let ss = 7usize;
        let stack = fresh_stack(ss + 1);
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let mv = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        let bonus = -800;
        let pk = pos.pawn_key();
        let moved = mv.moved_piece_after();
        let to = mv.to_sq();
        let pawn_pre = hist.shared.pawn_get(pk, moved, to) as i16;
        update_quiet_histories(&mut hist, &pos, &stack, ss, mv, bonus);
        assert_eq!(
            hist.shared.pawn_get(pk, moved, to),
            apply_gravity(pawn_pre, bonus * 423 / 1024, PAWN_HISTORY_D) as i32,
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn quiet_histories_small_malus_keeps_the_1056_pawn_scale() {
        // The 423 scale starts at -5; -4 still takes 1056.
        let pos = simple_pos();
        let ss = 7usize;
        let stack = fresh_stack(ss + 1);
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let mv = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        let pk = pos.pawn_key();
        let moved = mv.moved_piece_after();
        let to = mv.to_sq();
        for (bonus, scale) in [(-4, 1056), (-5, 423)] {
            let mut hist = WorkerHistories::new();
            let pawn_pre = hist.shared.pawn_get(pk, moved, to) as i16;
            update_quiet_histories(&mut hist, &pos, &stack, ss, mv, bonus);
            assert_eq!(
                hist.shared.pawn_get(pk, moved, to),
                apply_gravity(pawn_pre, bonus * scale / 1024, PAWN_HISTORY_D) as i32,
                "bonus {bonus}",
            );
        }
    }

    // ---- update_all_stats -------------------------------------------------

    #[test]
    #[cfg_attr(miri, ignore)]
    fn all_stats_capture_best_updates_capture_history() {
        // Black rook on 5e captures a white pawn on 5d. bestMove is a capture,
        // so the capture branch runs: captureHistory[rook][5d][pawn] gets the
        // +bonus*1423/1024 bump; no quiet updates.
        let pos = parse_sfen("4k4/9/9/4p4/4R4/9/9/9/4K4 b - 1").unwrap();
        let mut hist = WorkerHistories::new();
        let ss = 8usize;
        let stack = fresh_stack(ss + 1);

        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let from = Square::new(4, 4).unwrap();
        let to = Square::new(4, 3).unwrap();
        let best = Move::make(from, to, rook);
        let captured = pos.board().get(to).unwrap();
        assert_eq!(captured.kind, PieceKind::Pawn);

        let depth = 6;
        // bestMove != ttMove here (ttMove is none), so the +378 term is 0, and no
        // move was searched besides it: 133 * 6 - 85.
        let bonus = 713;
        assert_eq!(
            (133 * depth - 85).min(1379) + 38 * stack[ss - 1].stat_score / 1024,
            bonus
        );
        let pre = hist.capture.get(rook, to, false, captured) as i16;

        update_all_stats(
            &mut hist,
            &pos,
            &stack,
            ss,
            best,
            None,
            &[],
            &[],
            depth,
            Move::none(),
            false,
            &mut LazyThreats::new(),
        );

        assert_eq!(
            hist.capture.get(rook, to, false, captured),
            apply_gravity(pre, bonus * 1423 / 1024, CAPTURE_HISTORY_D) as i32,
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn all_stats_quiet_best_bumps_best_and_decays_others() {
        // bestMove is a quiet pawn push; one other quiet was searched. The best
        // gets +bonus*903/1024; the other gets the decayed negated malus. The
        // bonus first grows by 1/256 per searched move, rounded toward minus
        // infinity: a negative bonus of -1417 grows by -6, not -5.
        let pos = simple_pos();
        let mut stack = fresh_stack(8 + 1);
        let ss = 8usize;

        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let best = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        // Another quiet: black king step 5i->4i.
        let bk = Piece::new(PieceKind::King, Color::Black);
        let other = Move::make(Square::new(4, 8).unwrap(), Square::new(3, 8).unwrap(), bk);

        let depth = 5;
        let tt_move = best; // bestMove == ttMove ⇒ +378 in the bonus.
        let malus = (968 * depth - 235).min(2244);

        for (stat_score, base_bonus, bonus) in [(0, 958, 958 + 3), (-64000, -1417, -1417 - 6)] {
            stack[ss - 1].stat_score = stat_score;
            assert_eq!(
                (133 * depth - 85).min(1379) + 378 + 38 * stack[ss - 1].stat_score / 1024,
                base_bonus
            );
            let mut hist = WorkerHistories::new();
            let us = pos.side_to_move();
            let best_main_pre = hist.main.get(us, best) as i16;
            let other_main_pre = hist.main.get(us, other) as i16;

            update_all_stats(
                &mut hist,
                &pos,
                &stack,
                ss,
                best,
                None,
                &[other],
                &[],
                depth,
                tt_move,
                false,
                &mut LazyThreats::new(),
            );

            // Best move mainHistory: +bonus*903/1024.
            assert_eq!(
                hist.main.get(us, best),
                apply_gravity(best_main_pre, bonus * 903 / 1024, MAIN_HISTORY_D) as i32,
                "stat_score {stat_score}",
            );
            // The single non-best quiet: actualMalus starts malus*1168/1024,
            // then is decayed *922/1024 once, applied negated.
            let actual_malus = (malus * 1168 / 1024) * 922 / 1024;
            assert_eq!(
                hist.main.get(us, other),
                apply_gravity(other_main_pre, -actual_malus, MAIN_HISTORY_D) as i32,
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn all_stats_non_best_capture_gets_malus() {
        // A non-best capture in capturesSearched gets captureHistory
        // -malus*1380/1024. Best is a quiet so the quiet branch runs for it.
        let pos = parse_sfen("4k4/9/9/4p4/3RR4/9/9/9/4K4 b - 1").unwrap();
        let mut hist = WorkerHistories::new();
        let ss = 8usize;
        let stack = fresh_stack(ss + 1);

        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        // Best: a quiet king move so the quiet branch runs.
        let bk = Piece::new(PieceKind::King, Color::Black);
        let best = Move::make(Square::new(4, 8).unwrap(), Square::new(3, 8).unwrap(), bk);
        let _ = bp;

        // A non-best capture: rook 5e->5d takes the white pawn.
        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let cto = Square::new(4, 3).unwrap();
        let cap = Move::make(Square::new(4, 4).unwrap(), cto, rook);
        let captured = pos.board().get(cto).unwrap();

        let depth = 4;
        let malus = (968 * depth - 235).min(2244);
        let pre = hist.capture.get(rook, cto, false, captured) as i16;

        update_all_stats(
            &mut hist,
            &pos,
            &stack,
            ss,
            best,
            None,
            &[],
            &[cap],
            depth,
            Move::none(),
            false,
            &mut LazyThreats::new(),
        );

        assert_eq!(
            hist.capture.get(rook, cto, false, captured),
            apply_gravity(pre, -malus * 1380 / 1024, CAPTURE_HISTORY_D) as i32,
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn all_stats_capture_on_a_defended_square_updates_the_attacked_slot() {
        // The white gold on 5c defends the pawn on 5d, so the rook's capture
        // lands on an attacked square: only the attacked slot moves.
        let pos = parse_sfen("4k4/9/4g4/4p4/4R4/9/9/9/4K4 b - 1").unwrap();
        let mut hist = WorkerHistories::new();
        let ss = 8usize;
        let stack = fresh_stack(ss + 1);
        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let to = Square::new(4, 3).unwrap();
        let best = Move::make(Square::new(4, 4).unwrap(), to, rook);
        let captured = pos.board().get(to).unwrap();
        assert!(attic_state::Threats::of(&pos).attacks(to));
        let pre_attacked = hist.capture.get(rook, to, true, captured);
        let pre_quiet = hist.capture.get(rook, to, false, captured);

        update_all_stats(
            &mut hist,
            &pos,
            &stack,
            ss,
            best,
            None,
            &[],
            &[],
            6,
            Move::none(),
            false,
            &mut LazyThreats::new(),
        );

        assert_ne!(hist.capture.get(rook, to, true, captured), pre_attacked);
        assert_eq!(hist.capture.get(rook, to, false, captured), pre_quiet);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn all_stats_refutation_penalty_hits_prev_ply_continuation() {
        // prevSq real, (ss-1).moveCount == 1 + ttHit, !priorCapture ⇒ the
        // previous ply's continuation plane is penalised at [piece_on(prevSq)]
        // [prevSq] with -malus*704/1024.
        let pos = simple_pos();
        let mut hist = WorkerHistories::new();
        let ss = 8usize;
        let mut stack = fresh_stack(ss + 1);

        // prevSq = 5e, occupied by the black pawn.
        let prev_sq = Square::new(4, 4).unwrap();
        let prev_piece = pos.board().get(prev_sq).unwrap();

        // (ss-1) is the refuted ply: moveCount 1, ttHit false ⇒ 1 == 1+0.
        stack[ss - 1].move_count = 1;
        stack[ss - 1].tt_hit = false;
        // update_continuation_histories(ss-1, ...) reads (ss-1).in_check and
        // (ss-1-i).currentMove/cont_hist. Give (ss-2) an ok move + plane.
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        stack[ss - 2].current_move =
            Move::make(Square::new(0, 6).unwrap(), Square::new(0, 5).unwrap(), bp);
        stack[ss - 2].cont_hist = 5;

        // Best is a quiet so the quiet branch runs; depth for malus.
        let bk = Piece::new(PieceKind::King, Color::Black);
        let best = Move::make(Square::new(4, 8).unwrap(), Square::new(3, 8).unwrap(), bk);
        let depth = 4;
        let malus = (968 * depth - 235).min(2244);

        // (ss-1) continuation write: pc=prev_piece, to=prev_sq, plane from
        // (ss-2).cont_hist (=5), i==1 weight 511, multiplier 95, +73.
        let pre = hist.continuation().get_at(5, prev_piece, prev_sq) as i16;

        update_all_stats(
            &mut hist,
            &pos,
            &stack,
            ss,
            best,
            Some(prev_sq),
            &[],
            &[],
            depth,
            Move::none(),
            false,
            &mut LazyThreats::new(),
        );

        let write = -malus * 704 / 1024 * CONTHIST_BONUSES[0].1 * 95 / 65536 + 73;
        assert_eq!(
            hist.continuation().get_at(5, prev_piece, prev_sq),
            apply_gravity(pre, write, CONTINUATION_HISTORY_D) as i32,
        );
    }

    // ---- update_correction_history ----------------------------------------

    #[test]
    #[cfg_attr(miri, ignore)]
    fn correction_history_hand_computed() {
        // A position with a black pawn already on 5d, so that (ss-1)'s move
        // landing there has `piece_on(to) == Some` (the continuation-correction
        // reads it). Parsed via SFEN so the partial keys are consistent.
        let pos2 = parse_sfen("4k4/9/9/4P4/9/9/9/9/4K4 b - 1").unwrap();
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let mut stack = fresh_stack(ss + 1);

        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let to = Square::new(4, 3).unwrap(); // 5d
        assert_eq!(
            pos2.board().get(to),
            Some(bp),
            "fixture places a pawn on 5d"
        );
        stack[ss - 1].current_move = Move::make(Square::new(4, 4).unwrap(), to, bp);
        stack[ss - 2].cont_corr = ContinuationCorrectionHistory::plane_index(bp, to);
        stack[ss - 4].cont_corr = ContinuationCorrectionHistory::plane_index(bp, to);
        stack[ss - 6].cont_corr = ContinuationCorrectionHistory::plane_index(bp, to);

        let bonus = 200;

        let pawn_pre = hist
            .shared
            .correction_get(pos2.pawn_key(), CorrChannel::Pawn) as i16;
        let minor_pre =
            hist.shared
                .correction_get(pos2.minor_piece_key(), CorrChannel::Minor) as i16;
        let wnp_pre = hist
            .shared
            .correction_get(pos2.non_pawn_key(Color::White), CorrChannel::NonPawnWhite)
            as i16;
        let bnp_pre = hist
            .shared
            .correction_get(pos2.non_pawn_key(Color::Black), CorrChannel::NonPawnBlack)
            as i16;
        let plane = ContinuationCorrectionHistory::plane_index(bp, to);
        let cc_pre = hist.continuation_correction.get_at(plane, bp, to) as i16;

        update_correction_history(&mut hist, &pos2, &stack, ss, bonus);

        assert_eq!(
            hist.shared
                .correction_get(pos2.pawn_key(), CorrChannel::Pawn),
            apply_gravity(pawn_pre, bonus, CORRECTION_HISTORY_D) as i32,
        );
        assert_eq!(
            hist.shared
                .correction_get(pos2.minor_piece_key(), CorrChannel::Minor),
            apply_gravity(minor_pre, bonus * 144 / 128, CORRECTION_HISTORY_D) as i32,
        );
        assert_eq!(
            hist.shared
                .correction_get(pos2.non_pawn_key(Color::White), CorrChannel::NonPawnWhite),
            apply_gravity(wnp_pre, bonus * 179 / 128, CORRECTION_HISTORY_D) as i32,
        );
        assert_eq!(
            hist.shared
                .correction_get(pos2.non_pawn_key(Color::Black), CorrChannel::NonPawnBlack),
            apply_gravity(bnp_pre, bonus * 179 / 128, CORRECTION_HISTORY_D) as i32,
        );
        // The three continuation-correction planes are the same plane here, so
        // the 124/128, 70/128 and 32/128 writes compose.
        let after_124 = apply_gravity(cc_pre, bonus * 124 / 128, CORRECTION_HISTORY_D);
        let after_70 = apply_gravity(after_124, bonus * 70 / 128, CORRECTION_HISTORY_D);
        let after_32 = apply_gravity(after_70, bonus * 32 / 128, CORRECTION_HISTORY_D);
        assert_eq!(
            hist.continuation_correction.get_at(plane, bp, to),
            after_32 as i32,
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn correction_history_skips_continuation_when_prev_move_not_ok() {
        // With (ss-1).currentMove not ok, only the four channel writes fire.
        let pos = simple_pos();
        let mut hist = WorkerHistories::new();
        let ss = 7usize;
        let stack = fresh_stack(ss + 1);
        let bonus = 128;
        let pawn_pre = hist
            .shared
            .correction_get(pos.pawn_key(), CorrChannel::Pawn) as i16;

        update_correction_history(&mut hist, &pos, &stack, ss, bonus);

        assert_eq!(
            hist.shared
                .correction_get(pos.pawn_key(), CorrChannel::Pawn),
            apply_gravity(pawn_pre, bonus, CORRECTION_HISTORY_D) as i32,
        );
        // The sentinel continuation-correction plane is untouched (fill 5).
        let sentinel = ContinuationCorrectionHistory::SENTINEL_PLANE;
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        assert_eq!(
            hist.continuation_correction
                .get_at(sentinel, bp, Square::new(4, 3).unwrap()),
            CONTINUATION_CORRECTION_INIT as i32,
        );
    }
}
