//! Quiescence search, ported from `Search::YaneuraOuWorker::qsearch`.
//!
//! Every structural detail is derived from the reference's **code**, not from
//! the design-note comment block at the top of that function, which describes a
//! `DEPTH_QS_CHECKS` / `DEPTH_QS_RECAPTURES` design that no longer exists.
//!
//! qsearch always recurses with the *same* node type, unlike the main search,
//! so `PvNode` and `ReadTT` are stored once on [`QSearch`] rather than threaded
//! through every call.
//!
//! # Evaluation
//!
//! The NNUE accumulator is maintained **incrementally** across `do_move` /
//! `undo_move` on a per-worker stack ([`QSearch::acc_stack`]): the root is
//! refreshed once and every child is derived from its parent. `attic-eval`
//! guarantees that is bit-identical to a from-scratch refresh, and a debug-only
//! assertion in [`QSearch::static_eval`] re-checks the identity at every
//! evaluation point. Deriving eagerly on `do_move` rather than lazily on first
//! evaluation is behaviourally identical and skips the deferral bookkeeping.
//!
//! # History tables
//!
//! qsearch reads the **one** live set of worker history tables the interior
//! search updates, so an interior update is visible to every later leaf — the
//! reference contract. qsearch itself never writes them, so with untouched
//! tables its move ordering is pure MVV for captures and the capture bias for
//! evasions, and its correction value is eval-neutral.
//!
//! # Transposition table
//!
//! The reference holds one `TTWriter` from the Step-3 probe and writes through
//! it, including the *tail* write after the whole move loop. A borrowing writer
//! cannot outlive the recursive calls that also mutate the table, so the node
//! captures the entry's *location* instead and every write site targets that
//! exact slot. Re-probing at the tail would re-run the replacement selection
//! against a cluster the children have churned, could pick a different slot,
//! and would drift the node counts of later probes.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use attic_eval::{Accumulator, FinnyCache, MoveDelta, NnueNetwork, evaluate_with};
use attic_state::{
    Color, LazyThreats, Move, Piece, PieceKind, Position, RepetitionState, piece_value,
};
use attic_storage::{Bound, TTData, TranspositionTable, TtSlot, Value};

use crate::history::{ContinuationCorrectionHistory, ContinuationHistory, CorrChannel};
use crate::movepick::MovePicker;
use crate::root::{
    EnteringKingConfig, EnteringKingRule, RootKind, RootMove, RootOutcome, declaration_win,
    generate_root_moves,
};
use crate::timeman::TimeManagement;
use crate::update::{
    SEARCHED_LIST_CAPACITY, SearchStackCell, SearchedList, WorkerHistories, update_all_stats,
    update_continuation_histories, update_correction_history, update_quiet_histories,
};

// -----------------------------------------------------------------------------
// Value / depth constants and helpers.
// -----------------------------------------------------------------------------

/// `MAX_PLY`: the standard engine build value.
const MAX_PLY: i32 = 246;
/// `VALUE_INFINITE`.
const VALUE_INFINITE: Value = 32001;
/// `VALUE_NONE`.
const VALUE_NONE: Value = 32002;
/// `VALUE_MATE`.
const VALUE_MATE: Value = 32000;
/// `VALUE_MATE_IN_MAX_PLY` == `VALUE_TB_WIN_IN_MAX_PLY`.
const VALUE_TB_WIN_IN_MAX_PLY: Value = VALUE_MATE - MAX_PLY; // 31754
/// `VALUE_MAX_EVAL` == `VALUE_SUPERIOR`.
const VALUE_MAX_EVAL: Value = VALUE_TB_WIN_IN_MAX_PLY - 1; // 31753
/// `VALUE_DRAW`.
const VALUE_DRAW: Value = 0;
/// `DEPTH_QS`.
const DEPTH_QS: i32 = 0;
/// `DEPTH_UNSEARCHED`.
const DEPTH_UNSEARCHED: i32 = -2;
/// Futility margin added to `ss->staticEval`.
const FUTILITY_MARGIN: Value = 316;
/// SEE cutoff for a capture with no futility exemption.
const SEE_CAPTURE_MARGIN: i32 = -74;
/// The default-remapped `MaxMovesToDraw`: the `0` option default is rewritten
/// to `100000`.
const MAX_MOVES_TO_DRAW: i32 = 100_000;

/// `mate_in(ply)`.
fn mate_in(ply: i32) -> Value {
    VALUE_MATE - ply
}

/// `mated_in(ply)`.
fn mated_in(ply: i32) -> Value {
    -VALUE_MATE + ply
}

/// `is_valid(v)`.
fn is_valid(v: Value) -> bool {
    v != VALUE_NONE
}

/// `is_win(v)`.
fn is_win(v: Value) -> bool {
    v >= VALUE_TB_WIN_IN_MAX_PLY
}

/// `is_loss(v)`.
fn is_loss(v: Value) -> bool {
    v <= -VALUE_TB_WIN_IN_MAX_PLY
}

/// `is_decisive(v)`.
fn is_decisive(v: Value) -> bool {
    is_win(v) || is_loss(v)
}

/// The sum of the previous ply's and this ply's static evaluation, the measure
/// of how much the side that just moved lost by it. It is 0 when either value
/// is missing: a node in check takes its static evaluation from two plies up,
/// which before the root is `VALUE_NONE`.
fn static_eval_diff(prev: Value, cur: Value) -> Value {
    if is_valid(prev) && is_valid(cur) {
        prev + cur
    } else {
        0
    }
}

/// The hindsight depth adjustment from the previous ply's reduction. Returns
/// `opponent_worsening` and the adjusted depth.
fn hindsight_depth(prior_reduction: i32, depth: i32, static_eval_diff: Value) -> (bool, i32) {
    let opponent_worsening = static_eval_diff > 0;
    let mut depth = depth;
    if prior_reduction >= 3 && !opponent_worsening {
        depth += 1;
    }
    if prior_reduction >= 2 && depth >= 2 && static_eval_diff > 166 {
        depth -= 1;
    }
    (opponent_worsening, depth)
}

/// The Q8 bonus the previous ply's quiet move takes from the evaluation
/// difference, before its scaling to the main and pawn histories.
fn eval_diff_bonus_q8(static_eval_diff: Value) -> i32 {
    (-static_eval_diff * 256).clamp(-48896, 45312) + 15360
}

/// `value_to_tt(v, ply)`: shift a mate score away from the root before storing.
fn value_to_tt(v: Value, ply: i32) -> Value {
    if is_win(v) {
        v + ply
    } else if is_loss(v) {
        v - ply
    } else {
        v
    }
}

/// `value_from_tt(v, ply)`: shift a stored mate score back toward the root.
fn value_from_tt(v: Value, ply: i32) -> Value {
    if !is_valid(v) {
        VALUE_NONE
    } else if is_win(v) {
        v - ply
    } else if is_loss(v) {
        v + ply
    } else {
        v
    }
}

/// `value_draw(nodes)`: a ±1 dither keyed on bit 1 of the node counter.
fn value_draw(nodes: u64) -> Value {
    VALUE_DRAW - 1 + (nodes & 0x2) as Value
}

/// `RootMove::operator<` as a stable-sort comparator.
fn root_move_order(a: &RootMove, b: &RootMove) -> std::cmp::Ordering {
    if a.score != b.score {
        b.score.cmp(&a.score)
    } else {
        b.previous_score.cmp(&a.previous_score)
    }
}

/// The LMR history divisor, smallest at depths 8 and 9 and flat from depth 16.
fn lmr_divisor(depth: i32) -> i32 {
    let d = depth.min(16);
    2989 + 6 * (d - 9) * (d - 8)
}

/// The line through `(x0, y0)` and `(x1, y1)` evaluated at `x`, unclamped, in
/// the reference's operation order so that the time formulas round alike.
fn interpolate(x: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    debug_assert!(x0 != x1);
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

/// The two terms of the thinking-time budget that read the root lines: the
/// best move's share of the nodes, scaled to 100000, and the falling-eval
/// factor, which is above 1 when the score is dropping against the previous
/// iterations and below when rising.
///
/// Both read the best line, `root_moves[0]`, rather than the last line a
/// MultiPV iteration searched. Its effort is set against `first_line_nodes`,
/// the worker's node count when the iteration's first line finished, because
/// the later lines' nodes are never spent on the best move and would only
/// dilute its share. With a single line both reduce to the last line's value
/// and the iteration's node count.
fn line_budget_terms(
    root_moves: &[RootMove],
    first_line_nodes: u64,
    best_previous_average_score: Value,
    previous_iter_value: Value,
) -> (u64, f64) {
    let best = &root_moves[0];
    let nodes_effort = best.effort * 100_000 / first_line_nodes.max(1);
    let falling_eval = ((11.48
        + 2.30 * (best_previous_average_score - best.score) as f64
        + 1.1 * (previous_iter_value - best.score) as f64)
        / 100.0)
        .clamp(0.576, 1.728);
    (nodes_effort, falling_eval)
}

/// The weights, out of 32, a root move's score averages give its new score:
/// the more of the move's effort this search took, the heavier, within
/// `12..=24`; the mean-squared average caps it at 16. `n` is the nodes this
/// search took and `effort` the move's total including them.
fn root_score_weights(n: u64, effort: u64) -> (u64, u64) {
    let e_prev = (effort - n).max(1);
    let w = (32 * n * 2 / (n * 2 + 3 * e_prev)).clamp(12, 24);
    (w, w.min(16))
}

/// `(v * w + prev * (32 - w)) / 32` as the reference computes it: the signed
/// operands are taken modulo 2^64 into its unsigned weight arithmetic, and the
/// quotient back to an `int`. A negative sum therefore rounds toward minus
/// infinity, not toward zero.
fn root_score_ema(v: i64, prev: i64, w: u64) -> Value {
    let sum = (v as u64)
        .wrapping_mul(w)
        .wrapping_add((prev as u64).wrapping_mul(32 - w));
    (sum / 32) as i32
}

/// Settle the scores of MultiPV line `pv_idx > 0` after its search aborted.
///
/// An aborted line must not overtake a proven loss of the completed line before
/// it, and its own exact loss is not trusted. Such a line goes back to its
/// previous score and PV when that score was exact and no better than the line
/// before; otherwise it is capped at the earlier line's loss and marked an upper
/// bound, or marked a lower bound. The losses of the lines not yet searched are
/// lower bounds.
fn settle_aborted_line(root_moves: &mut [RootMove], pv_idx: usize, multi_pv: usize) {
    debug_assert!(pv_idx > 0);
    let prev_score = root_moves[pv_idx - 1].score;
    let overtakes =
        root_move_order(&root_moves[pv_idx], &root_moves[pv_idx - 1]) == std::cmp::Ordering::Less;
    let rm = &mut root_moves[pv_idx];
    if (is_loss(prev_score) && overtakes) || rm.is_exact_loss() {
        if rm.previous_score != -VALUE_INFINITE
            && rm.previous_score_exact
            && rm.previous_score <= prev_score
        {
            rm.score = rm.previous_score;
            rm.uci_score = rm.previous_score;
            rm.previous_score = -VALUE_INFINITE;
            rm.pv.clone_from(&rm.previous_pv);
            rm.unset_inexact();
        } else {
            if is_loss(prev_score) {
                rm.score = prev_score;
                rm.uci_score = prev_score;
                rm.previous_score = -VALUE_INFINITE;
                rm.pv.truncate(1);
                rm.inexact_upper = true;
            } else {
                rm.inexact_upper = false;
            }
            rm.inexact_lower = !rm.inexact_upper;
        }
    }
    for rm in &mut root_moves[pv_idx + 1..multi_pv] {
        if rm.is_exact_loss() {
            rm.inexact_lower = true;
        }
    }
}

/// The reference fail-high/low PV-output gate, as a pure predicate so that it
/// can be unit-tested. The `nodes > 10_000_000` conjunct and the
/// `rootDepth < 3` disjunct are easy to drop when reading the condition
/// informally; both are in the reference.
#[allow(clippy::too_many_arguments)]
pub fn fail_lh_pv_gate(
    main_thread: bool,
    multi_pv: usize,
    best_value: Value,
    alpha: Value,
    beta: Value,
    nodes: u64,
    root_depth: i32,
    interval_elapsed: bool,
    output_fail_lh_pv: bool,
) -> bool {
    main_thread
        && multi_pv == 1
        && (best_value <= alpha || best_value >= beta)
        && nodes > 10_000_000
        && (root_depth < 3 || interval_elapsed)
        && output_fail_lh_pv
}

/// `to_corrected_static_eval(v, cv)`.
fn to_corrected_static_eval(v: Value, cv: i32) -> Value {
    (v + cv / 131072).clamp(-VALUE_MAX_EVAL, VALUE_MAX_EVAL)
}

/// The low-16-bit move fragment stored in the TT (`Move16`): the reference
/// stores `Move::to_move16()`, which is the low 16 bits of the packed move.
fn move16_of(m: Move) -> u16 {
    (m.to_bits() & 0xFFFF) as u16
}

/// `ttData.bound & (want_lower ? BOUND_LOWER : BOUND_UPPER)` as a bool
/// (`BOUND_LOWER == 2`, `BOUND_UPPER == 1`, `BOUND_EXACT == 3`).
fn bound_matches(bound: Bound, want_lower: bool) -> bool {
    let mask = if want_lower {
        Bound::Lower as u8
    } else {
        Bound::Upper as u8
    };
    (bound as u8 & mask) != 0
}

// -----------------------------------------------------------------------------
// Search stack.
// -----------------------------------------------------------------------------

/// The number of sentinel entries before ply 0, matching the reference's
/// `ss = stack + 7`.
const STACK_BASE: usize = 7;

/// Length of the fixed-size search stack: [`STACK_BASE`] leading sentinels,
/// `MAX_PLY` live plies, plus two trailing cells so that the deepest node's
/// `(ss+2)` write is in range.
///
/// A compile-time constant rather than a `Vec` length, so that the optimizer
/// can range-analyze the indexes and drop the per-access bounds checks.
const STACK_LEN: usize = STACK_BASE + MAX_PLY as usize + 2;

/// Length of the fixed-size accumulator stack: one slot per reachable do/undo
/// depth, plus headroom.
const ACC_LEN: usize = MAX_PLY as usize + 8;

// qsearch, the root and the interior search share one search-stack cell type,
// on a single stack, exactly as the reference does.

// -----------------------------------------------------------------------------
// QSearch context.
// -----------------------------------------------------------------------------

/// Outcome of a top-level [`QSearch::run`].
#[derive(Debug, Clone)]
pub struct QSearchOutcome {
    /// Search value from the root side-to-move's point of view.
    pub value: Value,
    /// Number of `do_move` calls made — the reference's node-count semantics.
    pub nodes: u64,
    /// Principal variation collected at the root (empty for a non-PV run or a
    /// fail-low).
    pub pv: Vec<Move>,
    /// Maximum selective depth reached (`selDepth`), counting from 1.
    pub sel_depth: i32,
}

/// How many `check_time` calls elapse between two real clock / node / flag
/// checks — the reference `SearchManager::callsCnt` reset value, reading
/// `Instant::now()` per node being too costly.
///
/// The counter itself is session state, as in the reference: it starts at `0`
/// on a new game, so the first interior node of the first `go` checks at once,
/// and each later `go` resumes it where the previous one left it (see
/// [`QSearch::set_calls_cnt`]). Where a node-limited search stops therefore
/// depends on every `go` before it in the game.
const CHECK_INTERVAL: i32 = 512;

/// The shared ponder state for one `go ponder` — the reference
/// `SearchManager::ponder` atomic plus the `ponderhitTime` its `set_ponderhit`
/// stamps. Held behind an [`Arc`] so that the driver thread can clear it while
/// the search worker polls it.
///
/// **A pondering search never self-terminates.** `check_time` returns before any
/// stop decision while it is active, and the budget block sets
/// `stopOnPonderhit` instead of the end time, so only the shared abort flag or
/// a `ponderhit` ends it.
pub struct PonderSignal {
    /// True while `go ponder` is pondering.
    active: AtomicBool,
    /// The instant a `ponderhit` arrived, stamped **before** the flag is
    /// cleared, so that a worker observing `active == false` always sees it.
    hit_at: Mutex<Option<Instant>>,
}

impl PonderSignal {
    /// A fresh signal, `active` seeded from `limits.ponderMode`.
    pub fn new(active: bool) -> Self {
        PonderSignal {
            active: AtomicBool::new(active),
            hit_at: Mutex::new(None),
        }
    }

    /// Whether the search is still pondering.
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Stamp the ponderhit instant, then clear the flag. The order matters:
    /// readers consult the instant after seeing the flag clear.
    pub fn ponderhit(&self) {
        *self.hit_at.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        self.active.store(false, Ordering::Release);
    }

    /// The stamped ponderhit instant, if a `ponderhit` has arrived.
    fn hit_at(&self) -> Option<Instant> {
        *self.hit_at.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Time / node / stop controls for one search. With every field absent there is
/// no early termination, and the search is bit-identical to a build compiled
/// without any of these controls.
#[derive(Clone, Default)]
pub struct SearchControl {
    /// Shared abort flag, polled at the [`CHECK_INTERVAL`] granularity.
    pub stop: Option<Arc<AtomicBool>>,
    /// The shared `go ponder` state, `Some` only on the main worker of a `go
    /// ponder`.
    pub ponder: Option<Arc<PonderSignal>>,
    /// Hard node ceiling (`go nodes N`): abort once the node counter reaches it.
    pub node_limit: Option<u64>,
    /// The time-management state, `Some` only on the main worker of a `go` that
    /// has a time budget.
    pub time: Option<TimeControl>,
}

/// The main worker's time-management state for one `go`: the reference
/// `TimeManagement`, mutated in place, plus the pieces of its `LimitsType` and
/// `MainManager` the search-side control consults.
#[derive(Clone)]
pub struct TimeControl {
    /// The reference `TimeManagement` for this `go`.
    pub tm: TimeManagement,
    /// `limits.use_time_management()`: true only for a real clock or `go rtime`.
    /// Gates the dynamic optimum-time block and the `maximum()` stop.
    pub use_time_management: bool,
    /// `limits.movetime` in ms, `Some` only for `go movetime`.
    pub movetime: Option<i64>,
    /// The worker count, the divisor of the best-move instability factor.
    pub n_threads: usize,
    /// The previous `go`'s reported score, `VALUE_INFINITE` for the first move
    /// of a game.
    pub best_previous_score: Value,
    /// The previous `go`'s reported average score.
    pub best_previous_average_score: Value,
    /// The previous `go`'s final `timeReduction`, `0.85` for the first move.
    pub previous_time_reduction: f64,
}

/// The search driver owning the network reference, the transposition table, the
/// search stack, and the one live set of worker history tables shared by the
/// root search, the interior `search`, and the leaf qsearch.
///
/// Despite the name, this type drives the whole `go depth 1..3` search:
/// [`Self::run_root`] runs iterative deepening at the root, [`Self::search`] is
/// the shared interior body, and [`Self::qsearch`] is the leaf quiescence search
/// they recurse into.
///
/// The transposition table must be sized (`resize`) before [`QSearch::run`];
/// [`TranspositionTable::probe`] panics on an unsized table.
pub struct QSearch<'a> {
    net: &'a NnueNetwork,
    /// The shared transposition table, borrowed `&self`: the table
    /// lives behind an `Arc` in the driver and every probe / write goes through
    /// its atomics, so the driver can hand each worker a cheap `Arc` clone.
    tt: &'a TranspositionTable,

    /// `nodes` counter — bumped once per `do_move`.
    nodes: u64,
    /// `selDepth`.
    sel_depth: i32,
    /// `nmpMinPly`: while a null-move verification search is running, the ply
    /// below which null-move pruning stays disabled. Zero means "no
    /// verification in flight", which is also the value between searches.
    nmp_min_ply: i32,
    /// `seekMate`: the current root line's previous score was far enough from
    /// zero that a mate is likely, so pruning that could hide one is relaxed.
    /// Set per MultiPV line.
    seek_mate: bool,

    /// Whether this run is a PV search (`nodeType == PV`). Invariant down the
    /// recursion.
    pv_node: bool,
    /// Whether TT hits are honoured (`ReadTT`). Invariant down the recursion.
    read_tt: bool,

    /// Root side-to-move, used by [`Self::draw_value`] to reproduce the
    /// contempt-signed `drawValueTable[REPETITION_DRAW]` (set once per search
    /// from the root side).
    root_us: Color,
    /// `drawValueTable[REPETITION_DRAW][root_us]`, i.e. the contempt draw score
    /// for the root side. With default options (`DrawValueBlack/White = -2`)
    /// and `PawnValue = 90` this is `-2 * 90 / 100 == -1` (C++ truncation
    /// toward zero); the opponent side gets `-draw_contempt`.
    draw_contempt: Value,

    /// The persistent search stack (`STACK_BASE` sentinels + `MAX_PLY` + 1),
    /// a fixed-size boxed array (length [`STACK_LEN`]) mirroring the
    /// reference's `Stack stack[MAX_PLY + 10]`. The constant length lets the
    /// optimizer
    /// prove `si(ply)` indexes in range and elide bounds checks in the hot
    /// search function.
    stack: Box<[SearchStackCell; STACK_LEN]>,

    /// This worker's private differential-NNUE accumulator stack.
    /// `acc_stack[acc_depth]` is always the accumulator for the position the
    /// current node is searching: seeded once with a full refresh at the root,
    /// then derived one child at a time from its parent on every `do_move`
    /// (pushed) and discarded on `undo_move` (popped). A null move touches no
    /// pieces, so the child reuses the parent slot without a push. Each Lazy-SMP
    /// worker owns its own stack — never shared — so the six search evaluation
    /// sites read it through [`attic_eval::evaluate_with`] instead of rebuilding
    /// the accumulator from scratch. Preallocated so a node never allocates.
    /// A fixed-size boxed array (length [`ACC_LEN`]); the constant length lets
    /// the optimizer drop the per-access bounds check.
    acc_stack: Box<[Accumulator; ACC_LEN]>,
    /// Index of the current node's accumulator within [`Self::acc_stack`] (the
    /// live top of the do/undo stack). Incremented per `do_move`, decremented per
    /// `undo_move`; `0` at every root node.
    acc_depth: usize,
    /// This worker's private finny table: one cached refreshed
    /// accumulator half per (perspective, own-king square), so a `do_move` whose
    /// own king moved diffs against that cached half instead of summing all 40
    /// feature columns from the FT biases. Value-invariant — see
    /// [`Accumulator::derive_into_cached`]. Allocated once per worker (~0.5 MiB
    /// of entries on large pages) and never touched off the `push_accumulator`
    /// path; never shared between Lazy-SMP workers, so it needs no
    /// synchronisation.
    finny: FinnyCache,
    /// Test-only: when set, [`Self::static_eval`] asserts the differential
    /// accumulator equals a from-scratch [`attic_eval::evaluate`] at every
    /// evaluation point (the accumulator-equivalence test). Off by default, so
    /// production searches never invoke the refresh entry point; enabled via
    /// [`Self::set_verify_accumulator`] by the equivalence test.
    verify_accumulator: bool,

    /// The single set of live worker history tables read **everywhere** in the
    /// search tree — by the interior [`Self::search`] for move ordering (which
    /// also updates them in place: `mainHistory`, `captureHistory`,
    /// `continuationHistory`, `pawnHistory`, `lowPlyHistory`, the correction
    /// tables, `ttMoveHistory`), by the root picker, and by every leaf qsearch
    /// (its [`MovePicker`], its evasion continuation-plane scoring, and its
    /// [`Self::correction_value`]). One set of tables, so an interior update is
    /// visible to a later leaf qsearch — the reference contract.
    histories: WorkerHistories,
    /// `reductions[i] = int(2872/128.0 * ln(i))` for `i in 1..600`, `[0] == 0`.
    /// Read by [`Self::reduction`].
    reductions: Vec<i32>,
    /// `rootDepth` — the current iterative-deepening depth, read by the
    /// nodes tie-break (`ss->ply + 2 >= rootDepth`) and the LMR extension cap.
    /// [`Self::run_root`] sets it per iteration; default `1`.
    root_depth: i32,
    /// `lastIterationIdxPV` — the current MultiPV line's PV from the previous
    /// iteration, consulted to seed `ss->followPV`. Cleared per `go`, then set
    /// at the start of each line's search.
    last_iteration_pv: Vec<Move>,

    /// Time / node / stop controls. Empty by default (the
    /// fixed-depth parity path); the driver sets it via [`Self::set_control`]
    /// before an under-clock `go`.
    control: SearchControl,
    /// The entering-king declaration config for this `go`: the
    /// selected rule plus its precomputed per-side point thresholds, read by the
    /// in-search `declaration_win` checks (`run_root`'s root shortcut, the
    /// interior check and the quiescence check, and the re-verification of a
    /// `Move::win()` read from the TT). Defaults to `CSARule27` with that rule's own
    /// thresholds, which is what the fixed-depth parity path searches with; the
    /// driver overrides it per `go` via [`Self::set_entering_king`].
    entering_king: EnteringKingConfig,
    /// The game ply past which the search adjudicates an unconditional draw,
    /// already `0 → 100000` remapped.
    max_moves_to_draw: i32,
    /// `generate_all_legal_moves`: when true the move generators also yield the
    /// non-promoting moves they otherwise suppress.
    generate_all_legal_moves: bool,
    /// `go mate` mode. It disables the early mate/mated break so that the search
    /// keeps proving within its budget, and arms the mate-found stop rule.
    mate_mode: bool,
    /// The reference `callsCnt` down-counter: `check_time` fires its real check
    /// once this reaches zero, then reloads it (see [`CHECK_INTERVAL`]).
    calls_cnt: i32,
    /// Latched abort state, set once a checkpoint observes the stop flag, the
    /// node ceiling or the hard deadline.
    stopped: bool,
    /// This worker's `bestMoveChanges` since the last iteration. Used only on
    /// the single-worker path; the Lazy-SMP one increments a shared slot
    /// instead, so that the main worker can sum every worker's count as the
    /// reference does.
    best_move_changes: f64,
    /// `main_manager()->stopOnPonderhit`.
    stop_on_ponderhit: bool,
    /// Whether this worker has already copied the ponderhit instant out of the
    /// shared [`PonderSignal`] — a one-time sync per `go`.
    ponderhit_synced: bool,
    /// Lazy-SMP shared node counters: the slot vector for **all** workers plus
    /// this worker's index. Each checkpoint publishes into its own slot, and the
    /// main worker sums them to reproduce `threads.nodes_searched()`.
    node_tally: Option<(Arc<Vec<AtomicU64>>, usize)>,
    /// Lazy-SMP shared best-move-change counters, in the same slot-per-worker
    /// shape as [`Self::node_tally`]. Each worker adds into its own slot, and the
    /// **main** worker folds *every* slot in and zeroes each whenever its
    /// time-management check runs after an iteration; helpers never fold or
    /// reset. The
    /// reference's cross-thread reads here are benign races, so the atomics are
    /// relaxed.
    best_move_tally: Option<(Arc<Vec<AtomicU64>>, usize)>,

    /// `pvIdx` — the current MultiPV line index.
    pv_idx: usize,
    /// The raw `MultiPV` option value, before the clamp against the root move
    /// count.
    multi_pv: usize,
    /// The PV output sink, `None` on every worker but the main one.
    pv_sink: Option<Box<dyn PvSink>>,
    /// The main worker's PV-output configuration for this `go` (`None` elsewhere).
    pv_config: Option<PvOutputConfig>,
    /// `lastPvInfoTime` — the last time a PV was emitted.
    last_pv_info_time: Instant,
}

/// The result one worker's iterative deepening produces, consumed by
/// the driver's Lazy-SMP orchestration to vote for and report a single result.
#[derive(Clone, Debug)]
pub struct WorkerResult {
    /// `rootMoves[0]` when the search ended. After an abort it is the aborted
    /// iteration's best so far, unless an untrusted loss or a forgotten mate
    /// rolled it back to the last completed iteration's line.
    pub best: RootMove,
    /// The last fully completed iterative-deepening depth, `0` if none was.
    pub completed_depth: i32,
    /// The depth of the last iteration started, completed or aborted: the
    /// depth the final PV reports. `0` if none was.
    pub root_depth: i32,
    /// The last iteration's `pv[1]`, for the `extract_ponder_from_tt` fallback
    /// on a length-1 PV.
    pub ponder_candidate: Move,
    /// This worker's own node count.
    pub nodes: u64,
    /// Whether the main worker already emitted the last iteration's final PV
    /// (`uciPvSent`). The coordinator's fallback keys off this, so that a fully
    /// throttled or aborted search still emits one PV before `bestmove`.
    pub uci_pv_sent: bool,
    /// The top-`multiPV` root moves when the search ended, in score order,
    /// which the coordinator re-emits when the final PV was not sent.
    pub pv_lines: Vec<RootMove>,
    /// `timeReduction` after iterative deepening, which the driver carries into
    /// the next `go`. `1.0` when the time-management block never ran.
    pub time_reduction: f64,
}

/// USI `info` bound marker for one PV line.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PvBound {
    /// An exact score (no `lowerbound` / `upperbound` marker).
    Exact,
    /// A fail-high lower bound (`lowerbound`).
    Lower,
    /// A fail-low upper bound (`upperbound`).
    Upper,
}

/// One PV line's data for a USI `info` output (`InfoFull`). The Protocol layer
/// formats it into the wire line.
#[derive(Clone, Debug)]
pub struct PvInfo {
    /// `info.depth`.
    pub depth: i32,
    /// `info.selDepth`.
    pub sel_depth: i32,
    /// `info.multiPV`, **1-based**.
    pub multipv: usize,
    /// `info.score`, still a raw search [`Value`].
    pub score: Value,
    /// Whether the score is exact or a fail-high/low bound.
    pub bound: PvBound,
    /// `info.nodes`.
    pub nodes: u64,
    /// `info.nps` — `nodes * 1000 / time_ms`.
    pub nps: u64,
    /// `info.hashfull` — transposition-table occupancy in permille.
    pub hashfull: u32,
    /// `info.timeMs` — milliseconds since the `go` that started this search,
    /// floored at 1 so it can divide.
    pub time_ms: u64,
    /// `info.pv` as moves.
    pub pv: Vec<Move>,
}

/// Sink for PV `info` output. Only the **main** worker is given one, so helpers
/// never emit.
pub trait PvSink: Send {
    /// Emit one PV line.
    fn emit(&mut self, info: &PvInfo);
}

/// The PV-output configuration snapshot for one `go`. Main worker only.
#[derive(Clone)]
pub struct PvOutputConfig {
    /// The raw `MultiPV` option value; the clamp is applied inside the worker.
    pub multi_pv: usize,
    /// `computed_pv_interval`: zero, never suppressing, under `go infinite` or
    /// `ConsiderationMode`, else the `PvInterval` option.
    pub pv_interval: Duration,
    /// `ConsiderationMode`: collect each PV from the transposition table instead
    /// of the searched PV array.
    pub consideration_mode: bool,
    /// `OutputFailLHPV`: emit a PV on a fail-high/low re-search.
    pub output_fail_lh_pv: bool,
    /// `limits.startTime` — the `lastPvInfoTime` seed.
    pub start_time: Instant,
}

/// `DrawValueBlack` / `DrawValueWhite` default.
const DRAW_VALUE_OPTION_DEFAULT: i32 = -2;
/// `Eval::PawnValue`, used to scale the contempt option.
const PAWN_VALUE: i32 = 90;

impl<'a> QSearch<'a> {
    /// Create a driver over `net` and a **pre-sized** `tt` with fresh history
    /// tables, seeding `lowPlyHistory` here because the bare [`Self::run`] entry
    /// points skip the per-`go` refill that would otherwise do it.
    pub fn new(net: &'a NnueNetwork, tt: &'a TranspositionTable) -> Self {
        let histories = {
            let mut h = WorkerHistories::new();
            h.low_ply.fill(105);
            h
        };
        Self::with_histories(net, tt, histories)
    }

    /// Create a driver over `net` and a **pre-sized** `tt`, taking ownership of
    /// externally-held `histories`.
    ///
    /// The session owns one bundle that persists across `go`s within a game —
    /// the reference lifetime, histories being cleared only by `usinewgame` —
    /// and reclaims it afterwards with [`Self::into_histories`].
    pub fn with_histories(
        net: &'a NnueNetwork,
        tt: &'a TranspositionTable,
        histories: WorkerHistories,
    ) -> Self {
        Self {
            net,
            tt,
            nodes: 0,
            sel_depth: 0,
            nmp_min_ply: 0,
            seek_mate: false,
            pv_node: false,
            read_tt: true,
            root_us: Color::Black,
            // The `DrawValueBlack/White = -2` option scaled by `PawnValue`.
            draw_contempt: DRAW_VALUE_OPTION_DEFAULT * PAWN_VALUE / 100,
            // Each cell's `pv` is preallocated, so that a PV update never grows
            // the buffer on the hot path. Built as a `Vec` because
            // `SearchStackCell` is not `Copy`, then converted without a stack
            // copy.
            stack: Vec::from_fn(STACK_LEN, |_| {
                let mut cell = SearchStackCell::default();
                cell.pv.reserve_exact(MAX_PLY as usize + 1);
                cell
            })
            .into_boxed_slice()
            .try_into()
            .map_err(|_| ())
            .expect("STACK_LEN cells collected"),
            // `Accumulator` is not `Clone`, so the slots are built individually.
            acc_stack: Vec::from_fn(ACC_LEN, |_| Accumulator::new())
                .into_boxed_slice()
                .try_into()
                .map_err(|_| ())
                .expect("ACC_LEN slots collected"),
            acc_depth: 0,
            finny: FinnyCache::new(),
            verify_accumulator: false,
            histories,
            reductions: {
                let mut r = vec![0i32; 600];
                for (i, slot) in r.iter_mut().enumerate().skip(1) {
                    *slot = (2872.0 / 128.0 * (i as f64).ln()) as i32;
                }
                r
            },
            root_depth: 1,
            last_iteration_pv: Vec::new(),
            control: SearchControl::default(),
            entering_king: EnteringKingConfig::default(),
            max_moves_to_draw: MAX_MOVES_TO_DRAW,
            generate_all_legal_moves: false,
            mate_mode: false,
            calls_cnt: 0,
            stopped: false,
            best_move_changes: 0.0,
            stop_on_ponderhit: false,
            ponderhit_synced: false,
            node_tally: None,
            best_move_tally: None,
            pv_idx: 0,
            multi_pv: 1,
            pv_sink: None,
            pv_config: None,
            last_pv_info_time: Instant::now(),
        }
    }

    /// When enabled, every evaluation point re-checks the differential
    /// accumulator against a from-scratch [`attic_eval::evaluate`].
    #[cfg(test)]
    pub fn set_verify_accumulator(&mut self, verify: bool) {
        self.verify_accumulator = verify;
    }

    /// Install the time / node / stop [`SearchControl`] for the coming search.
    pub fn set_control(&mut self, control: SearchControl) {
        self.control = control;
    }

    /// Resume the `callsCnt` down-counter the previous `go` left — see
    /// [`CHECK_INTERVAL`]. A fresh worker starts at `0`.
    pub fn set_calls_cnt(&mut self, calls_cnt: i32) {
        self.calls_cnt = calls_cnt;
    }

    /// The `callsCnt` down-counter as the search left it, for the next `go`.
    pub fn calls_cnt(&self) -> i32 {
        self.calls_cnt
    }

    /// Install the entering-king declaration config for this `go`. Every worker
    /// gets the same one, the material total being invariant across the search.
    pub fn set_entering_king(&mut self, config: EnteringKingConfig) {
        self.entering_king = config;
    }

    /// Install the `MaxMovesToDraw` horizon for this `go`. `value` must already
    /// be the `0 → 100000` remapped one.
    pub fn set_max_moves_to_draw(&mut self, value: i32) {
        self.max_moves_to_draw = value;
    }

    /// Install the root-side draw contempt for this `go`. `contempt` must already
    /// be the pawn-scaled option value; [`Self::draw_value`] then returns it for
    /// the root side and its negation for the opponent, reproducing the
    /// reference's symmetric `±draw_value`.
    pub fn set_draw_value(&mut self, contempt: Value) {
        self.draw_contempt = contempt;
    }

    /// Install the `GenerateAllLegalMoves` flag for this `go`. Every worker gets
    /// the same one.
    pub fn set_generate_all_legal_moves(&mut self, all: bool) {
        self.generate_all_legal_moves = all;
    }

    /// Install `go mate` mode for this `go`. Every worker gets the same flag.
    pub fn set_mate_mode(&mut self, mate: bool) {
        self.mate_mode = mate;
    }

    /// Install the Lazy-SMP shared node counters. Leave unset for the
    /// single-worker path.
    pub fn set_node_tally(&mut self, slots: Arc<Vec<AtomicU64>>, index: usize) {
        self.node_tally = Some((slots, index));
    }

    /// Install the Lazy-SMP shared best-move-change counters. Leave unset for
    /// the single-worker path, where [`Self::best_move_changes`] carries the
    /// count.
    pub fn set_best_move_tally(&mut self, slots: Arc<Vec<AtomicU64>>, index: usize) {
        self.best_move_tally = Some((slots, index));
    }

    /// Install the raw `MultiPV` option value for a helper worker; the main one
    /// uses [`Self::set_pv_output`], which also sets the sink.
    pub fn set_multi_pv(&mut self, multi_pv: usize) {
        self.multi_pv = multi_pv.max(1);
    }

    /// Install the PV-output configuration and sink on the **main** worker.
    pub fn set_pv_output(&mut self, config: PvOutputConfig, sink: Box<dyn PvSink>) {
        self.multi_pv = config.multi_pv.max(1);
        self.last_pv_info_time = config.start_time;
        self.pv_config = Some(config);
        self.pv_sink = Some(sink);
    }

    /// Consume the driver and return its history tables, so that the session can
    /// carry them into the next `go`.
    pub fn into_histories(self) -> WorkerHistories {
        self.histories
    }

    /// `threadIdx`: this worker's index among the search workers, `0` for the
    /// main one and on the single-worker path.
    fn thread_idx(&self) -> usize {
        self.node_tally.as_ref().map_or(0, |(_, idx)| *idx)
    }

    /// The `callsCnt` reload value: the standard [`CHECK_INTERVAL`], capped
    /// tighter under a small node ceiling so that the check rate stays at least
    /// ~0.1% of it.
    fn calls_reset(&self) -> i32 {
        match self.control.node_limit {
            Some(n) => CHECK_INTERVAL.min((n / 1024) as i32).max(1),
            None => CHECK_INTERVAL,
        }
    }

    /// The aggregate node count against the `go nodes` ceiling
    /// (`threads.nodes_searched()`): every worker's published slot, or this
    /// worker's own count when there is no tally.
    fn counted_nodes(&self) -> u64 {
        match &self.node_tally {
            Some((slots, _)) => slots.iter().map(|s| s.load(Ordering::Relaxed)).sum(),
            None => self.nodes,
        }
    }

    /// Whether this search is currently pondering.
    fn is_pondering(&self) -> bool {
        self.control.ponder.as_ref().is_some_and(|p| p.is_active())
    }

    fn fold_best_move_changes(&mut self, tot: &mut f64) {
        match &self.best_move_tally {
            Some((slots, 0)) => {
                for s in slots.iter() {
                    *tot += s.swap(0, Ordering::Relaxed) as f64;
                }
            }
            Some(_) => {}
            None => {
                *tot += self.best_move_changes;
                self.best_move_changes = 0.0;
            }
        }
    }

    /// Copy the shared [`PonderSignal`]'s stamped ponderhit instant into
    /// `tm.ponderhitTime` the first time the ponder flag is observed clear — this
    /// port's stand-in for the reference writing it on the USI thread.
    ///
    /// The time manager is initialised on the driver thread before `go` returns,
    /// and so before a `ponderhit` can be read, and the instant is held apart
    /// from it until this copy. A `ponderhit` that arrives before the search
    /// starts is therefore never overwritten by the initialisation.
    fn sync_ponderhit(&mut self) {
        if self.ponderhit_synced {
            return;
        }
        // Copied out, so that no borrow on `self.control` is held across the
        // mutation below.
        let hit = match self.control.ponder.as_ref() {
            Some(p) if !p.is_active() => p.hit_at(),
            _ => return,
        };
        self.ponderhit_synced = true;
        if let (Some(hit), Some(tc)) = (hit, self.control.time.as_mut()) {
            tc.tm.ponderhit_time = hit;
        }
    }

    /// The reference `SearchManager::check_time`: count down and, once per
    /// [`Self::calls_reset`] calls, consult the stop flag, then the time and
    /// node stops.
    ///
    /// The count runs on after the search has stopped, as the reference's does,
    /// because the next `go` resumes it.
    fn check_time(&mut self) {
        self.calls_cnt -= 1;
        if self.calls_cnt > 0 {
            return;
        }
        self.calls_cnt = self.calls_reset();
        if self.stopped {
            return;
        }

        // The reference reads a per-worker atomic `nodes` at each checkpoint;
        // this port publishes at the checkpoint rather than per node.
        if let Some((slots, idx)) = &self.node_tally {
            slots[*idx].store(self.nodes, Ordering::Relaxed);
        }

        // The external stop flag is honoured unconditionally: it is how every
        // worker terminates.
        if let Some(flag) = &self.control.stop
            && flag.load(Ordering::Relaxed)
        {
            self.stopped = true;
            return;
        }

        // While pondering, make no stop decision at all. The stop check
        // precedes this, so that `stop` still ends a pondering search.
        if self.control.ponder.as_ref().is_some_and(|p| p.is_active()) {
            return;
        }
        // A `ponderhit` that just cleared the flag must have its instant copied
        // in before `set_search_end` below reads it.
        self.sync_ponderhit();

        // 3./4. movetime elapsed or node ceiling reached ⇒ stop immediately.
        let counted = self.counted_nodes();
        if let Some(limit) = self.control.node_limit
            && counted >= limit
        {
            self.request_abort();
            return;
        }
        let Some(tc) = self.control.time.as_ref() else {
            return;
        };
        let elapsed = tc.tm.elapsed_from(Instant::now());
        if let Some(movetime) = tc.movetime
            && elapsed >= movetime
        {
            self.request_abort();
            return;
        }
        // 5. the TimeManagement-decided end time has arrived ⇒ stop immediately.
        if tc.tm.search_end != 0 {
            if tc.tm.search_end <= elapsed {
                self.request_abort();
            }
            return;
        }
        // 1./2. the maximum think time (or stopOnPonderhit) is exceeded ⇒ round up
        // to a whole second via set_search_end rather than stopping now.
        if tc.use_time_management && (elapsed > tc.tm.maximum() || self.stop_on_ponderhit) {
            self.control
                .time
                .as_mut()
                .expect("time control present")
                .tm
                .set_search_end(elapsed);
        }
    }

    /// Latch the abort and publish it on any shared stop flag, so that an
    /// external observer sees the search terminated itself.
    fn request_abort(&mut self) {
        self.stopped = true;
        if let Some(flag) = &self.control.stop {
            flag.store(true, Ordering::Relaxed);
        }
    }

    /// Run quiescence search on `pos` from ply 0.
    ///
    /// `alpha < beta` must hold, and `pv_node || alpha == beta - 1`. Under
    /// `read_tt == false`, TT hits are ignored but writes still happen.
    pub fn run(
        &mut self,
        pos: &mut Position,
        alpha: Value,
        beta: Value,
        pv_node: bool,
        read_tt: bool,
    ) -> QSearchOutcome {
        debug_assert!(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
        debug_assert!(pv_node || alpha == beta - 1);

        self.nodes = 0;
        self.sel_depth = 0;
        self.pv_node = pv_node;
        self.read_tt = read_tt;
        self.root_us = pos.side_to_move();
        self.stopped = false;

        for cell in self.stack.iter_mut() {
            cell.current_move = Move::none();
            cell.tt_pv = false;
            cell.pv.clear();
        }

        self.seed_accumulator(pos);

        let value = self.qsearch(pos, 0, alpha, beta);

        QSearchOutcome {
            value,
            nodes: self.nodes,
            pv: self.stack[Self::si(0)].pv.clone(),
            sel_depth: self.sel_depth,
        }
    }

    /// Stack index for search ply `ply`.
    #[inline]
    fn si(ply: i32) -> usize {
        STACK_BASE + ply as usize
    }

    /// The current node's live accumulator.
    #[inline]
    fn acc(&self) -> &Accumulator {
        &self.acc_stack[self.acc_depth]
    }

    /// The node's NNUE static evaluation, read through the differentially
    /// maintained accumulator rather than a per-node full refresh. Every
    /// evaluation site in the search routes through here.
    #[inline]
    fn static_eval(&self, pos: &Position) -> Value {
        let value = evaluate_with(self.net, self.acc(), pos);
        if self.verify_accumulator {
            assert_eq!(
                value,
                attic_eval::evaluate(self.net, pos),
                "differential NNUE accumulator diverged from a full refresh",
            );
        }
        value
    }

    /// Full-refresh the root accumulator into slot `0` and reset the do/undo
    /// depth. Every deeper node derives incrementally from here.
    #[inline]
    fn seed_accumulator(&mut self, pos: &Position) {
        let net = self.net;
        self.acc_depth = 0;
        self.acc_stack[0].refresh(net, pos);
    }

    /// Derive the child accumulator from the current top and advance the depth,
    /// mirroring a `do_move`. `post_pos` is the position *after* the move, read
    /// only to rebuild a perspective whose own king moved; that rebuild goes
    /// through this worker's finny table.
    #[inline]
    fn push_accumulator(&mut self, post_pos: &Position, delta: &MoveDelta) {
        // The reference prefetches the child's TT cluster inside
        // `Position::do_move`, the moment the post-move key is known. This
        // port's `Position` cannot reach the TT, so the hint is issued from this
        // seam instead — every real-search `do_move` funnels through it, a few
        // nanoseconds later but well before the child probes.
        self.tt.prefetch(post_pos.key());

        let net = self.net;
        let d = self.acc_depth;
        let (parent_slots, child_slots) = self.acc_stack.split_at_mut(d + 1);
        Accumulator::derive_into_cached(
            &parent_slots[d],
            &mut child_slots[0],
            net,
            post_pos,
            delta,
            &mut self.finny,
        );
        self.acc_depth = d + 1;
    }

    /// Pop the child accumulator, mirroring an `undo_move`.
    /// [`Self::push_accumulator`] never mutates the parent slot, so dropping
    /// back to it restores the parent.
    #[inline]
    fn pop_accumulator(&mut self) {
        self.acc_depth -= 1;
    }

    /// `drawValueTable[rs][c]`, whose `REPETITION_DRAW` row is overwritten from
    /// contempt at search start.
    fn draw_value(&self, rs: RepetitionState, c: Color) -> Value {
        match rs {
            RepetitionState::None => VALUE_DRAW,
            RepetitionState::Win => VALUE_MATE,
            RepetitionState::Lose => -VALUE_MATE,
            RepetitionState::Draw => {
                if c == self.root_us {
                    self.draw_contempt
                } else {
                    -self.draw_contempt
                }
            }
            RepetitionState::Superior => VALUE_MAX_EVAL,
            RepetitionState::Inferior => -VALUE_MAX_EVAL,
        }
    }

    /// Write a TT entry to the exact `slot` the node's initial probe captured,
    /// reproducing the reference's one-`TTWriter`-per-node discipline. See the
    /// module head on why a re-probe would drift.
    #[allow(clippy::too_many_arguments)]
    fn tt_store(
        &mut self,
        slot: TtSlot,
        key: u64,
        value: Value,
        pv: bool,
        bound: Bound,
        depth: i32,
        mv: u16,
        eval: Value,
    ) {
        let generation = self.tt.generation();
        self.tt
            .write_at(slot, key, value, pv, bound, depth, mv, eval, generation);
    }

    /// The unique **legal** move whose `Move16` equals `move16`, or `None` — the
    /// oracle for the O(1) `to_move` + `pseudo_legal` chain production uses.
    ///
    /// It generates and matches, which reconstructs the full move and proves
    /// legality in one step. Both forms are repetition-blind, so the two agree
    /// even on a move that continues a perpetual check.
    #[cfg(test)]
    fn widen_tt_move(pos: &Position, move16: u16) -> Option<Move> {
        if move16 == 0 {
            return None;
        }
        let mut legal: Vec<Move> = Vec::new();
        pos.generate_legal_all(&mut legal);
        Self::select_tt_move(&legal, move16)
    }

    /// Select, from already-generated `legal` moves, the unique one whose
    /// `Move16` equals `move16`. A total comparison: no bit of the fragment is
    /// decoded into a `Move`. Split out from [`widen_tt_move`] so that the
    /// torn-entry test can drive all 65536 fragments against one generated list.
    #[cfg(test)]
    fn select_tt_move(legal: &[Move], move16: u16) -> Option<Move> {
        legal.iter().copied().find(|&m| move16_of(m) == move16)
    }

    /// The core recursive qsearch.
    fn qsearch(&mut self, pos: &mut Position, ply: i32, mut alpha: Value, beta: Value) -> Value {
        let pv_node = self.pv_node;
        // The enemy attack maps of this node, built on first use.
        let mut threats = LazyThreats::new();

        // -----------------------------------------------------------------
        // Step 1. Initialize node.
        // -----------------------------------------------------------------
        if pv_node {
            self.stack[Self::si(ply)].pv.clear();
        }
        let in_check = pos.in_check();
        let mut move_count = 0;
        if pv_node && self.sel_depth < ply + 1 {
            self.sel_depth = ply + 1;
        }

        // -----------------------------------------------------------------
        // Step 2. Immediate draw / max ply.
        // -----------------------------------------------------------------
        let us = pos.side_to_move();
        let draw_type = pos.is_repetition(ply as u16);
        if draw_type != RepetitionState::None {
            if draw_type == RepetitionState::Draw {
                return self.draw_value(RepetitionState::Draw, us) + value_draw(self.nodes);
            } else {
                // Superior, inferior and perpetual check map to a root-relative
                // score.
                return value_from_tt(self.draw_value(draw_type, us), ply);
            }
        }
        if ply >= MAX_PLY {
            return self.draw_value(RepetitionState::Draw, us) + value_draw(self.nodes);
        }
        if pos.ply() as i32 > self.max_moves_to_draw {
            return if pos.is_mated() {
                mated_in(ply)
            } else {
                self.draw_value(RepetitionState::Draw, us) + value_draw(self.nodes)
            };
        }

        // -----------------------------------------------------------------
        // Step 3. Transposition table lookup.
        // -----------------------------------------------------------------
        let pos_key = pos.key();
        // Captured once, as the reference's `ttWriter` is; every write below
        // targets this exact slot.
        let (found, mut tt_data, tt_slot) = self.tt.locate(pos_key, |m| pos.to_move(m).is_some());
        // A search that does not read the table sees a miss, with the empty
        // record a miss returns; the slot is still written.
        let mut tt_hit = found && self.read_tt;
        if !self.read_tt {
            tt_data = TTData::none();
        }
        // The widening is O(1); the MovePicker's TT stage re-validates.
        let mut tt_move = pos.to_move(tt_data.move16);
        let mut tt_value = value_from_tt(tt_data.value, ply);

        // Non-PV early TT cutoff. A stored declaration win returns here
        // without being re-verified.
        if !pv_node
            && tt_data.depth >= DEPTH_QS
            && is_valid(tt_value)
            && bound_matches(tt_data.bound, tt_value >= beta)
        {
            return tt_value;
        }

        // 🌈 Point-rule declaration win, checked whenever the TT holds no
        // normal move. The `Try` rule's king move is no terminal marker here.
        if tt_move.is_none() || tt_move == Some(Move::win()) {
            if declaration_win(pos, &self.entering_king) == Some(Move::win()) {
                let value = mate_in(ply + 1);
                self.tt_store(
                    tt_slot,
                    pos_key,
                    value_to_tt(value, ply),
                    tt_data.is_pv,
                    Bound::Exact,
                    DEPTH_QS,
                    move16_of(Move::win()),
                    VALUE_NONE,
                );
                return value;
            }
            // A stored win that no longer holds is a miss.
            if tt_move.is_some() {
                tt_move = None;
                tt_value = VALUE_NONE;
                tt_data.eval = VALUE_NONE;
                tt_data.is_pv = false;
                tt_hit = false;
            }
        }

        // 🌈 A PV node does not cut on the table value, so a stored mate in one
        // is searched rather than pruned below.
        let tt_mate = pv_node && tt_move.is_some_and(Move::is_ok) && tt_value == mate_in(ply + 1);

        // The child's mate check cannot confirm a try-rule win, so it is
        // confirmed here. The point rules make no extra declaration check.
        if tt_mate
            && self.entering_king.rule() == EnteringKingRule::Try
            && declaration_win(pos, &self.entering_king) == tt_move
        {
            return mate_in(ply + 1);
        }

        // -----------------------------------------------------------------
        // Step 4. Static evaluation.
        // -----------------------------------------------------------------
        let mut unadjusted_static_eval = VALUE_NONE;
        let mut best_value: Value;
        let futility_base: Value;

        if in_check {
            // Every evasion is generated, so this starts from -infinity.
            best_value = -VALUE_INFINITE;
            futility_base = -VALUE_INFINITE;
        } else {
            let correction_value = self.correction_value(pos, ply);

            if tt_hit {
                unadjusted_static_eval = tt_data.eval;
                if !is_valid(unadjusted_static_eval) {
                    unadjusted_static_eval = self.static_eval(pos);
                } else if pv_node {
                    // The `USE_CLASSIC_EVAL` re-eval branch is active in the
                    // reference build.
                    unadjusted_static_eval = self.static_eval(pos);
                }
                best_value = to_corrected_static_eval(unadjusted_static_eval, correction_value);

                if is_valid(tt_value)
                    && !is_decisive(tt_value)
                    && bound_matches(tt_data.bound, tt_value > best_value)
                {
                    best_value = tt_value;
                }
            } else {
                // 🌈 1-ply mate check, only when the TT missed.
                if let Some(mate_move) = pos.mate_1ply() {
                    best_value = mate_in(ply + 1);
                    // The quiescence search never sets the stack cell's
                    // `tt_pv`, so it would hold another node's flag.
                    self.tt_store(
                        tt_slot,
                        pos_key,
                        value_to_tt(best_value, ply),
                        tt_data.is_pv,
                        Bound::Exact,
                        DEPTH_QS,
                        move16_of(mate_move),
                        unadjusted_static_eval,
                    );
                    return best_value;
                }

                unadjusted_static_eval = self.static_eval(pos);
                best_value = to_corrected_static_eval(unadjusted_static_eval, correction_value);
            }

            // Stand pat.
            if best_value >= beta {
                debug_assert!(!is_decisive(best_value));
                best_value = (441 * best_value + 583 * beta) / 1024;
                // The stand pat is no searched value, so only the raw static
                // eval is stored.
                if !tt_hit {
                    self.tt_store(
                        tt_slot,
                        pos_key,
                        VALUE_NONE,
                        false,
                        Bound::Lower,
                        DEPTH_UNSEARCHED,
                        0,
                        unadjusted_static_eval,
                    );
                }
                return best_value;
            }

            if best_value > alpha {
                alpha = best_value;
            }

            // `best_value` still equals the corrected static eval here: the only
            // mutation above was the `ttValue` refinement, which the reference
            // applies to `best_value` rather than to `ss->staticEval`.
            futility_base = to_corrected_static_eval(unadjusted_static_eval, correction_value)
                + FUTILITY_MARGIN;
        }

        // -----------------------------------------------------------------
        // Step 5-8. Move loop.
        // -----------------------------------------------------------------
        // `prevSq` from `(ss-1)->currentMove`.
        let prev_move = self.stack[Self::si(ply) - 1].current_move;
        let prev_sq = if prev_move.is_ok() {
            Some(prev_move.to_sq())
        } else {
            None
        };

        // `contHist[] = {(ss-1)->continuationHistory}`. The evasion score reads
        // plane `[0]`, the previous ply's real continuation plane.
        let cont_planes: [usize; 6] =
            std::array::from_fn(|i| self.stack[Self::si(ply) - 1 - i].cont_hist);
        let mut mp =
            MovePicker::new_qsearch(pos, tt_move, cont_planes, self.generate_all_legal_moves);

        let mut best_move = Move::none();

        while let Some(mv) = mp.next_move(pos, &self.histories, &mut threats) {
            // The MovePicker yields only legal moves, so the reference's
            // `if (!pos.legal(move)) continue;` is already applied.

            let gives_check = pos.gives_check(mv);
            // `capture_stage` is plain `capture` in the reference: a non-drop
            // landing on an occupied square.
            let capture = !mv.is_drop() && pos.board().get(mv.to_sq()).is_some();
            move_count += 1;

            // Step 6. Pruning, only while not already losing, and never of a
            // stored mate in one.
            if !is_loss(best_value) && !(tt_mate && Some(mv) == tt_move) {
                if !gives_check && Some(mv.to_sq()) != prev_sq && !is_loss(futility_base) {
                    // Prune from the 3rd non-recapture on.
                    if move_count > 2 {
                        continue;
                    }
                    // `PieceValue[piece_on(to)]`, zero for a quiet target.
                    let futility_value =
                        futility_base + pos.board().get(mv.to_sq()).map_or(0, piece_value);
                    if futility_value <= alpha {
                        best_value = best_value.max(futility_value);
                        continue;
                    }
                    if !pos.see_ge(mv, alpha - futility_base) {
                        best_value = best_value.max(alpha.min(futility_base));
                        continue;
                    }
                }

                // This also drops a quiet TT move that is no stored mate.
                if !capture {
                    continue;
                }

                // Skip captures with bad SEE.
                if !pos.see_ge(mv, SEE_CAPTURE_MARGIN) {
                    continue;
                }
            }

            // Step 7. Make and search.
            let acc_delta = MoveDelta::from_move(pos, mv);
            self.stack[Self::si(ply)].capture_to_attacked =
                capture && threats.get(pos).attacks(mv.to_sq());
            self.nodes += 1; // sole node-count increment (worker do_move, 2072).
            let undo = pos.do_move_with_check(mv, gives_check);
            // The reference sets these *inside* `do_move`, for qsearch moves
            // too. A deeper node reads the continuation planes at `(ss-2)` /
            // `(ss-4)`, so a qsearch ply that left them stale would feed a wrong
            // corrected eval once the tables warm up — a divergence that only
            // surfaces from depth 6.
            let moved = mv.moved_piece_after();
            self.stack[Self::si(ply)].current_move = mv; // ss->currentMove.
            self.stack[Self::si(ply)].cont_hist =
                ContinuationHistory::plane_index(in_check, capture, moved, mv.to_sq());
            self.stack[Self::si(ply)].cont_corr =
                ContinuationCorrectionHistory::plane_index(moved, mv.to_sq());
            self.push_accumulator(pos, &acc_delta);
            let value = -self.qsearch(pos, ply + 1, -beta, -alpha);
            pos.undo_move(mv, undo);
            self.pop_accumulator();

            // Step 8. New best move.
            if value > best_value {
                best_value = value;
                if value > alpha {
                    best_move = mv;
                    if pv_node {
                        self.update_pv(ply, mv);
                    }
                    if value < beta {
                        alpha = value;
                    } else {
                        break; // fail high
                    }
                }
            }
        }

        // -----------------------------------------------------------------
        // Step 9. Mate check + tail write.
        // -----------------------------------------------------------------
        // In check with no legal move is checkmate. The reference uses the
        // `moveCount == 0` form, not Stockfish's `bestValue == -VALUE_INFINITE`
        // one.
        if in_check && move_count == 0 {
            return mated_in(ply);
        }

        if !is_decisive(best_value) && best_value > beta {
            best_value = (482 * best_value + 542 * beta) / 1024;
        }

        // Final TT write.
        self.tt_store(
            tt_slot,
            pos_key,
            value_to_tt(best_value, ply),
            tt_data.is_pv,
            if best_value >= beta {
                Bound::Lower
            } else {
                Bound::Upper
            },
            DEPTH_QS,
            move16_of(best_move),
            unadjusted_static_eval,
        );

        best_value
    }

    /// `ss->pv->update(move, (ss+1)->pv)`.
    fn update_pv(&mut self, ply: i32, mv: Move) {
        // `split_at_mut` gives disjoint borrows of this node's cell and its
        // child's, so the copy needs no intermediate allocation.
        let parent = Self::si(ply);
        let (head, tail) = self.stack.split_at_mut(parent + 1);
        let cell = &mut head[parent];
        let child_pv = &tail[0].pv;
        cell.pv.clear();
        cell.pv.push(mv);
        cell.pv.extend_from_slice(child_pv);
    }
}

// `run_root` drives the reference `iterative_deepening` loop, entering the
// shared [`QSearch::search`] body at `nodeType == Root` for each iteration and
// aspiration re-search, reusing the same `QSearch` so that the interior search
// and the child qsearch share its state.

impl QSearch<'_> {
    /// Run the single-threaded, single-PV `go depth <limit_depth>` root path on
    /// `pos`. The caller must have sized the transposition table.
    ///
    /// Reproduces the reference `start_searching` → `iterative_deepening` control
    /// flow: TT generation bump, search-stack reset, resign and declaration-win
    /// pre-search exits, then the iterative-deepening loop.
    pub fn run_root(&mut self, pos: &Position, limit_depth: i32) -> RootOutcome {
        // On the Lazy-SMP path the driver hoists this bump out, one per `go`
        // before any helper launches; here it stays inline, so that the
        // observable sequence is the same either way.
        self.tt.new_search();

        // Built once from the legal moves, as the reference's `start_thinking`
        // does.
        let root_moves = generate_root_moves(pos, self.generate_all_legal_moves);
        if root_moves.is_empty() {
            return RootOutcome {
                best_move: Move::resign(),
                score: mated_in(1),
                nodes: 0,
                pv: vec![Move::resign()],
                depth: 0,
                sel_depth: 0,
                kind: RootKind::Resign,
            };
        }

        // A 1-ply mate is deliberately *not* probed at the root. This path is
        // only ever driven with the point rules, for which `declaration_win`
        // returns `Move::win()` or nothing; the `TryRule` shortcut, which emits
        // an actual king move, belongs to the driver's coordinator.
        if let Some(mv) = declaration_win(pos, &self.entering_king) {
            debug_assert_eq!(
                mv,
                Move::win(),
                "run_root is only driven with point/None entering-king rules"
            );
            return RootOutcome {
                best_move: Move::win(),
                score: mate_in(1),
                nodes: 0,
                pv: vec![Move::win()],
                depth: 0,
                sel_depth: 0,
                kind: RootKind::DeclarationWin,
            };
        }
        let result = self.run_worker(pos, root_moves, limit_depth);

        let mut best = result.best;
        let mut work = pos.clone();
        // Extend a length-1 PV with a ponder move.
        self.extract_ponder(&mut work, &mut best, result.ponder_candidate);

        RootOutcome {
            best_move: best.mv,
            score: best.uci_score,
            nodes: result.nodes,
            pv: best.pv.clone(),
            depth: result.root_depth,
            sel_depth: best.sel_depth,
            kind: RootKind::Normal,
        }
    }

    /// Run one worker's iterative deepening. The main worker and every helper
    /// call this on their own `QSearch`, each with its own copy of `root_moves`.
    ///
    /// The caller must already have bumped the TT generation exactly once for
    /// this `go` and built `root_moves`. Every time-management block is gated on
    /// the installed [`SearchControl`], and a helper's is stop-only, so a helper
    /// never enters the soft-budget short-circuit.
    pub fn run_worker(
        &mut self,
        root_pos: &Position,
        mut root_moves: Vec<RootMove>,
        limit_depth: i32,
    ) -> WorkerResult {
        self.root_us = root_pos.side_to_move();
        self.read_tt = true;
        self.nodes = 0;
        self.sel_depth = 0;
        self.last_iteration_pv.clear();
        self.stopped = false;
        // Fresh time-management bookkeeping for this `go`.
        self.best_move_changes = 0.0;
        self.stop_on_ponderhit = false;
        self.ponderhit_synced = false;
        self.nmp_min_ply = 0;
        self.seek_mate = false;
        // lowPlyHistory is refilled to 105 per `go`, and the main history decays
        // toward zero for the new root position.
        self.histories.low_ply.fill(105);
        self.histories.main.scale(720, 1024);

        // Full search-stack reset: every cell returns to the sentinel state the
        // interior search's improving / hindsight / continuation logic assumes.
        // A `static_eval` left over from a previous `go` would flip
        // `improving`.
        for cell in self.stack.iter_mut() {
            // The preallocated `pv` buffer is preserved, so that a later PV
            // update never reallocates.
            let mut pv = std::mem::take(&mut cell.pv);
            pv.clear();
            *cell = SearchStackCell::default();
            cell.pv = pv;
        }
        for (i, cell) in self.stack.iter_mut().enumerate().skip(STACK_BASE) {
            cell.ply = (i - STACK_BASE) as i32;
        }

        let mut work = root_pos.clone();

        // Seeded once: the root search restores `work` to the root after every
        // iteration and never mutates slot 0, which is only ever a derivation
        // source, so this stays valid for the whole loop.
        self.seed_accumulator(&work);

        // `iterative_deepening`. `searchAgainCounter` is incremented only when
        // `increaseDepth` is false, and `increaseDepth` is cleared only inside
        // the time-managed block.
        let mut search_again_counter: i32 = 0;
        let mut increase_depth = true;
        // The reference's iterative-deepening locals.
        let mut time_reduction: f64 = 1.0;
        let mut tot_best_move_changes: f64 = 0.0;
        let mut iter_idx: usize = 0;
        let mut last_best_move_depth: i32 = 0;
        // The last completed iteration's best line and score: what an aborted
        // exact loss, or a mate a later iteration loses, rolls back to.
        let mut last_best_score: Value = -VALUE_INFINITE;
        let mut last_best_pv: Vec<Move> = Vec::new();
        // This worker's own node count, not the aggregate, when the latest
        // iteration's first line finished: see `line_budget_terms`.
        let mut total_effort: u64 = 0;

        // Main-thread persistent inputs for the time-management block, carried
        // in via the time control.
        let (best_previous_score, best_previous_average_score, previous_time_reduction, n_threads) =
            match &self.control.time {
                Some(tc) => (
                    tc.best_previous_score,
                    tc.best_previous_average_score,
                    tc.previous_time_reduction,
                    tc.n_threads,
                ),
                None => (VALUE_INFINITE, VALUE_INFINITE, 0.85, 1),
            };
        // `iterValue.fill(bestPreviousScore == VALUE_INFINITE ? 0 : ...)`.
        let iter_seed = if best_previous_score == VALUE_INFINITE {
            0
        } else {
            best_previous_score
        };
        let mut iter_value = [iter_seed; 4];

        // The previous iteration's `pv[1]`, a fallback for
        // `extract_ponder_from_tt` on a length-1 final PV.
        let mut ponder_candidate = Move::none();

        // `multiPV = min(options["MultiPV"], rootMoves.size())`. The
        // Skill-driven `max(multiPV, 4)` bump is gated on a Skill that the
        // reference build disables, so it is skipped.
        let multi_pv = self.multi_pv.min(root_moves.len()).max(1);

        // `rootDepth` of the last completed iteration — reported as `info depth`.
        let mut completed_depth = 0;
        // `uciPvSent`: whether the current iteration's final PV was emitted.
        let mut uci_pv_sent = false;

        let mut root_depth = 0;
        // The reference's guard is on the *post-increment* value, hence the
        // `+ 1`s here.
        while root_depth + 1 < MAX_PLY && !self.stopped && root_depth < limit_depth {
            root_depth += 1;

            // A line whose previous score is at least this far from zero is
            // searched in mate-seeking mode.
            let seek_mate_threshold = 750 + 220000 / (root_depth * root_depth);

            // Saved for the aspiration seed, once per iteration and before the
            // MultiPV loop, with the PV they belong to.
            for (i, rm) in root_moves.iter_mut().enumerate() {
                rm.previous_score = rm.score;
                rm.previous_pv.clone_from(&rm.pv);
                rm.previous_score_exact = i < multi_pv;
            }
            if !increase_depth {
                search_again_counter += 1;
            }

            // `uciPvSent = false` at the start of each iteration.
            uci_pv_sent = false;

            // The iteration's last search value, read by the early-mate break
            // below — the reference's function-level `bestValue`. Every exit
            // from the MultiPV loop follows an assignment, and `multi_pv` is at
            // least 1, so it needs no initial value.
            let mut iter_best_value;

            // A full root search per PV line.
            let mut pv_idx = 0;
            loop {
                self.pv_idx = pv_idx;
                // followPV tracks this line's own previous PV.
                self.last_iteration_pv
                    .clone_from(&root_moves[pv_idx].previous_pv);
                let previous_score = root_moves[pv_idx].previous_score;
                self.seek_mate = previous_score != -VALUE_INFINITE
                    && previous_score.abs() >= seek_mate_threshold;
                // Shogi uses no tbRank banding, so the finished head is
                // `[0..pv_idx]` and the active tail `[pv_idx..]`.
                self.sel_depth = 0;

                // Aspiration window. On iteration 1 the sentinels make `delta`
                // huge, so alpha and beta clamp to the full window naturally.
                let mut delta: Value = 5
                    + (self.thread_idx() % 8) as Value
                    + (root_moves[pv_idx].mean_squared_score.unsigned_abs() / 11172) as Value;
                let avg = root_moves[pv_idx].average_score;
                let mut alpha = (avg - delta).max(-VALUE_INFINITE);
                let mut beta = (avg + delta).min(VALUE_INFINITE);

                // fail-high count: each fail high shaves a ply off adjustedDepth.
                let mut failed_high_cnt = 0;

                // This PV line's search value, set by every aspiration attempt.
                let mut best_value;

                // Re-search until the value lands inside the window.
                loop {
                    let adjusted_depth =
                        1.max(root_depth - failed_high_cnt - 3 * (search_again_counter + 1) / 4);
                    self.root_depth = root_depth;
                    // Slot 0 still holds the root refresh seeded above.
                    self.acc_depth = 0;
                    best_value = self.search(
                        &mut work,
                        0,
                        alpha,
                        beta,
                        adjusted_depth,
                        false,
                        true,
                        None,
                        Some(&mut root_moves),
                    );

                    // Stable re-sort of the active tail. Non-PV moves carry
                    // `-VALUE_INFINITE`, so only the PV rises and the rest keep
                    // their order.
                    root_moves[pv_idx..].sort_by(root_move_order);

                    // Aborted mid-window. The sort above still ran, so the
                    // lines keep a usable order.
                    if self.stopped {
                        break;
                    }

                    // Fail-high/low PV update before the re-search.
                    if self.should_output_fail_lh(multi_pv, best_value, alpha, beta, root_depth) {
                        self.emit_pv(root_pos, &root_moves, root_depth, multi_pv);
                        self.last_pv_info_time = Instant::now();
                    }

                    // Widen and re-search on a fail, else break. The fail-low
                    // form is `beta = alpha; alpha = bestValue - delta`, not
                    // Stockfish's `(alpha+beta)/2`.
                    if best_value <= alpha {
                        beta = alpha;
                        alpha = (best_value - delta).max(-VALUE_INFINITE);
                        failed_high_cnt = 0;
                        // Reset `stopOnPonderhit` on a fail low.
                        self.stop_on_ponderhit = false;
                    } else if best_value >= beta {
                        alpha = (beta - delta).max(alpha);
                        beta = (best_value + delta).min(VALUE_INFINITE);
                        failed_high_cnt += 1;
                    } else {
                        break;
                    }
                    delta += 49 * delta / 128;
                }

                iter_best_value = best_value;

                if self.stopped && pv_idx > 0 {
                    settle_aborted_line(&mut root_moves, pv_idx, multi_pv);
                }

                // Stable-sort the finished head: a later line may have
                // out-scored an earlier one.
                root_moves[..pv_idx + 1].sort_by(root_move_order);

                // End-of-line PV update, for a search still running only: an
                // aborted one is reported once its scores are settled.
                // `uciPvSent` records whether the *final* line of the iteration
                // was the one emitted.
                if self.pv_sink.is_some()
                    && !self.stopped
                    && (pv_idx + 1 == multi_pv || self.aggregate_nodes() > 10_000_000)
                    && self.pv_interval_elapsed()
                {
                    self.emit_pv(root_pos, &root_moves, root_depth, multi_pv);
                    self.last_pv_info_time = Instant::now();
                    uci_pv_sent = pv_idx + 1 == multi_pv;
                }

                if pv_idx == 0 {
                    total_effort = self.nodes;
                }

                if self.stopped {
                    break;
                }
                pv_idx += 1;
                if pv_idx == multi_pv {
                    break;
                }
            } // MultiPV loop

            // Restore the neutral `pvIdx` for any later interior use.
            self.pv_idx = 0;

            // A mate the previous iteration proved, which this one lost or
            // lengthened.
            let forgotten_mate = last_best_score != -VALUE_INFINITE
                && is_decisive(last_best_score)
                && (root_moves[0].score.abs() < last_best_score.abs()
                    || root_moves[0].is_inexact());

            if !self.stopped {
                completed_depth = root_depth;
                if last_best_pv.is_empty() || root_moves[0].pv[0] != last_best_pv[0] {
                    last_best_move_depth = root_depth;
                }
                if !forgotten_mate {
                    last_best_pv.clone_from(&root_moves[0].pv);
                    last_best_score = root_moves[0].score;
                }
            }

            // An exact loss from an aborted first line cannot be trusted: the
            // root moves not yet searched could delay or refute it. It, and a
            // forgotten mate, roll back to the last completed iteration's line.
            let aborted_loss_search = self.stopped && pv_idx == 0 && root_moves[0].is_exact_loss();
            if aborted_loss_search || (root_moves[0].score != -VALUE_INFINITE && forgotten_mate) {
                if let Some(&last_best) = last_best_pv.first() {
                    if let Some(i) = root_moves.iter().position(|rm| rm.mv == last_best) {
                        root_moves[..=i].rotate_right(1);
                    }
                    root_moves[0].pv.clone_from(&last_best_pv);
                    root_moves[0].score = last_best_score;
                    root_moves[0].uci_score = last_best_score;
                    root_moves[0].unset_inexact();
                    // The restored line may never have been printed.
                    uci_pv_sent = false;
                } else if aborted_loss_search {
                    root_moves[0].inexact_lower = true;
                }
            }

            // Early mate / mated termination: stop once the search depth
            // outruns 2.5× the mate distance. Suppressed for MultiPV > 1, where
            // one PV finding a mate must not stop the others, and under
            // `go mate`, which keeps proving within its budget.
            if multi_pv == 1 && !self.mate_mode {
                if iter_best_value >= VALUE_TB_WIN_IN_MAX_PLY
                    && (VALUE_MATE - iter_best_value + 2) * 5 / 2 < root_depth
                {
                    break;
                }
                if iter_best_value <= -VALUE_TB_WIN_IN_MAX_PLY
                    && (iter_best_value + VALUE_MATE + 2) * 5 / 2 < root_depth
                {
                    break;
                }
            }

            // Mate-found stop under `go mate`. The reference keeps this branch
            // under `#if STOCKFISH` because it defers mate proofs to a separate
            // engine; this port has none, so without the branch a bare `go mate`,
            // which has no time bound, would hang. In USI `limits.mate` is a
            // millisecond budget, which makes the reference's mate-distance bound
            // degenerate — any mate distance is far below any practical budget —
            // so this reduces to stopping once a completed iteration's score is a
            // decisive mate or mated.
            if self.mate_mode && (is_win(iter_best_value) || is_loss(iter_best_value)) {
                break;
            }

            if root_moves[0].pv.len() > 1 {
                ponder_candidate = root_moves[0].pv[1];
            }

            // Whether there is time for the next iteration. Main worker only,
            // under active time management, and only until the end time is
            // fixed.
            let time_managed = self
                .control
                .time
                .as_ref()
                .is_some_and(|tc| tc.use_time_management && tc.tm.search_end == 0);
            if time_managed && !self.stopped && !self.stop_on_ponderhit {
                // The reference stamps `tm.ponderhitTime` on the USI thread, so
                // every subsequent time decision sees it at once. This port
                // reconciles it lazily, and otherwise only inside `check_time` —
                // so without this second sync the budget block below could reach
                // `set_search_end` with a go-origin ponderhit time.
                self.sync_ponderhit();

                // A pondering search always deepens and, over budget, arms
                // `stopOnPonderhit` instead of fixing the end time.
                let pondering = self.is_pondering();
                let single_root_move = root_moves.len() == 1;
                let tc = self.control.time.as_ref().expect("time control present");
                let optimum = tc.tm.optimum() as f64;
                let maximum = tc.tm.maximum() as f64;
                let elapsed = tc.tm.elapsed_from(Instant::now());

                let (nodes_effort, falling_eval) = line_budget_terms(
                    &root_moves,
                    total_effort,
                    best_previous_average_score,
                    iter_value[iter_idx],
                );

                // Shorter when the best move is stable across iterations.
                time_reduction = interpolate(
                    f64::from(root_depth - last_best_move_depth),
                    4.96,
                    18.79,
                    0.639,
                    1.712,
                )
                .clamp(0.629, 1.544);
                let reduction = (1.468 + previous_time_reduction) / (2.284 * time_reduction);

                // Age out the PV-variability metric and fold in every worker's
                // best-move changes.
                tot_best_move_changes /= 2.0;
                self.fold_best_move_changes(&mut tot_best_move_changes);
                let best_move_instability =
                    1.077 + 2.229 * tot_best_move_changes / n_threads as f64;

                // Less time as the effort concentrates on the best move.
                let high_best_move_effort = interpolate(
                    nodes_effort as f64,
                    75800.0,
                    104510.0,
                    0.969,
                    731.0 / 1024.0,
                )
                .clamp(0.693, 0.838);

                let mut total_time = optimum
                    * falling_eval
                    * reduction
                    * best_move_instability
                    * high_best_move_effort;

                // Cap the used time for a single legal root move.
                if single_root_move {
                    total_time = total_time.min(500.0);
                }

                // Over budget, a pondering search arms `stopOnPonderhit` so that
                // the first `check_time` after the ponderhit stops; otherwise the
                // end time is fixed, rounded up to a whole second, rather than
                // stopping now.
                if elapsed as f64 > total_time.min(maximum) {
                    if pondering {
                        self.stop_on_ponderhit = true;
                    } else {
                        self.control
                            .time
                            .as_mut()
                            .expect("time control present")
                            .tm
                            .set_search_end(elapsed);
                    }
                } else {
                    increase_depth = pondering || elapsed as f64 <= total_time * 0.50;
                }
            }

            // iterValue ring update, with the best line's score for the same
            // reason `line_budget_terms` reads it.
            iter_value[iter_idx] = root_moves[0].score;
            iter_idx = (iter_idx + 1) & 3;
        }

        WorkerResult {
            best: root_moves[0].clone(),
            completed_depth,
            root_depth,
            ponder_candidate,
            nodes: self.nodes,
            uci_pv_sent,
            pv_lines: root_moves[..multi_pv].to_vec(),
            time_reduction,
        }
    }

    /// The aggregate node count across every worker
    /// (`threads.nodes_searched()`): the helpers' last-published slots plus this
    /// worker's live count.
    fn aggregate_nodes(&self) -> u64 {
        match &self.node_tally {
            Some((slots, idx)) => {
                let mut total = self.nodes;
                for (i, s) in slots.iter().enumerate() {
                    if i != *idx {
                        total += s.load(Ordering::Relaxed);
                    }
                }
                total
            }
            None => self.nodes,
        }
    }

    /// Whether the PV-output interval has elapsed since the last emit. Without
    /// a PV config the gate is vacuous.
    fn pv_interval_elapsed(&self) -> bool {
        match &self.pv_config {
            Some(cfg) => self.last_pv_info_time + cfg.pv_interval <= Instant::now(),
            None => true,
        }
    }

    /// The reference fail-high/low PV-output gate bound to this worker's live
    /// state.
    fn should_output_fail_lh(
        &self,
        multi_pv: usize,
        best_value: Value,
        alpha: Value,
        beta: Value,
        root_depth: i32,
    ) -> bool {
        let Some(cfg) = &self.pv_config else {
            return false;
        };
        fail_lh_pv_gate(
            self.pv_sink.is_some(),
            multi_pv,
            best_value,
            alpha,
            beta,
            self.aggregate_nodes(),
            root_depth,
            self.last_pv_info_time + cfg.pv_interval <= Instant::now(),
            cfg.output_fail_lh_pv,
        )
    }

    /// Build and emit the per-line PV `info` output. A no-op when no sink is
    /// installed.
    fn emit_pv(
        &mut self,
        root_pos: &Position,
        root_moves: &[RootMove],
        depth: i32,
        multi_pv: usize,
    ) {
        if self.pv_sink.is_none() {
            return;
        }
        let nodes = self.aggregate_nodes();
        let infos = self.build_pv_infos(root_pos, root_moves, depth, multi_pv, nodes);
        if let Some(sink) = self.pv_sink.as_mut() {
            for info in &infos {
                sink.emit(info);
            }
        }
    }

    /// Assemble the `info` lines for `pv()`, one per PV index.
    ///
    /// A line not yet scored in this iteration reports its previous score and
    /// PV one ply shallower, with no bound; a scored line carries the bound its
    /// inexact flags give it.
    ///
    /// Public so that the coordinator can build its final-PV fallback lines
    /// from the chosen worker's result.
    pub fn build_pv_infos(
        &self,
        root_pos: &Position,
        root_moves: &[RootMove],
        depth: i32,
        multi_pv: usize,
        nodes: u64,
    ) -> Vec<PvInfo> {
        let consideration = self
            .pv_config
            .as_ref()
            .is_some_and(|c| c.consideration_mode);
        // The reference reads `tt.hashfull()` once per emitted line, but no
        // search runs between the lines of one call, so a single read gives
        // every line the same value the reference would print. The clock is
        // read once for the same reason; `PvOutputConfig::start_time` is the
        // `limits.startTime` instant the time management measures from, so this
        // is the reference's `tm.elapsed_time()`, floored at 1 as `pv()` floors
        // it. Without a PV configuration there is no `go` to measure from, and
        // the floor is all that is left.
        let hashfull = self.tt.hashfull(0);
        let time_ms = self.pv_config.as_ref().map_or(1, |c| {
            (Instant::now()
                .saturating_duration_since(c.start_time)
                .as_millis() as u64)
                .max(1)
        });
        let nps = nodes * 1000 / time_ms;
        let mut out = Vec::with_capacity(multi_pv);
        for (i, rm) in root_moves.iter().enumerate().take(multi_pv) {
            let use_previous_score = rm.score == -VALUE_INFINITE;
            // Skip an un-searched non-first line at depth 1.
            if depth == 1 && use_previous_score && i > 0 {
                continue;
            }
            // Reported depth / value.
            let d = if use_previous_score {
                1.max(depth - 1)
            } else {
                depth
            };
            let mut v = if use_previous_score {
                rm.previous_score
            } else {
                rm.uci_score
            };
            if v == -VALUE_INFINITE {
                v = VALUE_DRAW;
            }
            debug_assert!(!(rm.inexact_lower && rm.inexact_upper));
            let bound = if use_previous_score {
                PvBound::Exact
            } else if rm.inexact_lower {
                PvBound::Lower
            } else if rm.inexact_upper {
                PvBound::Upper
            } else {
                PvBound::Exact
            };
            // A previous score goes with its own PV.
            let pv_moves = if use_previous_score {
                &rm.previous_pv
            } else {
                &rm.pv
            };
            let pv = if consideration {
                self.consideration_pv(root_pos, pv_moves)
            } else {
                pv_moves.clone()
            };
            out.push(PvInfo {
                depth: d,
                sel_depth: rm.sel_depth,
                multipv: i + 1,
                score: v,
                bound,
                nodes,
                nps,
                hashfull,
                time_ms,
                pv,
            });
        }
        out
    }

    /// The ConsiderationMode PV collector: walk the root PV as far as it goes,
    /// then extend from the transposition table, stopping at a repetition after
    /// ply 0, a TT miss, an unplayable stored move, or a sentinel.
    ///
    /// The reference also appends a repetition/terminal text marker to the PV
    /// string. This port surfaces the PV as moves only and stops at the same
    /// points, so that cosmetic marker is dropped. A stored `Move::win()` ends
    /// the line either way: the reference prints it when the declaration still
    /// holds and stops without it otherwise, and here neither adds a move.
    fn consideration_pv(&self, root_pos: &Position, root_pv: &[Move]) -> Vec<Move> {
        let mut pos = root_pos.clone();
        let mut moves: Vec<Move> = Vec::new();
        let mut applied: Vec<(Move, attic_state::Undo)> = Vec::new();
        let mut ply = 0usize;
        while ply < MAX_PLY as usize {
            if ply >= 1 && pos.is_repetition(ply as u16) != RepetitionState::None {
                break;
            }
            let m = if ply < root_pv.len() {
                root_pv[ply]
            } else {
                let key = pos.key();
                let (found, data, _writer) = self.tt.probe(key, |m| pos.to_move(m).is_some());
                if !found {
                    break;
                }
                // A hit only extends the PV when the stored move is playable
                // here.
                match pos.to_move(data.move16) {
                    Some(mm)
                        if mm.is_ok()
                            && pos.pseudo_legal(mm, self.generate_all_legal_moves)
                            && pos.is_legal(mm) =>
                    {
                        mm
                    }
                    _ => break,
                }
            };
            // A resign or win sentinel is not playable.
            if !m.is_ok() {
                break;
            }
            moves.push(m);
            let undo = pos.do_move(m);
            applied.push((m, undo));
            ply += 1;
        }
        while let Some((m, undo)) = applied.pop() {
            pos.undo_move(m, undo);
        }
        moves
    }

    /// `RootMove::extract_ponder_from_tt`: when the final PV is a bare
    /// bestmove, play it and look for a legal ponder move — first the child TT
    /// entry's, then the `ponder_candidate` the reference falls back to.
    ///
    /// Public so that the Lazy-SMP driver can apply it to the *chosen* worker's
    /// PV after the thread vote.
    pub fn extract_ponder(
        &mut self,
        pos: &mut Position,
        best: &mut RootMove,
        ponder_candidate: Move,
    ) {
        if best.pv.len() != 1 {
            return;
        }
        let pv0 = best.pv[0];
        if !pv0.is_ok() {
            return;
        }
        let undo = pos.do_move(pv0);
        let key = pos.key();
        let (found, data, _writer) = self.tt.probe(key, |m| pos.to_move(m).is_some());
        // A hit may carry a score without a usable move; that falls back too.
        let tt_move = pos.to_move(data.move16).filter(|m| found && m.is_ok());
        if let Some(m) = tt_move {
            // Push the child TT move only if it is playable here, non-promotions
            // included whatever `GenerateAllLegalMoves` says.
            if pos.pseudo_legal(m, true) && pos.is_legal(m) {
                best.pv.push(m);
            }
        } else if ponder_candidate.is_ok() {
            // No TT move ⇒ fall back to the previous iteration's pv[1], pushed
            // only if it is legal in the child position.
            let mut legal: Vec<Move> = Vec::new();
            pos.generate_legal_all(&mut legal);
            if legal.contains(&ponder_candidate) {
                best.pv.push(ponder_candidate);
            }
        }
        pos.undo_move(pv0, undo);
    }
}

// The interior main search, ported from the reference's shared `search` body.
// [`Self::run_root`] enters it at `nodeType == Root`, and its move loop
// recurses into it until `newDepth` reaches 0 and dives into qsearch. Blocks
// the reference's own guards make dead are omitted or left inert, with a
// `debug_assert` tripwire where the singular block would begin.

/// `NO_PIECE` continuation plane (`continuationHistory[0][0][NO_PIECE][SQ_ZERO]`):
/// the null-move sentinel plane, index `0` in this port's flat layout.
const NULL_MOVE_CONT_PLANE: usize = 0;

impl QSearch<'_> {
    /// True iff `m` is a capture in `pos`: a non-drop landing on an occupied
    /// square.
    fn is_capture(pos: &Position, m: Move) -> bool {
        !m.is_drop() && pos.board().get(m.to_sq()).is_some()
    }

    /// `is_shuffling(move, ss, pos)`: whether `move` merely shuffles a piece
    /// back and forth, so that its singular extension should be suppressed.
    /// Shogi has no 50-move rule and a drop is no round trip, so captures and
    /// drops are excluded outright.
    fn is_shuffling(&self, mv: Move, capture: bool, ply: i32, pos: &Position) -> bool {
        if capture || mv.is_drop() {
            return false;
        }
        if pos.plies_from_null() < 6 || ply < 20 {
            return false;
        }
        let s = Self::si(ply);
        let move2 = self.stack[s - 2].current_move;
        let move4 = self.stack[s - 4].current_move;
        if !move2.is_ok() || !move4.is_ok() || move2.is_drop() || move4.is_drop() {
            return false;
        }
        mv.from_sq() == move2.to_sq() && move2.from_sq() == move4.to_sq()
    }

    /// `ss->statScore` for one move. `captured` is present iff `capture`.
    fn move_stat_score(
        &self,
        us: Color,
        moved_piece: Piece,
        mv: Move,
        s: usize,
        capture: bool,
        captured: Option<Piece>,
    ) -> i32 {
        if let (true, Some(cap_piece)) = (capture, captured) {
            (973 * piece_value(cap_piece)
                + 124
                    * self.histories.capture.get(
                        moved_piece,
                        mv.to_sq(),
                        self.stack[s].capture_to_attacked,
                        cap_piece,
                    ))
                / 128
        } else if capture {
            // A capture always carries a victim, so this arm is unreachable;
            // returning `0` keeps it total.
            0
        } else {
            (2236 * self.histories.main.get(us, mv)
                + 1160
                    * self.histories.continuation().get_at(
                        self.stack[s - 1].cont_hist,
                        moved_piece,
                        mv.to_sq(),
                    )
                + 1082
                    * self.histories.continuation().get_at(
                        self.stack[s - 2].cont_hist,
                        moved_piece,
                        mv.to_sq(),
                    ))
                / 1024
        }
    }

    /// `reduction(i, d, mn)`. Returns the reduction scaled by 1024.
    fn reduction(&self, improving: bool, d: i32, mn: i32) -> i32 {
        let reduction_scale = self.reductions[d as usize] * self.reductions[mn as usize];
        reduction_scale + (!improving as i32) * reduction_scale * 193 / 512 + 961
    }

    /// `correction_value(*this, pos, ss)`: a weighted sum of the channel reads
    /// keyed by the position's partial keys (each carrying the side to move in
    /// bit zero), plus the `(ss-2)` /
    /// `(ss-4)` / `(ss-6)` continuation-correction reads.
    ///
    /// On fresh tables the channel reads sum to `-242860`. Where the previous
    /// move is not ok the total is `-242860 + 76511`, which
    /// [`to_corrected_static_eval`]'s division turns into `-1`; elsewhere it is
    /// `-242860 + (8335 + 8337 + 6237) * 5`, which is eval-neutral.
    fn correction_value(&self, pos: &Position, ply: i32) -> i32 {
        let shared = &self.histories.shared;
        let pcv = shared.correction_get(pos.pawn_key(), CorrChannel::Pawn);
        let micv = shared.correction_get(pos.minor_piece_key(), CorrChannel::Minor);
        let wnpcv =
            shared.correction_get(pos.non_pawn_key(Color::White), CorrChannel::NonPawnWhite);
        let bnpcv =
            shared.correction_get(pos.non_pawn_key(Color::Black), CorrChannel::NonPawnBlack);

        let s = Self::si(ply);
        let prev_move = self.stack[s - 1].current_move;
        let cntcv = if prev_move.is_ok() {
            let to = prev_move.to_sq();
            match pos.board().get(to) {
                Some(pc) => {
                    let cc = &self.histories.continuation_correction;
                    8335 * cc.get_at(self.stack[s - 2].cont_corr, pc, to)
                        + 8337 * cc.get_at(self.stack[s - 4].cont_corr, pc, to)
                        + 6237 * cc.get_at(self.stack[s - 6].cont_corr, pc, to)
                }
                None => 76511,
            }
        } else {
            76511
        };

        14120 * pcv + 9650 * micv + 12401 * (wnpcv + bnpcv) + cntcv
    }

    /// Run `search` at ply 0 as a *non-root* node, for tests and smoke checks;
    /// the real search enters through [`Self::run_root`]. The transposition
    /// table must already be sized.
    pub fn run_search(
        &mut self,
        pos: &mut Position,
        alpha: Value,
        beta: Value,
        depth: i32,
        cut_node: bool,
        pv_node: bool,
    ) -> Value {
        self.nodes = 0;
        self.sel_depth = 0;
        self.root_us = pos.side_to_move();
        self.read_tt = true;
        self.root_depth = depth;
        self.last_iteration_pv.clear();
        self.stopped = false;
        for cell in self.stack.iter_mut() {
            let mut pv = std::mem::take(&mut cell.pv);
            pv.clear();
            *cell = SearchStackCell::default();
            cell.pv = pv;
        }
        self.seed_accumulator(pos);
        self.search(pos, 0, alpha, beta, depth, cut_node, pv_node, None, None)
    }

    /// The shared `search<Root/PV/NonPV>` body. `prior_captured` is the piece
    /// the move that reached this node captured.
    ///
    /// `root_moves` is `Some` **only** for the root call, carrying the live
    /// [`RootMove`] list the reference's `iterative_deepening` owns; its presence
    /// *is* the `rootNode` flag.
    #[allow(clippy::too_many_arguments)]
    fn search(
        &mut self,
        pos: &mut Position,
        ply: i32,
        mut alpha: Value,
        mut beta: Value,
        mut depth: i32,
        cut_node: bool,
        pv_node: bool,
        prior_captured: Option<Piece>,
        mut root_moves: Option<&mut Vec<RootMove>>,
    ) -> Value {
        // `Root` is a PV node, so `pv_node` is also true there.
        let root_node = root_moves.is_some();
        // The enemy attack maps of this node, built on first use.
        let mut threats = LazyThreats::new();
        let all_node = !(pv_node || cut_node);

        // Dive into qsearch when the depth reaches zero. qsearch runs at the
        // *same* ply, not `ss+1`.
        if depth <= 0 {
            self.pv_node = pv_node;
            self.read_tt = true;
            return self.qsearch(pos, ply, alpha, beta);
        }

        depth = depth.min(MAX_PLY - 1);
        debug_assert!(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
        debug_assert!(pv_node || alpha == beta - 1);
        debug_assert!(0 < depth && depth < MAX_PLY);
        debug_assert!(!(pv_node && cut_node));

        let s = Self::si(ply);

        // The main-thread `check_time`, once per interior node.
        self.check_time();

        // -----------------------------------------------------------------
        // Step 1. Initialize node.
        // -----------------------------------------------------------------
        let in_check = pos.in_check();
        self.stack[s].in_check = in_check;
        let prior_capture = prior_captured.is_some();
        let us = pos.side_to_move();
        self.stack[s].move_count = 0;
        self.stack[s].ply = ply;
        let mut best_value = -VALUE_INFINITE;

        // `ss->followPV`: always true at the root, and below it tracks the
        // previous iteration's PV.
        let follow_pv = root_node
            || (ply >= 1
                && self.stack[s - 1].follow_pv
                && ((ply - 1) as usize) < self.last_iteration_pv.len()
                && self.stack[s - 1].current_move == self.last_iteration_pv[(ply - 1) as usize]);
        self.stack[s].follow_pv = follow_pv;

        if pv_node && self.sel_depth < ply + 1 {
            self.sel_depth = ply + 1;
        }

        // The root never draws or mate-distance-prunes.
        if !root_node {
            // -------------------------------------------------------------
            // Step 2. Immediate draw / max ply (non-root).
            // -------------------------------------------------------------
            let draw_type = pos.is_repetition(ply as u16);
            if draw_type != RepetitionState::None {
                if draw_type == RepetitionState::Draw {
                    return self.draw_value(RepetitionState::Draw, us) + value_draw(self.nodes);
                }
                return value_from_tt(self.draw_value(draw_type, us), ply);
            }
            // An aborted non-root node yields the draw score without touching
            // the TT.
            if self.stopped || ply >= MAX_PLY {
                return self.draw_value(RepetitionState::Draw, us) + value_draw(self.nodes);
            }
            // Past the move limit the game is drawn unless the last allowed
            // move mated. Repetitions were scored above, so a perpetual check
            // on the last move is not a win.
            if pos.ply() as i32 > self.max_moves_to_draw {
                return if pos.is_mated() {
                    mated_in(ply)
                } else {
                    self.draw_value(RepetitionState::Draw, us) + value_draw(self.nodes)
                };
            }

            // -------------------------------------------------------------
            // Step 3. Mate distance pruning.
            // -------------------------------------------------------------
            alpha = mated_in(ply).max(alpha);
            beta = mate_in(ply + 1).min(beta);
            if alpha >= beta {
                return alpha;
            }
        }

        // -----------------------------------------------------------------
        // Stack preparation.
        // -----------------------------------------------------------------
        let prev_move = self.stack[s - 1].current_move;
        let prev_sq = if prev_move.is_ok() {
            Some(prev_move.to_sq())
        } else {
            None
        };
        let mut best_move = Move::none();
        let prior_reduction = self.stack[s - 1].reduction;
        self.stack[s - 1].reduction = 0;
        self.stack[s].stat_score = 0;
        self.stack[s + 2].cutoff_cnt = 0;
        self.stack[s + 1].prior_nmp_fail_high = 0;

        // -----------------------------------------------------------------
        // Step 4. Transposition table lookup.
        // -----------------------------------------------------------------
        let excluded_move = self.stack[s].excluded_move;
        let pos_key = pos.key();
        // Captured once, as the reference's `ttWriter` is; every write in this
        // node targets this exact slot.
        let (mut tt_hit, tt_data, tt_slot) = self.tt.locate(pos_key, |m| pos.to_move(m).is_some());
        self.stack[s].tt_hit = tt_hit;
        // At the root the current PV line's move is treated as the TT move
        // whatever the probe returned, while `tt_data`'s other fields are still
        // consumed as usual.
        // A miss returns the empty record, so its fields are read as they are.
        let mut tt_data = tt_data;
        let mut tt_move = if let Some(rms) = root_moves.as_deref() {
            Some(rms[self.pv_idx].pv[0])
        } else {
            // The MovePicker's TT stage re-validates this.
            pos.to_move(tt_data.move16)
        };
        let mut tt_value = value_from_tt(tt_data.value, ply);
        // A stored declaration win is re-verified rather than handed on as a
        // move. If it no longer holds, the entry is a miss; its depth and bound
        // stay readable, as they do in the reference.
        if tt_move == Some(Move::win()) {
            if !root_node
                && excluded_move != Move::win()
                && declaration_win(pos, &self.entering_king) == Some(Move::win())
            {
                return mate_in(ply + 1);
            }
            tt_move = None;
            tt_value = VALUE_NONE;
            tt_data.eval = VALUE_NONE;
            tt_data.is_pv = false;
            tt_hit = false;
            self.stack[s].tt_hit = false;
        }
        if !excluded_move.is_ok() {
            self.stack[s].tt_pv = pv_node || tt_data.is_pv;
        }
        // A snapshot for the pre-move-loop readers, refreshed after Step 9's
        // verification search, which can flip the live field. **Never read past
        // the start of the move loop**, where every site reads live.
        let mut ttpv = self.stack[s].tt_pv;
        let tt_capture = tt_move.is_some_and(|m| Self::is_capture(pos, m));

        // -----------------------------------------------------------------
        // Declaration win and mate-in-1.
        // -----------------------------------------------------------------
        // The declaration is checked first, so a node where both hold stores
        // `Move::win()`. Only a point-rule win is stored: the `Try` rule's
        // king move is not.
        if (tt_move.is_none() || pv_node)
            && let Some(mv) = declaration_win(pos, &self.entering_king)
        {
            best_value = mate_in(ply + 1);
            if !excluded_move.is_ok() && mv == Move::win() {
                self.tt_store(
                    tt_slot,
                    pos_key,
                    value_to_tt(best_value, ply),
                    ttpv,
                    Bound::Exact,
                    (MAX_PLY - 1).min(depth + 6),
                    move16_of(mv),
                    VALUE_NONE,
                );
            }
            return best_value;
        }
        let mut unadjusted_static_eval = VALUE_NONE;
        if !root_node
            && !tt_hit
            && !excluded_move.is_ok()
            && !in_check
            && let Some(mate_move) = pos.mate_1ply()
        {
            best_value = mate_in(ply + 1);
            self.tt_store(
                tt_slot,
                pos_key,
                value_to_tt(best_value, ply),
                ttpv,
                Bound::Exact,
                (MAX_PLY - 1).min(depth + 6),
                move16_of(mate_move),
                unadjusted_static_eval,
            );
            return best_value;
        }

        // -----------------------------------------------------------------
        // Static evaluation.
        // -----------------------------------------------------------------
        let correction_value = self.correction_value(pos, ply);
        let eval: Value;
        // Mirrors `ss->staticEval`, re-synced after the null-move verification
        // search, which re-enters this node and rewrites the stack cell.
        let mut static_eval: Value;
        let mut improving: bool;

        if in_check {
            // In check the evaluation-based steps are skipped; the improving
            // flags, the hindsight depth adjustment and the TT cutoff below
            // still run before the move loop.
            static_eval = self.stack[s - 2].static_eval;
            self.stack[s].static_eval = static_eval;
            eval = static_eval;
        } else {
            if excluded_move.is_ok() {
                // Faithful to the reference: `eval` is the outer search's
                // `ss->staticEval`.
                static_eval = self.stack[s].static_eval;
                unadjusted_static_eval = static_eval;
                eval = static_eval;
            } else if tt_hit {
                // The stored eval is trusted even though, under a tag
                // collision, it can belong to another position.
                unadjusted_static_eval = if is_valid(tt_data.eval) {
                    tt_data.eval
                } else {
                    self.static_eval(pos)
                };
                let corrected = to_corrected_static_eval(unadjusted_static_eval, correction_value);
                static_eval = corrected;
                eval = if is_valid(tt_value) && bound_matches(tt_data.bound, tt_value > corrected) {
                    tt_value
                } else {
                    corrected
                };
            } else {
                unadjusted_static_eval = self.static_eval(pos);
                static_eval = to_corrected_static_eval(unadjusted_static_eval, correction_value);
                eval = static_eval;
                self.tt_store(
                    tt_slot,
                    pos_key,
                    VALUE_NONE,
                    ttpv,
                    Bound::None,
                    DEPTH_UNSEARCHED,
                    0,
                    unadjusted_static_eval,
                );
            }
            self.stack[s].static_eval = static_eval;
        }

        let eval_diff = static_eval_diff(self.stack[s - 1].static_eval, static_eval);
        improving = static_eval > self.stack[s - 2].static_eval;
        let opponent_worsening;
        (opponent_worsening, depth) = hindsight_depth(prior_reduction, depth, eval_diff);

        // -----------------------------------------------------------------
        // Non-PV early TT cutoff, in check too. It runs after the hindsight
        // depth adjustment, so it judges the adjusted depth.
        // -----------------------------------------------------------------
        if !pv_node
            && !excluded_move.is_ok()
            && is_valid(tt_value)
            && tt_data.depth > depth - (tt_value <= beta) as i32
        {
            if bound_matches(tt_data.bound, tt_value >= beta)
                && (cut_node == (tt_value >= beta) || depth > 4)
            {
                if let Some(ttm) = tt_move
                    && tt_value >= beta
                {
                    if !tt_capture {
                        update_quiet_histories(
                            &mut self.histories,
                            pos,
                            &self.stack[..],
                            s,
                            ttm,
                            142 * depth,
                        );
                    }
                    if let Some(psq) = prev_sq
                        && self.stack[s - 1].move_count <= 4
                        && !prior_capture
                        && let Some(pc) = pos.board().get(psq)
                    {
                        update_continuation_histories(
                            &mut self.histories,
                            &self.stack[..],
                            s - 1,
                            pc,
                            psq,
                            -2240,
                        );
                    }
                }

                // A deep cutoff is taken only if the TT entry after the TT move
                // agrees with it. That position is reached with a bare
                // `do_move`: it counts no node and builds no accumulator.
                match tt_move {
                    Some(ttm)
                        if depth >= 7
                            && ttm.is_ok()
                            && pos.pseudo_legal(ttm, self.generate_all_legal_moves)
                            && pos.is_legal(ttm)
                            && !is_decisive(tt_value) =>
                    {
                        let undo = pos.do_move(ttm);
                        let (_, data_next, _) =
                            self.tt.locate(pos.key(), |m| pos.to_move(m).is_some());
                        pos.undo_move(ttm, undo);
                        if !is_valid(data_next.value)
                            || (tt_value >= beta) == (-data_next.value >= beta)
                        {
                            return tt_value;
                        }
                    }
                    _ => return tt_value,
                }
            } else if depth > 5 {
                // Deep enough, but the bound points the wrong way for this
                // window, so the entry has outlived its use.
                self.tt.penalize_at(tt_slot, 1);
            }
        }

        if !in_check {
            // The eval-difference history update, skipped at a node the TT
            // cutoff ends.
            if self.stack[s - 1].current_move.is_ok()
                && !self.stack[s - 1].in_check
                && !prior_capture
            {
                let eval_diff_q8 = eval_diff_bonus_q8(eval_diff);
                self.histories.main.update(
                    us.flip(),
                    self.stack[s - 1].current_move,
                    eval_diff_q8 * 2560 / 65536,
                );
                if !tt_hit
                    && let Some(psq) = prev_sq
                    && let Some(pc) = pos.board().get(psq)
                {
                    let not_pawn = pc.kind != PieceKind::Pawn || pc.promoted;
                    if not_pawn && !self.stack[s - 1].current_move.is_promote() {
                        self.histories.shared.pawn_update(
                            pos.pawn_key(),
                            pc,
                            psq,
                            eval_diff_q8 * 3584 / 65536,
                        );
                    }
                }
            }

            // Razoring.
            if all_node && eval < alpha - 339 * depth && !self.seek_mate {
                self.pv_node = false;
                self.read_tt = true;
                return self.qsearch(pos, ply, alpha, beta);
            }

            // Futility pruning. The depth limit matters for finding mates, so
            // it is lower in mate-seeking mode.
            let futility_mult = (45 + depth * 4).min(87) - 20 * (!tt_hit) as i32;
            let margin = futility_mult * depth
                - (2790 * improving as i32 + 316 * opponent_worsening as i32) * futility_mult
                    / 1024
                + correction_value.abs() / 187260;
            if !ttpv
                && depth < if self.seek_mate { 6 } else { 19 }
                && eval >= beta
                && eval - margin >= beta
                && (tt_move.is_none() || tt_capture)
                && !is_loss(beta)
                && !is_win(eval)
            {
                return (702 * beta + (1024 - 702) * eval) / 1024;
            }

            // Null-move search with verification search. The reference's
            // `pos.non_pawn_material(us)` term is inside `#if STOCKFISH`, so it
            // is absent here; `ss->ply >= nmpMinPly` is what disables the pass
            // while a verification search is in flight.
            if cut_node
                && static_eval + 50 * self.stack[s].prior_nmp_fail_high
                    >= beta - 14 * depth - 46 * improving as i32 + 368
                && !excluded_move.is_ok()
                && ply >= self.nmp_min_ply
                && beta >= -2000
            {
                // Odd threads reduce one ply less; a large margin over beta
                // reduces more, by at most `ply / 2` so the margin cannot
                // over-reduce near the root; mate-seeking mode halves the
                // reduction.
                let mut r = 7 + depth / 3 + ((static_eval - beta) / 261).clamp(0, ply / 2)
                    - (self.thread_idx() & 1) as i32;
                r -= self.seek_mate as i32 * r / 2;
                self.stack[s].current_move = Move::null();
                self.stack[s].capture_to_attacked = false;
                self.stack[s].cont_hist = NULL_MOVE_CONT_PLANE;
                self.stack[s].cont_corr = ContinuationCorrectionHistory::SENTINEL_PLANE;
                pos.do_null_move();
                // A null move touches no accumulator, so it bypasses
                // `push_accumulator`'s prefetch and needs its own here.
                self.tt.prefetch(pos.key());
                let null_value = -self.search(
                    pos,
                    ply + 1,
                    -beta,
                    -beta + 1,
                    depth - r,
                    false,
                    false,
                    None,
                    None,
                );
                pos.undo_null_move();
                // Do not return unproven mate scores.
                if null_value >= beta && !is_win(null_value) {
                    // A shallow node, or one already inside a verification
                    // search, trusts the pass outright.
                    if self.nmp_min_ply != 0 || depth < 16 {
                        self.stack[s].prior_nmp_fail_high += 1;
                        return null_value;
                    }
                    debug_assert_eq!(
                        self.nmp_min_ply, 0,
                        "recursive null-move verification is not allowed (3281)"
                    );

                    // Verify by re-searching this **same** node — same ply, same
                    // stack cell, no `do_move` — at the reduced depth, with
                    // null-move pruning disabled until `ply` climbs past
                    // `nmp_min_ply`.
                    self.nmp_min_ply = ply + 3 * (depth - r) / 4;
                    let v = self.search(
                        pos,
                        ply,
                        beta - 1,
                        beta,
                        depth - r,
                        false,
                        false,
                        prior_captured,
                        None,
                    );
                    self.nmp_min_ply = 0;

                    if v >= beta {
                        self.stack[s].prior_nmp_fail_high += 1;
                        return null_value;
                    }
                } else if null_value < beta && null_value >= beta - 57 && depth >= 2 {
                    // The pass only just failed low, so a real move likely holds
                    // beta: the rest of the node searches one ply shallower. An
                    // unproven winning null score, which the branch above does
                    // not return either, keeps the full depth.
                    depth -= 1;
                }
            }
            // The verification search re-entered on this node's own `ss`, so it
            // may have rewritten `ss->staticEval` and `ss->ttPv`. Every reference
            // read from here on is a **live** one, so the snapshots must be
            // refreshed rather than carried across.
            static_eval = self.stack[s].static_eval;
            ttpv = self.stack[s].tt_pv;
            improving |= static_eval >= beta;

            // Internal iterative reduction.
            if !self.stack[s].follow_pv && !all_node && depth >= 6 && tt_move.is_none() {
                depth -= 1;
            }

            // ProbCut.
            let prob_cut_beta = beta + 242 - 66 * improving as i32;
            if depth >= 3 && !is_decisive(beta) && !(is_valid(tt_value) && tt_value < prob_cut_beta)
            {
                let prob_cut_depth = depth - if improving { 5 } else { 3 };
                let mut mp = MovePicker::new_probcut(
                    pos,
                    tt_move,
                    prob_cut_beta - static_eval,
                    self.generate_all_legal_moves,
                );
                while let Some(mv) = mp.next_move(pos, &self.histories, &mut threats) {
                    if mv == excluded_move || !pos.is_legal(mv) {
                        continue;
                    }
                    let acc_delta = MoveDelta::from_move(pos, mv);
                    self.stack[s].capture_to_attacked = threats.get(pos).attacks(mv.to_sq());
                    self.nodes += 1;
                    let undo = pos.do_move(mv);
                    let moved = mv.moved_piece_after();
                    self.stack[s].current_move = mv;
                    self.stack[s].cont_hist =
                        ContinuationHistory::plane_index(in_check, true, moved, mv.to_sq());
                    self.stack[s].cont_corr =
                        ContinuationCorrectionHistory::plane_index(moved, mv.to_sq());
                    self.push_accumulator(pos, &acc_delta);
                    self.pv_node = false;
                    self.read_tt = true;
                    let mut value = -self.qsearch(pos, ply + 1, -prob_cut_beta, -prob_cut_beta + 1);
                    if value >= prob_cut_beta && prob_cut_depth > 0 {
                        value = -self.search(
                            pos,
                            ply + 1,
                            -prob_cut_beta,
                            -prob_cut_beta + 1,
                            prob_cut_depth,
                            !cut_node,
                            false,
                            undo.captured(),
                            None,
                        );
                    }
                    pos.undo_move(mv, undo);
                    self.pop_accumulator();
                    if value >= prob_cut_beta {
                        self.tt_store(
                            tt_slot,
                            pos_key,
                            value_to_tt(value, ply),
                            ttpv,
                            Bound::Lower,
                            prob_cut_depth + 1,
                            move16_of(mv),
                            unadjusted_static_eval,
                        );
                        if !is_decisive(value) {
                            return value - (prob_cut_beta - beta);
                        }
                    }
                }
            }
        }

        // ---- moves_loop: (in-check nodes resume here) ----

        // Small ProbCut.
        let prob_cut_beta = beta + 404;
        if bound_matches(tt_data.bound, true)
            && tt_data.depth >= depth - 4
            && tt_value >= prob_cut_beta
            && !is_decisive(beta)
            && is_valid(tt_value)
            && !is_decisive(tt_value)
            && !self.seek_mate
        {
            return prob_cut_beta;
        }

        // -----------------------------------------------------------------
        // Move-loop preparation.
        // -----------------------------------------------------------------
        // Held as flat plane indices into the live table rather than snapshots,
        // so that a plane an earlier move's subtree updated is seen when a later
        // stage scores against it.
        let cont_planes: [usize; 6] = std::array::from_fn(|i| self.stack[s - 1 - i].cont_hist);
        let mut mp = MovePicker::new_main_search(
            pos,
            tt_move,
            depth,
            ply,
            cont_planes,
            self.generate_all_legal_moves,
        );

        let mut move_count = 0i32;
        let mut quiets_searched = SearchedList::new();
        let mut captures_searched = SearchedList::new();

        // -----------------------------------------------------------------
        // Step 13. Loop through the moves.
        // -----------------------------------------------------------------
        while let Some(mv) = mp.next_move(pos, &self.histories, &mut threats) {
            if mv == excluded_move {
                continue;
            }
            // The MovePicker yields only legal moves, so the reference's
            // `if (!pos.legal(move)) continue;` is already applied.
            //
            // At the root, skip moves outside the still-active tail
            // `rootMoves[pvIdx..]` — the ones earlier PV lines fixed.
            if let Some(rms) = root_moves.as_deref()
                && !rms[self.pv_idx..].iter().any(|rm| rm.mv == mv)
            {
                continue;
            }
            move_count += 1;
            self.stack[s].move_count = move_count;
            if pv_node {
                self.stack[s + 1].pv.clear();
            }

            let mut extension = 0;
            let capture = Self::is_capture(pos, mv);
            let moved_piece = mv.moved_piece_after();
            let gives_check = pos.gives_check(mv);
            let mut new_depth = depth - 1;
            let mut r = self.reduction(improving, depth, move_count);
            if pv_node {
                r -= 532;
            }
            // Read **live** here and at every in-loop site below: an earlier
            // move's singular re-entry can flip it, and the flip persists for the
            // rest of this node's move loop.
            if self.stack[s].tt_pv {
                r += 958;
            }

            // Step 14. Pruning at shallow depths, skipped at the root, where
            // every move must be searched.
            if !root_node && !is_loss(best_value) {
                if move_count >= (3 + depth * depth) / (2 - improving as i32) {
                    mp.skip_quiet_moves();
                }
                let mut lmr_depth = new_depth - r / 1024;
                if capture || gives_check {
                    let victim = pos.board().get(mv.to_sq());
                    let to_attacked = threats.get(pos).attacks(mv.to_sq());
                    let capt_hist = match victim {
                        Some(v) => {
                            self.histories
                                .capture
                                .get(moved_piece, mv.to_sq(), to_attacked, v)
                        }
                        None => {
                            self.histories
                                .capture
                                .get_empty(moved_piece, mv.to_sq(), to_attacked)
                        }
                    };
                    if !gives_check && lmr_depth < 8 {
                        let futility_value = static_eval
                            + 234
                            + 238 * lmr_depth
                            + victim.map_or(0, piece_value)
                            + 117 * capt_hist / 1024;
                        if futility_value <= alpha {
                            continue;
                        }
                    }
                    // A poor capture history can demand a positive SEE.
                    let margin = 173 * depth + capt_hist * 33 / 1024;
                    if alpha >= VALUE_DRAW && !pos.see_ge(mv, -margin) {
                        continue;
                    }
                } else if !self.stack[s].follow_pv || !pv_node {
                    let mut history =
                        (961 * self.histories.continuation().get_at(
                            self.stack[s - 1].cont_hist,
                            moved_piece,
                            mv.to_sq(),
                        ) + 923
                            * self.histories.continuation().get_at(
                                self.stack[s - 2].cont_hist,
                                moved_piece,
                                mv.to_sq(),
                            )
                            + 1012
                                * self.histories.shared.pawn_get(
                                    pos.pawn_key(),
                                    moved_piece,
                                    mv.to_sq(),
                                ))
                            / 1024;
                    if history < -4346 * depth {
                        continue;
                    }
                    history += 69 * self.histories.main.get(us, mv) / 32;
                    lmr_depth += history / lmr_divisor(depth);
                    let futility_value =
                        static_eval + 112 * lmr_depth + 86 * (static_eval > alpha) as i32 + 152;
                    if !in_check && lmr_depth < 12 && futility_value <= alpha {
                        // Step 14 runs only when `best_value` is not a loss,
                        // and `best_value <= futility_value` with a non-winning
                        // `futility_value` rules out a win, so `best_value` is
                        // never decisive here.
                        if best_value <= futility_value && !is_win(futility_value) {
                            best_value = futility_value;
                        }
                        continue;
                    }
                    lmr_depth = lmr_depth.max(0);
                    if !pos.see_ge(mv, -25 * lmr_depth * lmr_depth) {
                        continue;
                    }
                }
            }

            // Step 15. Singular extension: re-enter **this** node with `move`
            // excluded, and if every other move fails low under a reduced null
            // window the ttMove is singular and gets extended.
            //
            // `(ttData.bound & BOUND_LOWER)` is a **bit** test, so Exact passes
            // it too. Every `ttData.value` here is the ply-adjusted `tt_value`,
            // the reference having reassigned it at Step 4.
            if !root_node
                && Some(mv) == tt_move
                && !excluded_move.is_ok()
                && depth >= 6 + self.stack[s].tt_pv as i32
                && is_valid(tt_value)
                && !is_decisive(tt_value)
                && bound_matches(tt_data.bound, true)
                && tt_data.depth >= depth - 3
                && !self.is_shuffling(mv, capture, ply, pos)
                && !self.seek_mate
            {
                let singular_beta = tt_value
                    - (947 * depth + 970 * (self.stack[s].tt_pv && !pv_node) as i32 * depth) / 1024;
                let singular_depth = new_depth / 2;

                // Re-enter on the **same** node — no `do_move`, same ply, same
                // stack cell — so any field the inner search overwrites is
                // shared, exactly as it is in the reference.
                self.stack[s].excluded_move = mv;
                self.pv_node = false;
                self.read_tt = true;
                let s_value = self.search(
                    pos,
                    ply,
                    singular_beta - 1,
                    singular_beta,
                    singular_depth,
                    cut_node,
                    false,
                    prior_captured,
                    None,
                );
                self.stack[s].excluded_move = Move::none();

                if s_value < singular_beta {
                    let corr_val_adj = correction_value.abs() / 201447;
                    let double_margin = -2 + 191 * pv_node as i32
                        - 161 * (!tt_capture) as i32
                        - corr_val_adj
                        - 383 * self.histories.tt_move.get() / 32768
                        - (ply > self.root_depth) as i32 * 37;

                    // The shogi build extends by at most two plies here: with
                    // shogi's larger branching factor a third ply costs
                    // strength (yaneurao/YaneuraOu#365).
                    extension = 1 + (s_value < singular_beta - double_margin) as i32;

                    // The **node's** remaining depth, so the remaining moves' LMR
                    // and the final TT-store depth both observe this bump.
                    depth += 1;
                }
                // Multi-cut pruning: if excluding the assumed fail-high ttMove
                // still fails high over beta, this is not a singular node.
                else if s_value >= beta && !is_decisive(s_value) {
                    self.histories.tt_move.update(-396 - 102 * depth);
                    // The value the reduced search proved also corrects the
                    // static eval.
                    let se = self.stack[s].static_eval;
                    if !in_check && s_value > se {
                        let bonus = ((s_value - se) * 704 / 1024).clamp(-256, 256);
                        update_correction_history(
                            &mut self.histories,
                            pos,
                            &self.stack[..],
                            s,
                            1098 * bonus / 1024,
                        );
                    }
                    return s_value;
                }
                // Negative extension.
                else if tt_value >= beta || cut_node {
                    extension = -3;
                }
            }

            // Make the move. The root effort counts the move's own node.
            let node_count = self.nodes;
            let acc_delta = MoveDelta::from_move(pos, mv);
            self.stack[s].capture_to_attacked = capture && threats.get(pos).attacks(mv.to_sq());
            self.nodes += 1;
            let undo = pos.do_move_with_check(mv, gives_check);
            self.stack[s].current_move = mv;
            self.stack[s].cont_hist =
                ContinuationHistory::plane_index(in_check, capture, moved_piece, mv.to_sq());
            self.stack[s].cont_corr =
                ContinuationCorrectionHistory::plane_index(moved_piece, mv.to_sq());
            self.push_accumulator(pos, &acc_delta);
            new_depth += extension;

            // A non-PV node at depth one skips the reduction adjustments, as
            // YaneuraOu does; `stat_score` then keeps the value it held before
            // this move.
            if pv_node || depth > 1 {
                // Read **live**, so it reflects any singular flip from this or an
                // earlier move in the loop. A missing table value (`VALUE_NONE`)
                // compares above every alpha, so the value term tests it first, as
                // YaneuraOu does.
                if self.stack[s].tt_pv {
                    r -= 3188
                        + pv_node as i32 * 986
                        + (is_valid(tt_value) && tt_value > alpha) as i32 * 889
                        + (tt_data.depth >= depth) as i32 * (834 + cut_node as i32 * 933);
                }
                r += 696;
                r -= move_count * 70;
                r -= correction_value.abs() / 25622;
                if cut_node {
                    r += 4267 + 1031 * tt_move.is_none() as i32;
                }
                if tt_capture {
                    r += 1057;
                }
                if self.stack[s + 1].cutoff_cnt > 1 {
                    r += 257
                        + 1061 * (self.stack[s + 1].cutoff_cnt > 2) as i32
                        + 1154 * all_node as i32;
                } else if Some(mv) == tt_move {
                    r -= 1909;
                }
                let stat_score =
                    self.move_stat_score(us, moved_piece, mv, s, capture, undo.captured());
                self.stack[s].stat_score = stat_score;
                r -= stat_score * 429 / 4096;
                // A quiet move that has a deficit against alpha to recover is
                // reduced less.
                if !capture && !is_decisive(alpha) {
                    r += 3 * (alpha - eval).clamp(-64, 96);
                }
                if all_node {
                    r += r * 268 / (256 * depth + 286);
                }
                // Mate-seeking mode reduces non-checking moves more and checking
                // moves less.
                if self.seek_mate && r > 0 {
                    r += (if gives_check { -r } else { r }) / 4;
                }
            }

            // Late-move reduction / extension. A negative reduction may extend
            // the move by up to two plies, but not deep in the tree relative to
            // the root depth.
            let mut value: Value = best_value;
            if depth >= 2 && move_count > 1 {
                let max_extension = if ply < 2 * self.root_depth { 2 } else { 0 };
                let d = (new_depth + (-r / 1024).min(max_extension)).max(1) + pv_node as i32;
                self.stack[s].reduction = new_depth - d;
                self.pv_node = false;
                self.read_tt = true;
                value = -self.search(
                    pos,
                    ply + 1,
                    -(alpha + 1),
                    -alpha,
                    d,
                    true,
                    false,
                    undo.captured(),
                    None,
                );
                self.stack[s].reduction = 0;
                if value > alpha {
                    let do_deeper = d < new_depth && value > best_value + 58;
                    let do_shallower = value < best_value + 8;
                    new_depth += do_deeper as i32 - do_shallower as i32;
                    if new_depth > d {
                        value = -self.search(
                            pos,
                            ply + 1,
                            -(alpha + 1),
                            -alpha,
                            new_depth,
                            !cut_node,
                            false,
                            undo.captured(),
                            None,
                        );
                    }
                    update_continuation_histories(
                        &mut self.histories,
                        &self.stack[..],
                        s,
                        moved_piece,
                        mv.to_sq(),
                        1305,
                    );
                }
            }
            // Step 18. Full-depth search when LMR is skipped.
            else if !pv_node || move_count > 1 {
                if tt_move.is_none() {
                    r += 1244;
                }
                let nd = new_depth - (r > 5114) as i32 - (r > 5309 && new_depth > 2) as i32;
                self.pv_node = false;
                self.read_tt = true;
                value = -self.search(
                    pos,
                    ply + 1,
                    -(alpha + 1),
                    -alpha,
                    nd,
                    !cut_node,
                    false,
                    undo.captured(),
                    None,
                );
            }

            // PV full-window search.
            if pv_node && (move_count == 1 || value > alpha) {
                self.stack[s + 1].pv.clear();
                // Every root move is searched at depth 1 or more, so a root
                // search never ends in a one-move PV straight out of the
                // quiescence search.
                if root_node
                    || (Some(mv) == tt_move
                        && ((is_valid(tt_value) && is_decisive(tt_value) && tt_data.depth > 0)
                            || tt_data.depth > 1))
                {
                    new_depth = new_depth.max(1);
                }
                self.pv_node = true;
                self.read_tt = true;
                value = -self.search(
                    pos,
                    ply + 1,
                    -beta,
                    -alpha,
                    new_depth,
                    false,
                    true,
                    undo.captured(),
                    None,
                );
            }

            // Step 19. Undo move.
            pos.undo_move(mv, undo);
            self.pop_accumulator();

            // A stop inside this move's subtree makes the returned value
            // untrustworthy, so nothing — best move, PV, root-move list, TT —
            // may be updated from it.
            if self.stopped {
                return VALUE_DRAW;
            }

            // Step 20. Root-node special processing: fold this move's result
            // into its `RootMove` before the generic best-move logic. A searched
            // root move is always in the list, so the `if let` is only for
            // totality.
            if let Some(rms) = root_moves.as_deref_mut()
                && let Some(rm) = rms.iter_mut().find(|rm| rm.mv == mv)
            {
                let ms_init: i64 = -(VALUE_INFINITE as i64 * VALUE_INFINITE as i64);
                let n = self.nodes - node_count;
                rm.effort += n;
                let (w, w_mss) = root_score_weights(n, rm.effort);
                rm.average_score = if rm.average_score == -VALUE_INFINITE {
                    value
                } else {
                    root_score_ema(value as i64, rm.average_score as i64, w)
                };
                let value_sq = value as i64 * (value as i64).abs();
                rm.mean_squared_score = if rm.mean_squared_score == ms_init {
                    value_sq
                } else {
                    root_score_ema(value_sq, rm.mean_squared_score, w_mss) as i64
                };

                if move_count == 1 || value > alpha {
                    rm.score = value;
                    rm.uci_score = value;
                    rm.sel_depth = self.sel_depth;
                    rm.unset_inexact();
                    if value >= beta {
                        rm.inexact_lower = true;
                        rm.uci_score = beta;
                    } else if value <= alpha {
                        rm.inexact_upper = true;
                        rm.uci_score = alpha;
                    }
                    rm.pv.clear();
                    rm.pv.push(mv);
                    rm.pv.extend(self.stack[s + 1].pv.iter().copied());

                    // How often the best move changes within an iteration, for
                    // time management. Only the first PV line counts, and only a
                    // *change*.
                    if move_count > 1 && self.pv_idx == 0 {
                        match &self.best_move_tally {
                            Some((slots, idx)) => {
                                slots[*idx].fetch_add(1, Ordering::Relaxed);
                            }
                            None => self.best_move_changes += 1.0,
                        }
                    }
                } else {
                    // Sunk to the lowest value; the stable sort keeps its
                    // position.
                    rm.score = -VALUE_INFINITE;
                }
            }

            // Step 20 (cont). Check for a new best move.
            let inc = ((value == best_value)
                && (ply + 2 >= self.root_depth)
                && ((self.nodes as i32) & 14) == 0
                && !is_win(value.abs() + 1)) as i32;
            if value + inc > best_value {
                best_value = value;
                if value + inc > alpha {
                    best_move = mv;
                    // Updated even on a fail high, but not at the root, where
                    // the PV is the `RootMove`'s.
                    if pv_node && !root_node {
                        self.update_pv(ply, mv);
                    }
                    if value >= beta {
                        self.stack[s].cutoff_cnt += ((extension < 2) || pv_node) as i32;
                        break;
                    }
                    if depth > 3 && depth < 12 && !is_decisive(value) {
                        depth -= 3;
                    }
                    alpha = value;
                }
            }
            if mv != best_move && move_count <= SEARCHED_LIST_CAPACITY as i32 {
                if capture {
                    captures_searched.push(mv);
                } else {
                    quiets_searched.push(mv);
                }
            }
        }

        // -----------------------------------------------------------------
        // Step 21-23. Mate check, stat updates, TT write.
        // -----------------------------------------------------------------
        if best_value >= beta && !is_decisive(best_value) && !is_decisive(alpha) {
            best_value = (best_value * depth + beta) / (depth + 1);
        }

        if move_count == 0 {
            best_value = if excluded_move.is_ok() {
                alpha
            } else {
                mated_in(ply)
            };
        } else if best_move.is_ok() {
            update_all_stats(
                &mut self.histories,
                pos,
                &self.stack[..],
                s,
                best_move,
                prev_sq,
                quiets_searched.as_slice(),
                captures_searched.as_slice(),
                // A best value at or above the static evaluation updates the
                // histories one ply deeper.
                depth + (!in_check && static_eval <= best_value) as i32,
                tt_move.unwrap_or(Move::none()),
                prior_capture,
                &mut threats,
            );
            if !pv_node {
                self.histories
                    .tt_move
                    .update(if Some(best_move) == tt_move {
                        948
                    } else {
                        -786
                    });
            }
        } else if !prior_capture && let Some(psq) = prev_sq {
            let mut bonus_scale = -235;
            bonus_scale -= self.stack[s - 1].stat_score / 109;
            bonus_scale += (59 * depth).min(431);
            bonus_scale += 200 * (self.stack[s - 1].move_count > 8) as i32;
            bonus_scale += 152 * (!in_check && best_value <= static_eval - 111) as i32;
            bonus_scale += 153
                * (!self.stack[s - 1].in_check && best_value <= -self.stack[s - 1].static_eval - 64)
                    as i32;
            bonus_scale = bonus_scale.max(0);
            let scaled_bonus = (148 * depth - 83).min(1217) * bonus_scale;
            if let Some(pc) = pos.board().get(psq) {
                update_continuation_histories(
                    &mut self.histories,
                    &self.stack[..],
                    s - 1,
                    pc,
                    psq,
                    scaled_bonus * 286 / 16384,
                );
                self.histories.main.update(
                    us.flip(),
                    self.stack[s - 1].current_move,
                    scaled_bonus * 212 / 32768,
                );
                let not_pawn = pc.kind != PieceKind::Pawn || pc.promoted;
                if not_pawn && !self.stack[s - 1].current_move.is_promote() {
                    self.histories.shared.pawn_update(
                        pos.pawn_key(),
                        pc,
                        psq,
                        scaled_bonus * 329 / 8192,
                    );
                }
            }
        } else if prior_capture
            && let Some(psq) = prev_sq
            && let Some(pc) = pos.board().get(psq)
            && let Some(cap) = prior_captured
        {
            let attacked = self.stack[s - 1].capture_to_attacked;
            self.histories.capture.update(pc, psq, attacked, cap, 847);
        }

        if best_value <= alpha {
            self.stack[s].tt_pv = self.stack[s].tt_pv || self.stack[s - 1].tt_pv;
        }

        // At the root, PV lines beyond the first must **not** overwrite the TT:
        // their reduced windows would poison the entry the first line wrote.
        let skip_tt_write = excluded_move.is_ok() || (root_node && self.pv_idx != 0);
        if !skip_tt_write {
            let bound = if best_value >= beta {
                Bound::Lower
            } else if pv_node && best_move.is_ok() {
                Bound::Exact
            } else {
                Bound::Upper
            };
            let store_depth = if move_count != 0 {
                depth
            } else {
                (MAX_PLY - 1).min(depth + 6)
            };
            self.tt_store(
                tt_slot,
                pos_key,
                value_to_tt(best_value, ply),
                self.stack[s].tt_pv,
                bound,
                store_depth,
                move16_of(best_move),
                unadjusted_static_eval,
            );
        }

        // Correction-history update.
        if !(in_check || (best_move.is_ok() && Self::is_capture(pos, best_move)))
            && (best_value > static_eval) == best_move.is_ok()
        {
            let sign = if best_move.is_ok() { 12 } else { 19 };
            let bonus = ((best_value - static_eval) * depth * sign / 128).clamp(-256, 256);
            update_correction_history(
                &mut self.histories,
                pos,
                &self.stack[..],
                s,
                1057 * bonus / 1024,
            );
        }

        best_value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use attic_eval::{
        FC_0_PADDED_INPUT_DIMS, HIDDEN_SIZE, HIDDEN1_DIMS, NetHeader, NnueNetwork,
        NnueNetworkBuilder,
    };
    use attic_state::{Piece, PieceKind, Square, format_usi_move, parse_sfen};
    use attic_storage::{Bound, TTData, TranspositionTable};

    // A network whose every position evaluates to 0, so that the qsearch
    // arithmetic can be exercised against a known static eval.
    const LANE_A: usize = 0;
    const LANE_B: usize = HIDDEN_SIZE / 2;

    fn zero_net() -> NnueNetwork {
        // The FT stays zero, and each stack routes the two live lanes to the
        // score through the fc_0 shortcut row.
        let header = NetHeader {
            version: 0,
            hash: 0,
            arch_id: "synthetic".to_string(),
        };
        let mut b = NnueNetworkBuilder::new(header, [0u8; 32]);
        let row = HIDDEN1_DIMS * FC_0_PADDED_INPUT_DIMS;
        for s in 0..b.layer_stacks() {
            let w = b.fc_0_weights_mut(s);
            w[row + LANE_A] = 1;
            w[row + LANE_B] = 1;
        }
        b.build()
    }

    fn pos(sfen: &str) -> Position {
        parse_sfen(sfen).expect("valid SFEN")
    }

    fn fresh_tt() -> TranspositionTable {
        let mut t = TranspositionTable::new();
        t.resize(1); // 1 MiB is plenty for these tiny trees.
        t
    }

    fn legal_moves(p: &Position) -> Vec<Move> {
        let mut v = Vec::new();
        p.generate_legal_all(&mut v);
        v
    }

    fn captures(p: &Position) -> Vec<Move> {
        legal_moves(p)
            .into_iter()
            .filter(|&m| !m.is_drop() && p.board().get(m.to_sq()).is_some())
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn prewrite(
        table: &mut TranspositionTable,
        p: &Position,
        value: Value,
        pv: bool,
        bound: Bound,
        depth: i32,
        mv: u16,
        eval: Value,
    ) {
        let key = p.key();
        let generation = table.generation();
        let (_f, _d, w) = table.probe(key, |m| p.to_move(m).is_some());
        w.write(key, value, pv, bound, depth, mv, eval, generation);
    }

    fn probe_root(table: &mut TranspositionTable, p: &Position) -> (bool, TTData) {
        let (f, d, _w) = table.probe(p.key(), |m| p.to_move(m).is_some());
        (f, d)
    }

    /// Path to the real, never-committed SFNN-1536 network.
    fn real_nn_bin() -> std::path::PathBuf {
        let crate_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        crate_dir.join("../../eval/nn.bin")
    }

    /// With either static evaluation missing, the sum is 0 rather than a sum
    /// that carries `VALUE_NONE` as a number.
    #[test]
    fn static_eval_diff_is_zero_when_either_value_is_missing() {
        assert_eq!(static_eval_diff(VALUE_NONE, 100), 0);
        assert_eq!(static_eval_diff(-100, VALUE_NONE), 0);
        assert_eq!(static_eval_diff(VALUE_NONE, VALUE_NONE), 0);
        assert_eq!(static_eval_diff(-80, 300), 220);
        assert_eq!(static_eval_diff(150, -300), -150);
    }

    /// The three readers of the sum, each with one value missing: the
    /// opponent-worsening flag, the depth decrease after a prior reduction, and
    /// the evaluation-difference history bonus all see 0.
    #[test]
    fn a_missing_static_eval_reaches_every_use_as_zero() {
        // A node in check two plies below the root: its static evaluation is
        // the pre-root cell's `VALUE_NONE`, while its parent's is real.
        let diff = static_eval_diff(-120, VALUE_NONE);
        // Not worsening, so a prior reduction of 3 deepens by one; and no
        // decrease, which a sum above 166 would trigger.
        assert_eq!(hindsight_depth(3, 6, diff), (false, 7));
        assert_eq!(hindsight_depth(2, 6, diff), (false, 6));
        // The bonus is the one for an unchanged evaluation.
        assert_eq!(eval_diff_bonus_q8(diff), 15360);

        // The parent's evaluation missing, this node's real.
        let diff = static_eval_diff(VALUE_NONE, 40);
        assert_eq!(hindsight_depth(3, 6, diff), (false, 7));
        assert_eq!(hindsight_depth(2, 6, diff), (false, 6));
        assert_eq!(eval_diff_bonus_q8(diff), 15360);

        // For contrast, real values summing above 166: worsening, no deepening,
        // one ply shallower, and the lowest bonus.
        let diff = static_eval_diff(-100, 300);
        assert_eq!(hindsight_depth(3, 6, diff), (true, 5));
        assert_eq!(eval_diff_bonus_q8(diff), -48896 + 15360);
    }

    /// A search with the accumulator self-check armed, so that
    /// `evaluate_with(acc) == evaluate(refresh)` is asserted at **every**
    /// evaluation point. It needs the real network's nonzero weights: against a
    /// zero one a wrong accumulator would not change the eval.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn differential_accumulator_matches_refresh_at_every_eval_site() {
        let path = real_nn_bin();
        if !path.exists() {
            eprintln!("skipping: {} not present", path.display());
            return;
        }
        let net = attic_eval::load_network(&path).expect("real nn.bin loads");
        let tt = fresh_tt();

        // Hand-heavy and sparse fixtures, to exercise drops, promoted pieces and
        // the frequent king moves that drive the refresh path.
        const FIXTURES: [&str; 3] = [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
            "2k6/9/4+R4/8P/9/1n7/9/9/6K2 b B2Pgp 1",
        ];
        for sfen in FIXTURES {
            let mut p = pos(sfen);
            let mut q = QSearch::new(&net, &tt);
            q.set_verify_accumulator(true);
            // Enough to cover qsearch, the interior move loop, null moves and
            // ProbCut — every evaluation site.
            q.run_search(&mut p, -VALUE_INFINITE, VALUE_INFINITE, 5, false, true);
        }
    }

    // -----------------------------------------------------------------
    // Value / depth helper unit tests.
    // -----------------------------------------------------------------

    #[test]
    fn value_tt_roundtrip_shifts_mate_scores_by_ply() {
        assert_eq!(value_to_tt(123, 5), 123);
        assert_eq!(value_from_tt(123, 5), 123);
        let win = mate_in(20); // 31980
        assert!(is_win(win));
        assert_eq!(value_to_tt(win, 5), win + 5);
        assert_eq!(value_from_tt(value_to_tt(win, 5), 5), win);
        let loss = mated_in(20); // -31980
        assert!(is_loss(loss));
        assert_eq!(value_to_tt(loss, 5), loss - 5);
        assert_eq!(value_from_tt(value_to_tt(loss, 5), 5), loss);
        assert_eq!(value_from_tt(VALUE_NONE, 5), VALUE_NONE);
    }

    #[test]
    fn decisive_boundaries_match_the_pin() {
        assert!(is_win(VALUE_TB_WIN_IN_MAX_PLY));
        assert!(!is_win(VALUE_TB_WIN_IN_MAX_PLY - 1)); // == VALUE_MAX_EVAL
        assert!(is_loss(-VALUE_TB_WIN_IN_MAX_PLY));
        assert!(!is_loss(-VALUE_TB_WIN_IN_MAX_PLY + 1));
        assert!(is_decisive(mate_in(1)));
        assert!(!is_decisive(0));
        assert_eq!(VALUE_MAX_EVAL, 31753);
        assert_eq!(mate_in(1), 31999);
        assert_eq!(mated_in(0), -32000);
    }

    #[test]
    fn value_draw_dither_is_keyed_on_bit_one() {
        assert_eq!(value_draw(0), -1);
        assert_eq!(value_draw(1), -1); // bit 1 clear
        assert_eq!(value_draw(2), 1); // bit 1 set
        assert_eq!(value_draw(3), 1);
        assert_eq!(value_draw(4), -1);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn draw_value_table_matches_defaults_and_contempt() {
        let net = zero_net();
        let table = fresh_tt();
        let mut q = QSearch::new(&net, &table);
        q.root_us = Color::Black;
        q.draw_contempt = DRAW_VALUE_OPTION_DEFAULT * PAWN_VALUE / 100; // -1

        // `REPETITION_DRAW` is contempt-signed.
        assert_eq!(q.draw_value(RepetitionState::Draw, Color::Black), -1);
        assert_eq!(q.draw_value(RepetitionState::Draw, Color::White), 1);
        assert_eq!(q.draw_value(RepetitionState::Win, Color::Black), VALUE_MATE);
        assert_eq!(
            q.draw_value(RepetitionState::Lose, Color::Black),
            -VALUE_MATE
        );
        assert_eq!(
            q.draw_value(RepetitionState::Superior, Color::Black),
            VALUE_MAX_EVAL
        );
        assert_eq!(
            q.draw_value(RepetitionState::Inferior, Color::Black),
            -VALUE_MAX_EVAL
        );
        // The default contempt truncates toward zero.
        assert_eq!(q.draw_contempt, -1);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn set_draw_value_signs_the_repetition_draw_row_per_side() {
        // The `REPETITION_DRAW` row is `+contempt` for the root side and
        // `-contempt` for the opponent.
        let net = zero_net();
        let table = fresh_tt();
        let mut q = QSearch::new(&net, &table);

        q.root_us = Color::Black;
        let contempt = 500 * PAWN_VALUE / 100; // 450
        q.set_draw_value(contempt);
        assert_eq!(q.draw_value(RepetitionState::Draw, Color::Black), contempt);
        assert_eq!(q.draw_value(RepetitionState::Draw, Color::White), -contempt);

        // The same mechanism from the opposite root side.
        q.root_us = Color::White;
        let contempt_w = 300 * PAWN_VALUE / 100; // 270
        q.set_draw_value(contempt_w);
        assert_eq!(
            q.draw_value(RepetitionState::Draw, Color::White),
            contempt_w
        );
        assert_eq!(
            q.draw_value(RepetitionState::Draw, Color::Black),
            -contempt_w
        );

        assert_eq!(q.draw_value(RepetitionState::Win, Color::Black), VALUE_MATE);
        assert_eq!(
            q.draw_value(RepetitionState::Superior, Color::White),
            VALUE_MAX_EVAL
        );
    }

    // -----------------------------------------------------------------
    // Stand-pat.
    // -----------------------------------------------------------------

    const TWO_KINGS: &str = "4k4/9/9/9/9/9/9/9/4K4 b - 1";

    #[test]
    #[cfg_attr(miri, ignore)]
    fn stand_pat_cutoff_adjusts_and_writes_unsearched_lower_bound() {
        let net = zero_net();
        let mut table = fresh_tt();
        let p = pos(TWO_KINGS);
        assert!(!p.in_check());

        // A stand pat over beta returns a weighted mean of the two: the eval of
        // -1 (the fresh correction tables) and beta of -4 give
        // `(441 * -1 + 583 * -4) / 1024 == -2`.
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.run(&mut p.clone(), -5, -4, false, true)
        };
        assert_eq!(out.value, (-441 + 583 * -4) / 1024);
        assert_eq!(out.nodes, 0, "stand pat returns before any do_move");

        // The stand pat is stored as the raw eval alone, with no value.
        let (found, data) = probe_root(&mut table, &p);
        assert!(found);
        assert_eq!(data.depth, DEPTH_UNSEARCHED);
        assert_eq!(data.bound, Bound::Lower);
        assert_eq!(data.value, VALUE_NONE);
        assert_eq!(data.eval, 0);
        assert!(!data.is_pv);
    }

    // -----------------------------------------------------------------
    // Futility / SEE pruning — one position, three alpha regimes.
    // -----------------------------------------------------------------

    // The position's one capture, a lance taking a defended pawn, has
    // `SEE == PawnValue - LanceValue`. It is non-checking, and there is no
    // 1-ply mate.
    const LANCE_SEE: &str = "g7k/p8/L8/9/9/9/9/9/8K b - 1";

    fn lance_capture(p: &Position) -> Move {
        // Landing on the enemy second rank, the capture has both a promoting and
        // a non-promoting variant. They share a `from` and a `to`, hence the same
        // SEE and victim, so either stands for the one the picker searches.
        let target = Square::new(8, 1).unwrap();
        captures(p)
            .into_iter()
            .find(|&m| m.to_sq() == target)
            .expect("the lance capture of 9b must exist")
    }

    #[test]
    fn futility_see_preconditions_hold() {
        let p = pos(LANCE_SEE);
        assert!(!p.in_check());
        assert!(p.mate_1ply().is_none());
        let m = lance_capture(&p);
        assert_eq!(p.board().get(m.to_sq()).map(piece_value), Some(90));
        assert!(!p.see_ge(m, -74), "SEE(-225) must fail the -74 gate");
        assert!(p.see_ge(m, -315), "SEE(-225) must clear a -315 gate");
        assert!(!p.see_ge(m, -115), "SEE(-225) must fail a -115 gate");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn futility_first_prune_floors_bestvalue_at_futility_value() {
        // alpha == 405 == futilityBase(315) + PawnValue(90): the first futility
        // test `futilityValue <= alpha` fires, flooring bestValue at 405. The
        // base is one below 316 because the fresh correction tables put the
        // static eval at -1.
        let net = zero_net();
        let table = fresh_tt();
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.run(&mut pos(LANCE_SEE), 405, 406, false, true)
        };
        assert_eq!(out.value, 405);
        assert_eq!(out.nodes, 0, "the only capture is futility-pruned");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn futility_see_branch_floors_bestvalue_at_min_alpha_base() {
        // alpha == 200: futilityValue(405) > alpha, but SEE(-225) < alpha -
        // futilityBase (== -115), so the SEE branch fires with the floor
        // `min(alpha, futilityBase) == min(200, 315) == 200`.
        let net = zero_net();
        let table = fresh_tt();
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.run(&mut pos(LANCE_SEE), 200, 201, false, true)
        };
        assert_eq!(out.value, 200);
        assert_eq!(out.nodes, 0);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn see_minus_74_skips_a_losing_capture() {
        // alpha == 0: futility does not prune (futilityValue 405 > 0, SEE clears
        // alpha - base == -315), so the capture reaches the `!see_ge(m, -74)`
        // gate and is skipped there (SEE -225 < -74). No node is searched, and
        // the stand pat of -1 (the fresh correction tables) is returned.
        let net = zero_net();
        let table = fresh_tt();
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.run(&mut pos(LANCE_SEE), 0, 1, false, true)
        };
        assert_eq!(out.value, -1);
        assert_eq!(out.nodes, 0, "the losing capture is SEE(-74)-skipped");
    }

    // -----------------------------------------------------------------
    // moveCount pruning + its prevSq / givesCheck exemptions.
    // -----------------------------------------------------------------

    // Black rook on 5e has three MVV-distinct captures (bishop 855, gold 540,
    // pawn 90), none checking, and no 1-ply mate. After either of the two
    // top-MVV captures White has no capture, so those children stand pat
    // immediately.
    const THREE_CAPTURES: &str = "6k2/9/9/9/b3R3g/9/4p4/9/K8 b - 1";

    #[test]
    #[cfg_attr(miri, ignore)]
    fn movecount_prune_drops_the_third_capture() {
        let p = pos(THREE_CAPTURES);
        assert!(!p.in_check());
        assert!(p.mate_1ply().is_none());
        assert_eq!(captures(&p).len(), 3, "fixture must offer three captures");

        let net = zero_net();
        let table = fresh_tt();
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.run(&mut p.clone(), 0, 1, false, true)
        };
        // Two captures searched (each child stand-pats: no deeper do_move); the
        // 3rd (lowest-MVV pawn) is pruned by `moveCount > 2` — it is NOT
        // SEE/futility-pruned (its SEE and futilityValue both clear the gates),
        // so `nodes == 2` isolates the moveCount prune.
        assert_eq!(out.nodes, 2);
        assert_eq!(out.value, 0);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn prevsq_exemption_lets_a_recapture_past_movecount_pruning() {
        // Same position, but drive qsearch directly with `(ss-1)->currentMove`
        // set so `prevSq == 5g` (the pawn-capture's target). The 3rd capture is
        // then a "recapture" (to == prevSq), exempt from the moveCount block, so
        // it is searched too: `nodes == 3` rather than 2.
        let net = zero_net();
        let table = fresh_tt();
        let mut p = pos(THREE_CAPTURES);
        let mut q = QSearch::new(&net, &table);
        q.root_us = p.side_to_move();
        q.draw_contempt = DRAW_VALUE_OPTION_DEFAULT * PAWN_VALUE / 100;
        q.pv_node = false;
        q.read_tt = true;
        q.nodes = 0;
        // A dummy previous move whose destination is 5g (internal (4,6)).
        let prev = Move::make(
            Square::new(4, 5).unwrap(),
            Square::new(4, 6).unwrap(),
            Piece::new(PieceKind::Pawn, Color::White),
        );
        q.stack[STACK_BASE - 1].current_move = prev;
        // With a previous move, the fresh continuation-correction tables lift
        // the static eval to 1, so the window sits one higher than the
        // no-previous-move test's to keep the stand pat from cutting.
        let _ = q.qsearch(&mut p, 0, 1, 2);
        assert_eq!(q.nodes, 3, "the recapture is exempt from moveCount pruning");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn correction_value_on_fresh_tables() {
        // On fresh correction tables (unified channels all -5,
        // continuation-correction all 5), the correction lowers the eval by 1 at
        // ply 0 (prev move not ok ⇒ the continuation term is the constant 76511)
        // and leaves it unchanged at a deeper ply with a real previous move
        // (continuation term (8335 + 8337 + 6237) * 5).
        let net = zero_net();
        let table = fresh_tt();
        let mut q = QSearch::new(&net, &table);

        const SFENS: &[&str] = &[
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "4k4/9/9/4p4/4G4/9/9/9/4K4 b - 1",
            "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
        ];
        for sfen in SFENS {
            let p = pos(sfen);

            let unified = -5 * (14120 + 9650 + 2 * 12401);
            assert_eq!(unified, -242860);

            // Ply 0: (ss-1) has no move.
            q.stack[QSearch::si(0) - 1].current_move = Move::none();
            let cv0 = q.correction_value(&p, 0);
            assert_eq!(cv0, unified + 76511, "ply 0 (`{sfen}`)");

            // A deeper ply with a real previous move landing on an occupied
            // square. Use black pawn 5e→5d on the second fixture,
            // but any move whose `to` holds a piece works; drive it structurally
            // by pushing the side-to-move's own piece key. Here we just set a
            // previous move whose destination is occupied on the board.
            let occupied = (0..81u8)
                .filter_map(attic_state::Square::from_index)
                .find(|&sq| p.board().get(sq).is_some())
                .unwrap();
            let piece = p.board().get(occupied).unwrap();
            let from = (0..81u8)
                .filter_map(attic_state::Square::from_index)
                .find(|&sq| p.board().get(sq).is_none())
                .unwrap();
            let prev = Move::make(from, occupied, piece);
            q.stack[QSearch::si(2) - 1].current_move = prev;
            let cv2 = q.correction_value(&p, 2);
            assert_eq!(cv2, unified + (8335 + 8337 + 6237) * 5, "ply 2 (`{sfen}`)");

            // The corrected eval is one lower at ply 0 and unchanged at ply 2,
            // up to the clamp.
            for v in [-31000, -500, 0, 123, 30000] {
                assert_eq!(
                    to_corrected_static_eval(v, cv0),
                    to_corrected_static_eval(v - 1, 0),
                    "corrected eval must be one lower (`{sfen}`, v={v})",
                );
                assert_eq!(
                    to_corrected_static_eval(v, cv2),
                    to_corrected_static_eval(v, 0),
                );
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn leaf_qsearch_correction_value_reads_live_worker_update() {
        // A leaf `correction_value` read must reflect an update made to the one
        // live worker correction table *before* the call — there is
        // no qsearch-private correction duplicate to fall out of sync.
        let net = zero_net();
        let table = fresh_tt();
        let mut q = QSearch::new(&net, &table);
        let p = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
        q.stack[QSearch::si(0) - 1].current_move = Move::none();

        let before = q.correction_value(&p, 0);
        // Gravity-update the pawn channel from its -5 init to its limit
        // (`+1024`), read live and weighted by 14120 in `correction_value`.
        q.histories
            .shared
            .correction_update(p.pawn_key(), CorrChannel::Pawn, 1_000_000);
        let after = q.correction_value(&p, 0);
        assert_eq!(
            after - before,
            14120 * (1024 + 5),
            "correction_value must read the live worker pawn channel (+1029 × weight 14120)"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn leaf_qsearch_value_reflects_worker_correction_update() {
        // End-to-end: a quiet, not-in-check startpos qsearch stand-pats to the
        // corrected static eval. With the zero-eval network the uncorrected eval
        // is 0 and the fresh tables correct it to -1, so a correction update
        // made before `run` must shift the returned value if the leaf really
        // reads the live tables.
        let net = zero_net();
        let p = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");

        let base = {
            let table = fresh_tt();
            let mut q = QSearch::new(&net, &table);
            q.run(&mut p.clone(), -VALUE_INFINITE, VALUE_INFINITE, true, true)
                .value
        };

        let bumped = {
            let table = fresh_tt();
            let mut q = QSearch::new(&net, &table);
            // Saturate the pawn channel so `cv / 131072` is a nonzero shift.
            for _ in 0..64 {
                q.histories
                    .shared
                    .correction_update(p.pawn_key(), CorrChannel::Pawn, 1_000_000);
            }
            q.run(&mut p.clone(), -VALUE_INFINITE, VALUE_INFINITE, true, true)
                .value
        };

        assert_eq!(base, -1, "fresh tables ⇒ a correction of -1");
        assert_ne!(
            base, bumped,
            "leaf qsearch value must reflect the live worker correction update"
        );
    }

    // A gold capture that delivers checkmate, backed by a lance behind it.
    const CAPTURE_MATE: &str = "k8/p8/G8/9/9/9/9/9/L7K b - 1";

    #[test]
    #[cfg_attr(miri, ignore)]
    fn givescheck_exemption_searches_a_checking_capture_under_futility() {
        let p = pos(CAPTURE_MATE);
        assert!(!p.in_check());
        let caps = captures(&p);
        assert_eq!(caps.len(), 1);
        let m = caps[0];
        assert!(p.gives_check(m), "the mating capture gives check");
        assert!(p.see_ge(m, -74), "the mating capture clears the -74 gate");

        // A non-cutoff TT entry makes the node a hit, which skips the 1-ply mate
        // short-circuit so that the mate must be found through the *move loop*.
        // The alpha chosen would futility-prune a non-checking capture, so it is
        // the `givesCheck` exemption that lets this one through.
        let net = zero_net();
        let mut table = fresh_tt();
        prewrite(
            &mut table,
            &p,
            0,
            false,
            Bound::None,
            DEPTH_UNSEARCHED,
            0,
            0,
        );
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.run(&mut p.clone(), 418, 419, false, true)
        };
        assert_eq!(out.value, mate_in(1), "the checking capture mates");
        assert_eq!(out.nodes, 1, "only the mating capture is searched");
    }

    // -----------------------------------------------------------------
    // Quiet-move skip (a quiet TT move dropped by `!capture`).
    // -----------------------------------------------------------------

    const QUIET_CHECK: &str = "k8/9/9/9/4R4/9/9/9/8K b - 1";

    #[test]
    #[cfg_attr(miri, ignore)]
    fn quiet_tt_move_is_dropped_by_the_capture_filter() {
        let p = pos(QUIET_CHECK);
        assert!(!p.in_check());
        assert!(captures(&p).is_empty(), "no captures in this position");
        // A quiet rook move that checks.
        let quiet_check = Move::make(
            Square::new(4, 4).unwrap(),
            Square::new(8, 4).unwrap(),
            Piece::new(PieceKind::Rook, Color::Black),
        );
        assert!(p.gives_check(quiet_check));
        assert!(legal_moves(&p).contains(&quiet_check));

        let net = zero_net();
        let mut table = fresh_tt();
        prewrite(
            &mut table,
            &p,
            0,
            false,
            Bound::None,
            DEPTH_UNSEARCHED,
            move16_of(quiet_check),
            0,
        );
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.run(&mut p.clone(), 0, 1, false, true)
        };
        // The picker yields the quiet check first; `givesCheck` skips the
        // futility block, then `!capture` drops it, so nothing is searched and
        // the stand pat of -1 (the fresh correction tables) is returned.
        assert_eq!(out.nodes, 0);
        assert_eq!(out.value, -1);
    }

    // -----------------------------------------------------------------
    // Mate paths.
    // -----------------------------------------------------------------

    // Black to move and checkmated: a head-gold wall backed by the white king.
    const BLACK_MATED: &str = "4K4/3ggg3/4k4/9/9/9/9/9/9 b - 1";

    #[test]
    #[cfg_attr(miri, ignore)]
    fn no_evasion_in_check_returns_mated_in_ply() {
        let p = pos(BLACK_MATED);
        assert!(p.in_check());
        assert!(legal_moves(&p).is_empty(), "fixture must be checkmate");

        let net = zero_net();
        let table = fresh_tt();
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.run(&mut p.clone(), -VALUE_INFINITE, VALUE_INFINITE, true, true)
        };
        assert_eq!(out.value, mated_in(0)); // -VALUE_MATE
        assert_eq!(out.nodes, 0);
    }

    // Black to move with a 1-ply gold-drop mate (G*8a).
    const MATE_IN_1: &str = "k8/9/G1N6/9/9/9/9/9/8K b G 1";

    #[test]
    #[cfg_attr(miri, ignore)]
    fn mate_1ply_short_circuits_with_exact_tt_write() {
        let p = pos(MATE_IN_1);
        assert!(!p.in_check());
        assert!(p.mate_1ply().is_some());

        let net = zero_net();
        let mut table = fresh_tt();
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.run(&mut p.clone(), -VALUE_INFINITE, VALUE_INFINITE, true, true)
        };
        assert_eq!(out.value, mate_in(1)); // mate_in(ss->ply + 1) at ply 0
        assert_eq!(out.nodes, 0, "the mate is found before any do_move");

        let (found, data) = probe_root(&mut table, &p);
        assert!(found);
        assert_eq!(data.bound, Bound::Exact);
        assert_eq!(data.depth, DEPTH_QS);
        assert_eq!(data.value, mate_in(1), "raw mate score, not value_to_tt'd");
        assert_eq!(data.eval, VALUE_NONE, "unadjustedStaticEval is still NONE");
        assert_eq!(data.move16, move16_of(p.mate_1ply().unwrap()));
    }

    // Black to move with a 1-ply bishop-drop mate (B*2b), the rook on 2c
    // guarding the bishop.
    const MATE_IN_1_DROP: &str = "7nk/8l/7R1/9/9/9/9/9/K8 b R2B4G4S3N3L18P 1";

    /// A mate found by the 1-ply probe at `ply` is `mate_in(ply + 1)` from the
    /// root, so the entry must hold the distance from the node itself,
    /// `mate_in(1)`; otherwise a revisit at the same ply reads back a mate
    /// `ply` plies shorter.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_mate_1ply_at_an_inner_ply_stores_the_distance_from_the_node() {
        let p = pos(MATE_IN_1_DROP);
        assert!(!p.in_check());
        assert_eq!(p.mate_1ply().map(format_usi_move).as_deref(), Some("B*2b"));

        let net = zero_net();
        let mut table = fresh_tt();
        let at_ply_4 = |table: &TranspositionTable| {
            let mut q = QSearch::new(&net, table);
            q.root_us = p.side_to_move();
            q.pv_node = false;
            q.read_tt = true;
            q.qsearch(&mut p.clone(), 4, 0, 1)
        };

        assert_eq!(at_ply_4(&table), mate_in(5));
        let (found, data) = probe_root(&mut table, &p);
        assert!(found);
        assert_eq!(data.bound, Bound::Exact);
        assert_eq!(data.value, mate_in(1));

        // The revisit takes the TT cutoff and reports the same distance.
        assert_eq!(at_ply_4(&table), mate_in(5));
    }

    /// The 1-ply mate store takes its PV flag from this node's table probe.
    /// The stack cell's `tt_pv` is left over from a main-search node at the
    /// same ply, so a `true` there must not reach the entry.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_mate_1ply_store_ignores_a_stale_stack_tt_pv() {
        let p = pos(MATE_IN_1_DROP);
        let net = zero_net();
        let mut table = fresh_tt();
        let value = {
            let mut q = QSearch::new(&net, &table);
            q.root_us = p.side_to_move();
            q.pv_node = false;
            q.read_tt = true;
            q.stack[QSearch::si(4)].tt_pv = true;
            q.qsearch(&mut p.clone(), 4, 0, 1)
        };

        assert_eq!(value, mate_in(5));
        let (found, data) = probe_root(&mut table, &p);
        assert!(found);
        assert_eq!(data.bound, Bound::Exact);
        assert!(
            !data.is_pv,
            "the stack cell's stale tt_pv reached the entry"
        );
    }

    /// The main search's 1-ply mate store, under the same contract as
    /// qsearch's.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn search_mate_1ply_at_an_inner_ply_stores_the_distance_from_the_node() {
        let p = pos(MATE_IN_1_DROP);
        let net = zero_net();
        let mut table = fresh_tt();
        let at_ply_4 = |table: &TranspositionTable| {
            let mut q = QSearch::new(&net, table);
            q.root_us = p.side_to_move();
            q.draw_contempt = DRAW_VALUE_OPTION_DEFAULT * PAWN_VALUE / 100;
            q.read_tt = true;
            q.root_depth = 1;
            q.search(&mut p.clone(), 4, 0, 1, 1, true, false, None, None)
        };

        assert_eq!(at_ply_4(&table), mate_in(5));
        let (found, data) = probe_root(&mut table, &p);
        assert!(found);
        assert_eq!(data.bound, Bound::Exact);
        assert_eq!(data.value, mate_in(1));

        assert_eq!(at_ply_4(&table), mate_in(5));
    }

    // -----------------------------------------------------------------
    // Declaration win in the table.
    // -----------------------------------------------------------------

    // Black's king on 5b with ten pieces in the enemy camp and enough points
    // to declare under the default point rule.
    const DECLARES: &str = "+R+R+B+B5/3GKG3/2SGGGS2/9/9/9/9/9/4k4 b R 1";
    // Black's king on 5b next to an empty, unattacked 5a: a `Try` declaration,
    // and nothing under the point rule.
    const TRY_DECLARES: &str = "9/4K4/9/9/9/9/9/9/8k b - 1";

    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_declaration_win_returns_mate_and_stores_move_win() {
        let p = pos(DECLARES);
        assert_eq!(
            declaration_win(&p, &EnteringKingConfig::default()),
            Some(Move::win())
        );
        let net = zero_net();
        let mut table = fresh_tt();
        let at_ply_4 = |table: &TranspositionTable, pv_node: bool| {
            let mut q = QSearch::new(&net, table);
            q.root_us = p.side_to_move();
            q.pv_node = pv_node;
            q.read_tt = true;
            q.qsearch(&mut p.clone(), 4, -VALUE_INFINITE, VALUE_INFINITE)
        };

        assert_eq!(at_ply_4(&table, false), mate_in(5));
        let (found, data) = probe_root(&mut table, &p);
        assert!(found);
        assert_eq!(data.move16, Move::win().move16());
        assert_eq!(data.bound, Bound::Exact);
        assert_eq!(data.depth, DEPTH_QS);
        assert_eq!(data.value, mate_in(1));
        assert_eq!(data.eval, VALUE_NONE);

        // A PV visit takes no TT cutoff and re-verifies the stored win.
        assert_eq!(at_ply_4(&table, true), mate_in(5));
    }

    /// A stored `Move::win()` whose declaration does not hold is a miss: the
    /// 1-ply mate probe, which runs only on a miss, finds the mate and
    /// overwrites the entry.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_treats_a_stale_move_win_as_a_miss() {
        let p = pos(MATE_IN_1_DROP);
        let mate = p.mate_1ply().expect("fixture has a 1-ply mate");
        let net = zero_net();
        let mut table = fresh_tt();
        prewrite(
            &mut table,
            &p,
            0,
            false,
            Bound::Exact,
            DEPTH_QS,
            Move::win().move16(),
            0,
        );
        let value = {
            let mut q = QSearch::new(&net, &table);
            q.root_us = p.side_to_move();
            q.pv_node = true;
            q.read_tt = true;
            q.qsearch(&mut p.clone(), 4, -VALUE_INFINITE, VALUE_INFINITE)
        };

        assert_eq!(value, mate_in(5));
        let (found, data) = probe_root(&mut table, &p);
        assert!(found);
        assert_eq!(data.move16, move16_of(mate));
    }

    fn search_at_ply_4(
        net: &NnueNetwork,
        table: &TranspositionTable,
        p: &Position,
        entering_king: EnteringKingConfig,
    ) -> Value {
        let mut q = QSearch::new(net, table);
        q.root_us = p.side_to_move();
        q.draw_contempt = DRAW_VALUE_OPTION_DEFAULT * PAWN_VALUE / 100;
        q.read_tt = true;
        q.root_depth = 1;
        q.set_entering_king(entering_king);
        q.search(&mut p.clone(), 4, 0, 1, 1, true, false, None, None)
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn search_declaration_win_stores_move_win_and_re_verifies_it() {
        let p = pos(DECLARES);
        let net = zero_net();
        let mut table = fresh_tt();
        let config = EnteringKingConfig::default();

        assert_eq!(search_at_ply_4(&net, &table, &p, config), mate_in(5));
        let (found, data) = probe_root(&mut table, &p);
        assert!(found);
        assert_eq!(data.move16, Move::win().move16());
        assert_eq!(data.bound, Bound::Exact);
        assert_eq!(data.depth, 1 + 6);
        assert_eq!(data.value, mate_in(1));
        assert_eq!(data.eval, VALUE_NONE);

        assert_eq!(search_at_ply_4(&net, &table, &p, config), mate_in(5));
    }

    /// The main search's counterpart of
    /// `qsearch_treats_a_stale_move_win_as_a_miss`: without the miss, the
    /// stored exact 0 would cut the node off.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn search_treats_a_stale_move_win_as_a_miss() {
        let p = pos(MATE_IN_1_DROP);
        let mate = p.mate_1ply().expect("fixture has a 1-ply mate");
        let net = zero_net();
        let mut table = fresh_tt();
        prewrite(
            &mut table,
            &p,
            0,
            false,
            Bound::Exact,
            50,
            Move::win().move16(),
            0,
        );

        assert_eq!(
            search_at_ply_4(&net, &table, &p, EnteringKingConfig::default()),
            mate_in(5)
        );
        let (found, data) = probe_root(&mut table, &p);
        assert!(found);
        assert_eq!(data.move16, move16_of(mate));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn search_try_rule_declaration_stores_nothing() {
        let p = pos(TRY_DECLARES);
        let config = EnteringKingConfig::new(crate::root::EnteringKingRule::Try, &p);
        assert!(declaration_win(&p, &config).is_some_and(|m| m.is_ok()));
        let net = zero_net();
        let mut table = fresh_tt();

        assert_eq!(search_at_ply_4(&net, &table, &p, config), mate_in(5));
        let (found, _data) = probe_root(&mut table, &p);
        assert!(!found);
    }

    /// A PV quiescence visit at ply 4 whose entry holds `mv` with `value`.
    fn qsearch_pv_with_tt_move(
        p: &Position,
        mv: Move,
        value: Value,
        entering_king: EnteringKingConfig,
    ) -> (Value, u64) {
        let net = zero_net();
        let mut table = fresh_tt();
        prewrite(
            &mut table,
            p,
            value,
            true,
            Bound::Lower,
            DEPTH_QS,
            move16_of(mv),
            0,
        );
        let mut q = QSearch::new(&net, &table);
        q.root_us = p.side_to_move();
        q.pv_node = true;
        q.read_tt = true;
        q.set_entering_king(entering_king);
        let value = q.qsearch(&mut p.clone(), 4, -VALUE_INFINITE, VALUE_INFINITE);
        (value, q.nodes)
    }

    /// The quiescence move loop drops every non-capture, but a quiet move
    /// stored as a mate in one is searched and its mate returned.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_pv_searches_a_stored_quiet_mate_in_one() {
        let p = pos(MATE_IN_1_DROP);
        let mate = p.mate_1ply().expect("fixture has a 1-ply mate");
        assert!(mate.is_drop());
        let config = EnteringKingConfig::default();

        let (value, nodes) = qsearch_pv_with_tt_move(&p, mate, mate_in(1), config);
        assert_eq!(value, mate_in(5));
        assert!(nodes >= 1, "the stored move was not searched");

        // Stored with any other value, the drop is pruned as a quiet move.
        let (value, _) = qsearch_pv_with_tt_move(&p, mate, 0, config);
        assert!(!is_win(value), "a non-mate entry kept its quiet move");
    }

    /// Under the try rule a stored king move that still reaches the goal
    /// returns the mate before any move is made.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_pv_confirms_a_stored_try_win_before_the_move_loop() {
        let p = pos(TRY_DECLARES);
        let config = EnteringKingConfig::new(EnteringKingRule::Try, &p);
        let try_move = declaration_win(&p, &config).expect("fixture declares a try");

        let (value, nodes) = qsearch_pv_with_tt_move(&p, try_move, mate_in(1), config);
        assert_eq!(value, mate_in(5));
        assert_eq!(nodes, 0);
    }

    // -----------------------------------------------------------------
    // Repetition draws + the ±1 dither.
    // -----------------------------------------------------------------

    #[test]
    #[cfg_attr(miri, ignore)]
    fn max_ply_returns_draw_with_dither() {
        let net = zero_net();
        let table = fresh_tt();
        let mut p = pos(TWO_KINGS);
        let mut q = QSearch::new(&net, &table);
        q.root_us = p.side_to_move(); // Black
        q.draw_contempt = DRAW_VALUE_OPTION_DEFAULT * PAWN_VALUE / 100; // -1
        q.pv_node = false;
        q.read_tt = true;

        q.nodes = 0;
        assert_eq!(q.qsearch(&mut p, MAX_PLY, -1, 0), -1 + value_draw(0)); // -2
        q.nodes = 2;
        assert_eq!(q.qsearch(&mut p, MAX_PLY, -1, 0), -1 + value_draw(2)); // 0
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn repetition_draw_is_detected_with_dither() {
        let net = zero_net();
        let table = fresh_tt();
        // A four-ply king shuffle, so the position after six plies repeats the
        // one after two — an earlier occurrence strictly *after* the search
        // root, which the reference scores as an ordinary draw. A two-fold
        // landing *on* the root would not be scored.
        let mut p = pos(TWO_KINGS);
        let bk = Piece::new(PieceKind::King, Color::Black);
        let wk = Piece::new(PieceKind::King, Color::White);
        let step = |from: (u8, u8), to: (u8, u8), pc: Piece| {
            Move::make(
                Square::new(from.0, from.1).unwrap(),
                Square::new(to.0, to.1).unwrap(),
                pc,
            )
        };
        p.do_move(step((4, 8), (3, 8), bk));
        p.do_move(step((4, 0), (3, 0), wk));
        p.do_move(step((3, 8), (4, 8), bk));
        p.do_move(step((3, 0), (4, 0), wk));
        p.do_move(step((4, 8), (3, 8), bk));
        p.do_move(step((4, 0), (3, 0), wk));
        assert_eq!(
            p.is_repetition(6),
            RepetitionState::Draw,
            "a repetition strictly after the search root is an ordinary draw"
        );
        // The `ply == distance` case is where the two repetition configurations
        // disagree, but the assertion below is at a ply neither suppresses.
        #[cfg(not(feature = "quick-draw"))]
        assert_eq!(
            p.is_repetition(4),
            RepetitionState::None,
            "the same repetition reaching to the root (ply == distance) is not a draw"
        );
        #[cfg(feature = "quick-draw")]
        assert_eq!(
            p.is_repetition(4),
            RepetitionState::Draw,
            "QUICK_DRAW adjudicates the same repetition without a root-distance gate"
        );

        let mut q = QSearch::new(&net, &table);
        q.root_us = p.side_to_move(); // Black
        q.draw_contempt = DRAW_VALUE_OPTION_DEFAULT * PAWN_VALUE / 100; // -1
        q.pv_node = false;
        q.read_tt = true;
        q.nodes = 0;
        assert_eq!(q.qsearch(&mut p, 6, -1, 0), -2);
    }

    // -----------------------------------------------------------------
    // ReadTT=false ignores hits; determinism.
    // -----------------------------------------------------------------

    #[test]
    #[cfg_attr(miri, ignore)]
    fn read_tt_false_ignores_a_cutoff_entry() {
        let net = zero_net();
        let mut table = fresh_tt();
        let p = pos(TWO_KINGS);
        // A lower-bound entry over beta triggers the non-PV early cutoff when
        // `ReadTT` is honoured.
        prewrite(&mut table, &p, 500, false, Bound::Lower, DEPTH_QS, 0, 0);

        let with_tt = {
            let mut q = QSearch::new(&net, &table);
            q.run(&mut p.clone(), 399, 400, false, true)
        };
        assert_eq!(with_tt.value, 500, "TT cutoff returns the stored bound");
        assert_eq!(with_tt.nodes, 0);

        let without_tt = {
            let mut q = QSearch::new(&net, &table);
            q.run(&mut p.clone(), 399, 400, false, false)
        };
        assert_eq!(
            without_tt.value, -1,
            "ReadTT=false ignores the entry and stands pat"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn search_is_deterministic_across_runs() {
        let net = zero_net();
        let run_once = || {
            let table = fresh_tt();
            let mut q = QSearch::new(&net, &table);
            let out = q.run(&mut pos(THREE_CAPTURES), 0, 1, false, true);
            (out.value, out.nodes)
        };
        assert_eq!(run_once(), run_once());
    }

    // The reference folds **every** worker's `bestMoveChanges` in and zeroes
    // each, on the main thread only.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn fold_best_move_changes_sums_and_zeroes_every_slot() {
        let net = zero_net();
        let table = fresh_tt();

        let slots: Arc<Vec<AtomicU64>> = Arc::new(Vec::from_fn(4, |_| AtomicU64::new(0)));
        slots[0].store(2, Ordering::Relaxed);
        slots[1].store(3, Ordering::Relaxed);
        slots[2].store(0, Ordering::Relaxed);
        slots[3].store(5, Ordering::Relaxed);

        let mut main = QSearch::new(&net, &table);
        main.set_best_move_tally(Arc::clone(&slots), 0);
        let mut tot = 1.0; // a pre-existing aged statistic is added to, not replaced
        main.fold_best_move_changes(&mut tot);
        assert_eq!(tot, 1.0 + 10.0, "main folds every worker's count (2+3+0+5)");
        for (i, s) in slots.iter().enumerate() {
            assert_eq!(s.load(Ordering::Relaxed), 0, "slot {i} reset by the fold");
        }

        // A helper neither folds nor resets; the main worker owns that.
        slots[1].store(7, Ordering::Relaxed);
        let mut helper = QSearch::new(&net, &table);
        helper.set_best_move_tally(Arc::clone(&slots), 1);
        let mut htot = 4.0;
        helper.fold_best_move_changes(&mut htot);
        assert_eq!(htot, 4.0, "a helper folds nothing");
        assert_eq!(
            slots[1].load(Ordering::Relaxed),
            7,
            "a helper leaves its slot for the main worker to read+zero"
        );

        // The single-worker path folds its own scalar instead.
        let mut solo = QSearch::new(&net, &table);
        solo.best_move_changes = 6.0;
        let mut stot = 2.0;
        solo.fold_best_move_changes(&mut stot);
        assert_eq!(stot, 8.0);
        assert_eq!(solo.best_move_changes, 0.0);
    }

    // A `ponderhit` arriving between checkpoints must reach the very next budget
    // decision, not merely the next checkpoint.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn sync_ponderhit_copies_the_stamped_instant_before_the_budget_decision() {
        let net = zero_net();
        let table = fresh_tt();
        let start = Instant::now();

        // A ponderhit has arrived but no checkpoint has synced it yet.
        let sig = Arc::new(PonderSignal::new(true));
        sig.ponderhit();
        let stamped = sig.hit_at().expect("ponderhit stamped an instant");

        let input = crate::timeman::TimeInput {
            time_us: 0,
            inc_us: 0,
            byoyomi_us: 0,
            movetime: 1000,
            rtime: 0,
            network_delay: 0,
            network_delay2: 0,
            minimum_thinking_time: 0,
            slow_mover: 100,
            round_up_to_fullsecond: false,
            usi_ponder: true,
            stochastic_ponder: false,
            ply: 1,
            max_moves_to_draw: 100_000,
            start_time: start,
        };
        let tm = TimeManagement::init(&input, &mut crate::book::Prng::new(1));
        assert_eq!(
            tm.ponderhit_time, tm.start_time,
            "unsynced: the rounding origin is still go-time"
        );

        let mut q = QSearch::new(&net, &table);
        q.set_control(SearchControl {
            stop: None,
            ponder: Some(Arc::clone(&sig)),
            node_limit: None,
            time: Some(TimeControl {
                tm,
                use_time_management: true,
                movetime: None,
                n_threads: 1,
                best_previous_score: VALUE_INFINITE,
                best_previous_average_score: VALUE_INFINITE,
                previous_time_reduction: 0.85,
            }),
        });

        q.sync_ponderhit();
        let synced = q.control.time.as_ref().unwrap().tm.ponderhit_time;
        assert_eq!(
            synced, stamped,
            "the sync copies the stamped ponderhit instant"
        );
        assert_ne!(synced, start, "the rounding origin advanced off go-time");

        q.sync_ponderhit();
        assert_eq!(q.control.time.as_ref().unwrap().tm.ponderhit_time, stamped);
    }

    // The root's pre-search exits both return before any evaluation or
    // `do_move`, so a synthetic zero network suffices.

    #[test]
    #[cfg_attr(miri, ignore)]
    fn run_root_resigns_with_no_legal_move() {
        let net = zero_net();
        let table = fresh_tt();
        let p = pos("4K4/3ggg3/4k4/9/9/9/9/9/9 b - 1");
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.run_root(&p, 1)
        };
        assert_eq!(out.kind, RootKind::Resign);
        assert_eq!(out.best_move, Move::resign());
        assert_eq!(out.score, mated_in(1));
        assert_eq!(out.nodes, 0);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn run_root_declares_a_nyugyoku_win() {
        let net = zero_net();
        let table = fresh_tt();
        // An entering king with a declaring score, and legal moves available so
        // that resign does not take precedence.
        let p = pos("+R+R+B+B5/3GKG3/2SGGGS2/9/9/9/9/9/4k4 b R 1");
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.run_root(&p, 1)
        };
        assert_eq!(out.kind, RootKind::DeclarationWin);
        assert_eq!(out.best_move, Move::win());
        assert_eq!(out.score, mate_in(1));
        assert_eq!(out.nodes, 0);
    }

    // The `0 → 100000` remap is the driver's job; these set the field directly.

    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_forced_draw_past_max_moves_to_draw_is_exact() {
        // With the horizon below the game ply, the ply-0 node adjudicates an
        // unconditional draw before any eval or `do_move`, returning exactly
        // `draw_value(REPETITION_DRAW, root_us) + value_draw(0)`.
        let net = zero_net();
        let table = fresh_tt();
        let mut p = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 60");
        let out = {
            let mut q = QSearch::new(&net, &table);
            q.set_max_moves_to_draw(50); // game_ply 60 > 50 → forced draw at ply 0.
            q.run(&mut p, -VALUE_INFINITE, VALUE_INFINITE, true, true)
        };
        assert_eq!(
            out.value, -2,
            "forced-draw value = draw_contempt + value_draw(0)"
        );
        assert_eq!(out.nodes, 0, "the horizon draw returns before any do_move");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_default_horizon_does_not_force_draw() {
        // Under the default horizon the same position runs a real qsearch, which
        // stands pat at -1 (the fresh correction tables) — so the horizon is
        // what changed the outcome above.
        let net = zero_net();
        let table = fresh_tt();
        let mut p = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 60");
        let out = {
            let mut q = QSearch::new(&net, &table); // default max_moves_to_draw.
            q.run(&mut p, -VALUE_INFINITE, VALUE_INFINITE, true, true)
        };
        assert_eq!(
            out.value, -1,
            "unlimited horizon ⇒ stand-pat, not the draw exit"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn run_root_mate_on_the_last_allowed_move_is_a_mate() {
        // A gold-drop head mate from a root at game ply 100. With a limit of
        // 100 the mated child sits at ply 101, past the limit, and still
        // scores as mated rather than drawn.
        let net = zero_net();
        let p = pos("k8/9/G1N6/9/9/9/9/9/8K b G 100");
        for depth in [1, 2] {
            let table = fresh_tt();
            let mut q = QSearch::new(&net, &table);
            q.set_max_moves_to_draw(100);
            assert_eq!(q.run_root(&p, depth).score, mate_in(1), "depth {depth}");
        }
    }

    // Black's king on 5a, boxed in by three white golds and the white king.
    const MATED_AT_101: &str = "4K4/3ggg3/4k4/9/9/9/9/9/9 b - 101";
    const STARTPOS_AT_101: &str =
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 101";

    fn limit_node_at_ply_4(
        net: &NnueNetwork,
        sfen: &str,
        limit: i32,
        qsearch: bool,
    ) -> (Value, Value) {
        let table = fresh_tt();
        let p = pos(sfen);
        let mut q = QSearch::new(net, &table);
        q.root_us = p.side_to_move();
        q.draw_contempt = DRAW_VALUE_OPTION_DEFAULT * PAWN_VALUE / 100;
        q.read_tt = true;
        q.root_depth = 1;
        q.set_max_moves_to_draw(limit);
        let value = if qsearch {
            q.qsearch(&mut p.clone(), 4, -VALUE_INFINITE, VALUE_INFINITE)
        } else {
            q.search(
                &mut p.clone(),
                4,
                -VALUE_INFINITE,
                VALUE_INFINITE,
                3,
                false,
                true,
                None,
                None,
            )
        };
        let draw = q.draw_value(RepetitionState::Draw, p.side_to_move()) + value_draw(0);
        assert_eq!(q.nodes, 0, "the limit returns before any do_move");
        (value, draw)
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn past_the_move_limit_a_mated_side_loses_in_both_searches() {
        let net = zero_net();
        for qsearch in [false, true] {
            let (value, _) = limit_node_at_ply_4(&net, MATED_AT_101, 100, qsearch);
            assert_eq!(value, mated_in(4), "qsearch {qsearch}");
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn past_the_move_limit_a_side_with_legal_moves_draws_in_both_searches() {
        let net = zero_net();
        for qsearch in [false, true] {
            let (value, draw) = limit_node_at_ply_4(&net, STARTPOS_AT_101, 100, qsearch);
            assert_eq!(value, draw, "qsearch {qsearch}");
            assert!(!is_decisive(value));
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn the_mate_in_one_probe_fires_on_the_last_allowed_move_only() {
        // The probe's node is at game ply 1: with a limit of 1 its mate is the
        // last allowed move; with a limit of 0 the node itself is past the
        // limit and has legal moves, so it draws before the probe runs.
        let net = zero_net();
        for qsearch in [false, true] {
            let (value, _) = limit_node_at_ply_4(&net, MATE_IN_1_DROP, 1, qsearch);
            assert_eq!(value, mate_in(5), "qsearch {qsearch}");
            let (value, draw) = limit_node_at_ply_4(&net, MATE_IN_1_DROP, 0, qsearch);
            assert_eq!(value, draw, "qsearch {qsearch}");
        }
    }

    // The values below are hand-computed against the reference's formulas,
    // driven by the zero-eval network. The fresh correction tables put the
    // static eval at -1 at ply 0, where nothing precedes the node, and at 0
    // below a real move.

    #[test]
    #[cfg_attr(miri, ignore)]
    fn reductions_table_and_reduction_formula() {
        let net = zero_net();
        let table = fresh_tt();
        let q = QSearch::new(&net, &table);

        // reductions[i] == int(2872/128.0 * ln(i)), reductions[0] == 0.
        assert_eq!(q.reductions[0], 0);
        assert_eq!(q.reductions[1], 0); // ln(1) == 0
        assert_eq!(q.reductions[2], 15);
        assert_eq!(q.reductions[3], 24);
        assert_eq!(q.reductions[4], 31);
        assert_eq!(q.reductions[8], 46);
        assert_eq!(q.reductions[10], 51);

        // reduction(i, d, mn) = rs + (!i)*rs*193/512 + 961, rs = red[d]*red[mn];
        // the window width plays no part.
        // rs = 46 * 31 = 1426; 1426 * 193 / 512 = 537.
        assert_eq!(q.reduction(true, 8, 4), 1426 + 961);
        assert_eq!(q.reduction(false, 8, 4), 1426 + 537 + 961);
        // rs = 51 * 15 = 765; 765 * 193 / 512 = 288.
        assert_eq!(q.reduction(false, 10, 2), 765 + 288 + 961);
    }

    #[test]
    fn lmr_divisor_is_smallest_at_depths_8_and_9_and_flat_from_16() {
        assert_eq!(lmr_divisor(1), 2989 + 6 * 56);
        assert_eq!(lmr_divisor(7), 2989 + 6 * 2);
        assert_eq!(lmr_divisor(8), 2989);
        assert_eq!(lmr_divisor(9), 2989);
        assert_eq!(lmr_divisor(10), 2989 + 6 * 2);
        assert_eq!(lmr_divisor(12), 2989 + 6 * 12);
        assert_eq!(lmr_divisor(16), 2989 + 6 * 56);
        assert_eq!(lmr_divisor(40), lmr_divisor(16));
    }

    #[test]
    fn interpolate_is_linear_and_unclamped() {
        assert_eq!(interpolate(4.96, 4.96, 18.79, 0.639, 1.712), 0.639);
        assert_eq!(interpolate(18.79, 4.96, 18.79, 0.639, 1.712), 1.712);
        assert_eq!(interpolate(1.0, 0.0, 2.0, 10.0, 20.0), 15.0);
        // Outside the end points the line continues; the callers clamp.
        assert_eq!(interpolate(4.0, 0.0, 2.0, 10.0, 20.0), 30.0);
        assert_eq!(interpolate(-2.0, 0.0, 2.0, 10.0, 20.0), 0.0);
        // A falling line, as for the best-move effort.
        assert_eq!(interpolate(75800.0, 75800.0, 104510.0, 0.969, 0.5), 0.969);
        assert!((interpolate(104510.0, 75800.0, 104510.0, 0.969, 0.5) - 0.5).abs() < 1e-12);
    }

    /// Root lines in order, each `(score, effort)`.
    fn budget_lines(lines: &[(Value, u64)]) -> Vec<RootMove> {
        lines
            .iter()
            .map(|&(score, effort)| {
                let mut rm = RootMove::new(Move::none());
                rm.score = score;
                rm.effort = effort;
                rm
            })
            .collect()
    }

    #[test]
    fn multipv_nodes_effort_is_a_share_of_the_first_line_nodes() {
        // Three lines: 80000 nodes up to the end of the first, 200000 in all.
        let lines = budget_lines(&[(100, 78_000), (40, 70_000), (-30, 52_000)]);
        let (nodes_effort, _) = line_budget_terms(&lines, 80_000, 120, 125);
        assert_eq!(nodes_effort, 97_500);
        // Against the whole iteration the share would read 39000, below the
        // point where a concentrated effort starts to shorten the budget.
        let (whole_iteration, _) = line_budget_terms(&lines, 200_000, 120, 125);
        assert_eq!(whole_iteration, 39_000);
    }

    #[test]
    fn multipv_falling_eval_reads_the_best_line_not_the_last() {
        // The last line searched scored -30; the best line holds 100.
        let lines = budget_lines(&[(100, 78_000), (40, 70_000), (-30, 52_000)]);
        let (_, falling_eval) = line_budget_terms(&lines, 80_000, 120, 125);
        // (11.48 + 2.30 * 20 + 1.1 * 25) / 100.
        assert!((falling_eval - 0.8498).abs() < 1e-12, "{falling_eval}");
        // The last line's -30 would read as a collapse and hit the upper clamp.
        let as_if_last = budget_lines(&[(-30, 60_000)]);
        assert_eq!(line_budget_terms(&as_if_last, 80_000, 120, 125).1, 1.728);
    }

    #[test]
    fn single_line_budget_terms_are_the_line_value_over_the_iteration_nodes() {
        // With one line, the line's value is the best line's score and the first
        // line's node count is the iteration's.
        let (best_value, effort, nodes) = (100, 70_000u64, 90_000u64);
        let (best_previous_average_score, previous_iter_value) = (120, 125);
        let lines = budget_lines(&[(best_value, effort)]);
        let (nodes_effort, falling_eval) = line_budget_terms(
            &lines,
            nodes,
            best_previous_average_score,
            previous_iter_value,
        );

        assert_eq!(nodes_effort, effort * 100_000 / nodes.max(1));
        assert_eq!(nodes_effort, 77_777);
        let expected_falling_eval = ((11.48
            + 2.30 * (best_previous_average_score - best_value) as f64
            + 1.1 * (previous_iter_value - best_value) as f64)
            / 100.0)
            .clamp(0.576, 1.728);
        assert_eq!(falling_eval, expected_falling_eval);
        assert!((falling_eval - 0.8498).abs() < 1e-12, "{falling_eval}");
    }

    /// Every node of a root search is made under one of the root moves, so
    /// when every root move is kept as a line their efforts add up to the
    /// search's node count. Sampling the count after the root move's own node
    /// would leave one node out of each root move's effort per search.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn root_move_efforts_add_up_to_the_node_count() {
        let net = zero_net();
        let table = fresh_tt();
        let p = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
        let root_moves = generate_root_moves(&p, false);
        let lines = root_moves.len();
        let mut q = QSearch::new(&net, &table);
        q.set_multi_pv(lines);
        let result = q.run_worker(&p, root_moves, 2);
        assert_eq!(result.pv_lines.len(), lines);
        assert!(result.nodes > lines as u64);
        let effort: u64 = result.pv_lines.iter().map(|rm| rm.effort).sum();
        assert_eq!(effort, result.nodes);
    }

    #[test]
    fn root_score_weights_follow_the_effort_share() {
        // All of the effort in this search: (32*2n)/(2n + 3) clamps to 24.
        assert_eq!(root_score_weights(1000, 1000), (24, 16));
        // A small share clamps to the 12 floor.
        assert_eq!(root_score_weights(10, 10_000), (12, 12));
        // n == e_prev: 64n / 5n == 12.
        assert_eq!(root_score_weights(500, 1000), (12, 12));
        // n == 4 e_prev: 256 / 11 == 23.
        assert_eq!(root_score_weights(400, 500), (23, 16));
    }

    #[test]
    fn root_score_ema_rounds_negative_sums_toward_minus_infinity() {
        // (100*24 + 40*8)/32 == 85.
        assert_eq!(root_score_ema(100, 40, 24), 85);
        // (-100*24 + -40*8)/32 == -85 exactly.
        assert_eq!(root_score_ema(-100, -40, 24), -85);
        // (-1*12 + 0*20) == -12: -12/32 is -0.375, which the reference's
        // unsigned arithmetic turns into -1, not 0.
        assert_eq!(root_score_ema(-1, 0, 12), -1);
        // A positive sum truncates as usual: 12/32 == 0.
        assert_eq!(root_score_ema(1, 0, 12), 0);
        // Mixed signs: (50*16 + -70*16)/32 == -320/32 == -10 exactly, and
        // (50*16 + -71*16)/32 == -336/32 == -10.5, which floors to -11.
        assert_eq!(root_score_ema(50, -70, 16), -10);
        assert_eq!(root_score_ema(50, -71, 16), -11);
        // The mean-squared operands are products of two scores.
        let v2 = -1500i64 * 1500;
        assert_eq!(root_score_ema(v2, 0, 16), (v2 * 16).div_euclid(32) as i32);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn move_stat_score_capture_and_quiet() {
        let net = zero_net();
        let table = fresh_tt();
        let q = QSearch::new(&net, &table);
        let s = QSearch::si(2); // sentinels (ss-1)/(ss-2) below it exist.

        // The main history is filled -5, and both continuation planes are the
        // sentinel plane, filled -553.
        let bp = Piece::new(PieceKind::Pawn, Color::Black);
        let quiet = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), bp);
        assert_eq!(
            q.move_stat_score(Color::Black, bp, quiet, s, false, None),
            (2236 * -5 + 1160 * -553 + 1082 * -553) / 1024,
        );

        // `(973*PieceValue[pawn] + 124*captureHistory)/128` over the
        // `captureHistory` init of -731: -3074 / 128 truncates to -24.
        let wp = Piece::new(PieceKind::Pawn, Color::White);
        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let cap = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 3).unwrap(), rook);
        assert_eq!(
            q.move_stat_score(Color::Black, rook, cap, s, true, Some(wp)),
            -24,
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn move_stat_score_reads_the_attacked_capture_slot() {
        let net = zero_net();
        let table = fresh_tt();
        let mut q = QSearch::new(&net, &table);
        let s = QSearch::si(2);
        let wp = Piece::new(PieceKind::Pawn, Color::White);
        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let to = Square::new(4, 3).unwrap();
        let cap = Move::make(Square::new(4, 4).unwrap(), to, rook);
        q.histories.capture.update(rook, to, true, wp, 5000);

        q.stack[s].capture_to_attacked = false;
        assert_eq!(
            q.move_stat_score(Color::Black, rook, cap, s, true, Some(wp)),
            -24
        );
        q.stack[s].capture_to_attacked = true;
        let attacked = q.histories.capture.get(rook, to, true, wp);
        assert_ne!(attacked, -731);
        assert_eq!(
            q.move_stat_score(Color::Black, rook, cap, s, true, Some(wp)),
            (973 * 90 + 124 * attacked) / 128,
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn depth_one_non_pv_node_skips_the_reduction_adjustments() {
        // One undefended capture, searched first and not pruned. A non-PV node
        // at depth one leaves its stat score at the node's initial 0; a PV node
        // at the same depth, and a non-PV node one ply deeper, compute it.
        let net = zero_net();
        let p = pos("8k/9/9/4p4/4R4/9/9/9/K8 b - 1");
        let stat_score_after = |depth: i32, pv: bool| {
            let tt = fresh_tt();
            let mut q = QSearch::new(&net, &tt);
            q.run_search(&mut p.clone(), 0, 1, depth, !pv, pv);
            assert!(q.nodes > 0, "the node searched a move");
            q.stack[QSearch::si(0)].stat_score
        };
        assert_eq!(stat_score_after(1, false), 0);
        assert_ne!(stat_score_after(1, true), 0);
        assert_ne!(stat_score_after(2, false), 0);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn razoring_boundary_returns_qsearch_without_do_move() {
        let net = zero_net();
        // At `eval == -1` and depth 1, razoring fires at an all node above
        // `alpha == 338` and returns a qsearch that, for two bare kings, makes
        // no `do_move`.
        let fired_tt = fresh_tt();
        let fired_nodes = {
            let mut q = QSearch::new(&net, &fired_tt);
            q.run_search(&mut pos(TWO_KINGS), 339, 340, 1, false, false);
            q.nodes
        };
        assert_eq!(fired_nodes, 0, "razoring returns qsearch with no do_move");

        // At the boundary razoring does not fire and the move loop runs.
        let not_tt = fresh_tt();
        let not_nodes = {
            let mut q = QSearch::new(&net, &not_tt);
            q.run_search(&mut pos(TWO_KINGS), 338, 339, 1, false, false);
            q.nodes
        };
        assert!(not_nodes > 0, "at the boundary razoring must not fire");

        // A cut node is never razored.
        let cut_tt = fresh_tt();
        let cut_nodes = {
            let mut q = QSearch::new(&net, &cut_tt);
            q.run_search(&mut pos(TWO_KINGS), 339, 340, 1, true, false);
            q.nodes
        };
        assert!(cut_nodes > 0, "razoring is for all nodes only");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn futility_boundary_returns_the_weighted_beta_eval_mean() {
        let net = zero_net();
        // At depth 1 on a TT miss the multiplier is `min(45 + 4, 87) - 20 = 29`.
        // The cell before the root holds no static evaluation, so the
        // evaluation difference is 0, the opponent is not "worsening", and the
        // margin is the full 29. With `eval == -1` futility fires at
        // `beta <= -30` and returns `(702*beta + 322*eval)/1024`.
        let tt = fresh_tt();
        let (v, n) = {
            let mut q = QSearch::new(&net, &tt);
            let v = q.run_search(&mut pos(TWO_KINGS), -31, -30, 1, false, false);
            (v, q.nodes)
        };
        assert_eq!(v, (702 * -30 - 322) / 1024); // -20
        assert_eq!(n, 0, "futility returns before any do_move");

        let tt2 = fresh_tt();
        let n2 = {
            let mut q = QSearch::new(&net, &tt2);
            q.run_search(&mut pos(TWO_KINGS), -30, -29, 1, false, false);
            q.nodes
        };
        assert!(n2 > 0, "at the boundary futility must not fire");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn null_move_boundary_returns_null_value() {
        let net = zero_net();
        let p = pos(TWO_KINGS);
        // A quiet TT move suppresses the futility return, letting the null-move
        // step be reached. Stored non-cutoff, so that Step 4 does not cut.
        let quiet = legal_moves(&p)
            .into_iter()
            .find(|&m| !m.is_drop() && p.board().get(m.to_sq()).is_none())
            .expect("a quiet king move exists");

        // With `eval == -1` at depth 1 the null move is tried at
        // `-1 >= beta - 14 + 368`, that is `beta <= -355`,
        // and at the root the margin term is capped at `ply / 2 = 0`, so with
        // `R = 7` the child is a qsearch and no `do_move` happens. The child,
        // below a null move, also stands pat at -1, so the null value is 1.
        let mut tt = fresh_tt();
        prewrite(
            &mut tt,
            &p,
            VALUE_NONE,
            false,
            Bound::None,
            DEPTH_UNSEARCHED,
            move16_of(quiet),
            VALUE_NONE,
        );
        let (v, n) = {
            let mut q = QSearch::new(&net, &tt);
            let v = q.run_search(&mut p.clone(), -356, -355, 1, true, false);
            (v, q.nodes)
        };
        assert_eq!(v, 1, "null search of two kings returns the child's -(-1)");
        assert_eq!(n, 0, "null move + qsearch make no counted do_move");

        let mut tt2 = fresh_tt();
        prewrite(
            &mut tt2,
            &p,
            VALUE_NONE,
            false,
            Bound::None,
            DEPTH_UNSEARCHED,
            move16_of(quiet),
            VALUE_NONE,
        );
        let n2 = {
            let mut q = QSearch::new(&net, &tt2);
            q.run_search(&mut p.clone(), -355, -354, 1, true, false);
            q.nodes
        };
        assert!(n2 > 0, "at the boundary null move must not fire");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn probcut_returns_value_minus_margin() {
        let net = zero_net();
        // One undefended capture, with the enemy king too far to recapture. The
        // ttPv-marked non-cutoff entry sets `ss->ttPv`, which skips the Step-8
        // futility and lets ProbCut run.
        let p = pos("8k/9/9/4p4/4R4/9/9/9/K8 b - 1");
        assert!(!p.in_check());
        assert_eq!(captures(&p).len(), 1, "exactly one capture");

        let mut tt = fresh_tt();
        prewrite(
            &mut tt,
            &p,
            VALUE_NONE,
            true, // is_pv ⇒ ss->ttPv true
            Bound::None,
            DEPTH_UNSEARCHED,
            0,
            VALUE_NONE,
        );
        // At depth 4 there is no verification search, and `probCutBeta` works out
        // to `-224 + 242 - 66 == -48` (the node is improving); the capture's qsearch value clears it, so ProbCut returns
        // `value - (probCutBeta - beta)` after exactly one `do_move`. The child's
        // static eval is 0 (its fresh correction cancels out) and it has no
        // capture, so `value` is 0.
        let (v, n) = {
            let mut q = QSearch::new(&net, &tt);
            let v = q.run_search(&mut p.clone(), -225, -224, 4, false, false);
            (v, q.nodes)
        };
        assert_eq!(v, -(-48 - -224));
        assert_eq!(n, 1, "one ProbCut capture is searched");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn fail_low_writes_the_documented_bonuses() {
        let net = zero_net();
        let tt = fresh_tt();
        let mut q = QSearch::new(&net, &tt);

        // `search` is driven at ply 1 with a hand-set `(ss-1)` cell, so that the
        // fail-low branch fires with a real `prevSq` and no prior capture.
        let mut p = pos("4K4/9/9/9/9/9/9/9/4k4 w - 1");
        q.nodes = 0;
        q.sel_depth = 0;
        q.root_us = Color::White;
        q.draw_contempt = DRAW_VALUE_OPTION_DEFAULT * PAWN_VALUE / 100;
        q.read_tt = true;
        q.root_depth = 1;

        let bk = Piece::new(PieceKind::King, Color::Black);
        let prev_sq = Square::new(4, 0).unwrap(); // 5a, where the black king sits
        let prev = Move::make(Square::new(3, 0).unwrap(), prev_sq, bk);
        let s0 = QSearch::si(0);
        q.stack[s0].current_move = prev;
        q.stack[s0].in_check = true; // suppresses the Step-6 eval-diff main update
        q.stack[s0].stat_score = -20000;
        q.stack[s0].move_count = 0;

        let pawn_key = p.pawn_key();
        assert_eq!(q.histories.main.get(Color::Black, prev), -5);
        let pawn_before = q.histories.shared.pawn_get(pawn_key, bk, prev_sq);
        let corr_before = q
            .histories
            .shared
            .correction_get(pawn_key, CorrChannel::Pawn);

        // A small zero-window above 0 makes every king move fail low without
        // tripping razoring, which would need a far larger alpha.
        let v = q.search(&mut p, 1, 1, 2, 1, false, false, None, None);
        assert_eq!(v, 0);

        // `bonusScale` is `-235 + 20000 / 109 + 59 == 7`, so the scaled bonus
        // works out to 65 * 7 = 455, which moves `mainHistory` by
        // 455 * 212 / 32768 == 2, from -5 to -3.
        assert_eq!(q.histories.main.get(Color::Black, prev), -3);
        // The same bonus gives the pawn plane 455 * 329 / 8192 == 18, which
        // gravity turns into -1292 + 18 + 2 off its init.
        assert_eq!(pawn_before, -1292);
        assert_eq!(q.histories.shared.pawn_get(pawn_key, bk, prev_sq), -1272);

        // The correction-history guard fires, but with `bestValue == staticEval`
        // its bonus is 0, so the table is unchanged.
        assert_eq!(
            q.histories
                .shared
                .correction_get(pawn_key, CorrChannel::Pawn),
            corr_before,
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn ttpv_reduction_skips_the_value_term_for_an_entry_without_a_value() {
        // A ttPv-marked entry at the root of a depth-2 cut node, carrying no
        // move, no usable depth and no bound, so that its value feeds nothing
        // before the move loop: the eval adjustment and the TT cutoff need a
        // bound or depth it lacks, and ProbCut and the singular extension do
        // not run at depth 2. The value is read only by the late-move
        // reduction's `ttValue > alpha` term. `VALUE_NONE` compares above every
        // alpha, so an entry without a value must reduce like one whose value
        // is below alpha, not like one whose value is above it.
        let net = zero_net();
        let p = pos("4k4/9/9/4p4/4G4/9/9/9/4K4 b - 1");
        let (alpha, beta) = (-1, 0);
        let nodes_with_tt_value = |tt_value: Value| {
            let mut tt = fresh_tt();
            prewrite(
                &mut tt,
                &p,
                tt_value,
                true,
                Bound::None,
                DEPTH_UNSEARCHED,
                0,
                VALUE_NONE,
            );
            let mut q = QSearch::new(&net, &tt);
            q.run_search(&mut p.clone(), alpha, beta, 2, true, false);
            q.nodes
        };

        let none = nodes_with_tt_value(VALUE_NONE);
        let below = nodes_with_tt_value(alpha - 300);
        let above = nodes_with_tt_value(alpha + 30);
        assert_ne!(
            below, above,
            "the value term must change the tree here for the test to see it"
        );
        assert_eq!(
            none, below,
            "an entry without a value takes no `ttValue > alpha` reduction"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn root_search_never_ends_in_a_one_move_pv() {
        // Every root move's PV search runs at depth 1 or more, from the first
        // iteration on, even where the late-move re-search would lower it to
        // the quiescence search, so each completed line carries the reply too.
        // The fixtures hold no mate, whose line could legitimately end early.
        let zero = zero_net();
        let real = real_nn_bin()
            .exists()
            .then(|| attic_eval::load_network(&real_nn_bin()).expect("real nn.bin loads"));
        const SFENS: [&str; 5] = [
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
            "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
            "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
            "4k4/9/9/4p4/4G4/9/9/9/4K4 b - 1",
        ];
        for net in std::iter::once(&zero).chain(real.as_ref()) {
            for sfen in SFENS {
                let p = pos(sfen);
                for depth in [1, 2, 3] {
                    let table = fresh_tt();
                    let mut q = QSearch::new(net, &table);
                    let result = q.run_worker(&p, generate_root_moves(&p, false), depth);
                    assert_eq!(result.completed_depth, depth, "`{sfen}` depth {depth}");
                    let best = &result.best;
                    assert!(!is_decisive(best.score), "`{sfen}` depth {depth}");
                    assert!(
                        best.pv.len() >= 2,
                        "`{sfen}` depth {depth}: one-move PV {:?}",
                        best.pv
                            .iter()
                            .map(|&m| format_usi_move(m))
                            .collect::<Vec<_>>(),
                    );
                }
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn interior_smoke_runs_and_leaves_state_balanced() {
        let net = zero_net();
        const SFEN: &str =
            "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1";
        for depth in [1, 2] {
            let orig = pos(SFEN);
            let mut work = orig.clone();
            let mut tt = fresh_tt();
            let (v, nodes) = {
                let mut q = QSearch::new(&net, &tt);
                let v = q.run_search(
                    &mut work,
                    -VALUE_INFINITE,
                    VALUE_INFINITE,
                    depth,
                    false,
                    true,
                );
                (v, q.nodes)
            };
            assert!(
                -VALUE_INFINITE < v && v < VALUE_INFINITE,
                "depth {depth}: value {v} out of range"
            );
            assert!(nodes > 0, "depth {depth}: interior body must search moves");
            assert_eq!(work, orig, "depth {depth}: the position stack must balance");
            let (found, _data) = probe_root(&mut tt, &orig);
            assert!(found, "depth {depth}: the root node writes a TT entry");
        }
    }

    // Workers share the TT through relaxed atomics, so a decoded `TTData` can
    // pair a stale key fragment with a `move16` written for a **different**
    // position — an arbitrary `u16`. Every consumption point funnels through one
    // gate that generates the legal moves and matches a fragment against them,
    // so a `Move` is only ever built by the generator, never decoded from
    // garbage bits. These tests prove that end to end: all 65536 patterns, no
    // panic, and every accepted move inside the position's legal set.

    /// The six parity-fixture SFENs, which cover both an in-check position and
    /// several hand-heavy ones; the test asserts that coverage below.
    const TORN_ENTRY_SFENS: &[&str] = &[
        // startpos
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        // drop-heavy — pieces in hand for both sides
        "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
        // mid-game-tactical — pieces in hand, dense board
        "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
        // check-evasion — side to move is IN CHECK, several pieces in hand
        "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
        // promotion-zone-edges — promoted pieces, near the back ranks
        "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
        // sennichite base — 18 pawns in hand
        "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
    ];

    fn total_hand_count(p: &Position) -> u32 {
        let h = p.hand(p.side_to_move());
        [
            PieceKind::Pawn,
            PieceKind::Lance,
            PieceKind::Knight,
            PieceKind::Silver,
            PieceKind::Gold,
            PieceKind::Bishop,
            PieceKind::Rook,
        ]
        .iter()
        .map(|&k| h.count(k) as u32)
        .sum()
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn torn_tt_move_decode_is_total_over_all_patterns() {
        let positions: Vec<Position> = TORN_ENTRY_SFENS.iter().map(|s| pos(s)).collect();

        assert!(
            positions.iter().any(|p| p.in_check()),
            "position set must include an in-check case"
        );
        assert!(
            positions.iter().any(|p| total_hand_count(p) >= 3),
            "position set must include a hand-heavy case"
        );

        let hist = WorkerHistories::new();

        for (p, sfen) in positions.iter().zip(TORN_ENTRY_SFENS) {
            let mut legal = Vec::new();
            p.generate_legal_all(&mut legal);
            let legal_set: std::collections::HashSet<Move> = legal.iter().copied().collect();

            // Drive the fragment-consuming step over every one of the 65536
            // patterns against a single generated list.
            let mut accepted: std::collections::HashSet<Move> = std::collections::HashSet::new();
            for bits in 0u32..=0xFFFF {
                let m16 = bits as u16;
                if let Some(m) = QSearch::select_tt_move(&legal, m16) {
                    assert!(
                        legal_set.contains(&m),
                        "{sfen}: select_tt_move accepted {m:?} for move16={m16:#06x}, not legal"
                    );
                    assert_eq!(
                        move16_of(m),
                        m16,
                        "{sfen}: select_tt_move({m16:#06x}) returned a move with a different fragment"
                    );
                    accepted.insert(m);
                }
            }

            // Tie that sweep back to the real decode every consumption point
            // calls. Generation is pattern-independent, so agreeing on a strided
            // sample transfers the sweep's totality without 65536
            // re-generations.
            let mut sample: Vec<u16> = vec![0];
            sample.extend(accepted.iter().map(|&m| move16_of(m)));
            sample.extend((0u32..=0xFFFF).step_by(97).map(|b| b as u16));
            for m16 in sample {
                assert_eq!(
                    QSearch::widen_tt_move(p, m16),
                    QSearch::select_tt_move(&legal, m16),
                    "{sfen}: widen_tt_move and select_tt_move disagree on move16={m16:#06x}"
                );
            }

            // (Consumption gate.) The MovePicker TT-move stage takes the decode's
            // output; its output is a pure function of `(pos, widened_move)`, and
            // `widened_move` ranges over exactly `{None}` ∪ `accepted`, so driving
            // both pickers over that finite input set covers every one of the
            // 65536 patterns. Drain each fully: no panic, every yield legal.
            let mut inputs: Vec<Option<Move>> = vec![None];
            inputs.extend(accepted.iter().map(|&m| Some(m)));
            for tt_move in inputs {
                for mut mp in [
                    MovePicker::new_qsearch(p, tt_move, [0; 6], false),
                    MovePicker::new_main_search(p, tt_move, 6, 0, [0; 6], false),
                ] {
                    while let Some(m) = mp.next_move(p, &hist, &mut LazyThreats::new()) {
                        assert!(
                            legal_set.contains(&m),
                            "{sfen}: MovePicker yielded illegal {m:?} for tt_move={tt_move:?}"
                        );
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------
    // O(1) `to_move` + `pseudo_legal` widen chain.
    //
    // Widening a 16-bit TT fragment to a full move runs the reference chain
    // `Position::to_move` (O(1) fragment widen) → `Position::pseudo_legal` →
    // `Position::is_legal`. The generate-and-match `widen_tt_move` is a second
    // implementation of the same predicate, kept under `#[cfg(test)]` as the
    // oracle these tests check the chain against:
    //   * The totality check: all 65536 `u16` fragments widen-validate without
    //     panic under both `all` modes, and every accepted move is pseudo-legal
    //     ∧ legal with a round-tripping fragment.
    //   * The round-trip oracle: every legal move round-trips through `to_move`
    //     and is `pseudo_legal` under both modes; every fragment the widen
    //     oracle accepts is accepted by the chain with the SAME move. Both the
    //     oracle (`generate_legal_all`) and the widen chain
    //     are repetition-blind, so the strict search-legal set is a subset of
    //     the all-legal set with NO perpetual-check exception.
    // -----------------------------------------------------------------

    /// The strict search-generated legal set — the moves `pseudo_legal(_, false)`
    /// admits, i.e. the moves the search generators actually produce (and thus
    /// the only moves that can ever be stored as a TT move). Evasions when in
    /// check, else captures ∪ quiets, filtered by [`Position::is_legal`]. Unlike
    /// [`Position::generate_legal_all`] (the lenient all-legal set) it prunes
    /// the "useless" non-promotions and drops onto cannot-move squares.
    fn strict_search_legal(p: &Position) -> Vec<Move> {
        let mut pseudo: Vec<attic_state::ExtMove> = Vec::new();
        if p.in_check() {
            p.generate_evasions(false, &mut pseudo);
        } else {
            p.generate_captures(false, &mut pseudo);
            p.generate_quiets(false, &mut pseudo);
        }
        pseudo
            .into_iter()
            .map(|e| e.mv)
            .filter(|&m| p.is_legal(m))
            .collect()
    }

    /// The round-trip oracle at one position: every strict search-legal move
    /// (the only moves that reach the TT) round-trips through `to_move`, is
    /// `pseudo_legal(all=false)`, and the widen chain accepts exactly it.
    fn legal_move_chain_oracle(p: &Position, ctx: &str) {
        for m in strict_search_legal(p) {
            let f = move16_of(m);
            assert_eq!(
                p.to_move(f),
                Some(m),
                "{ctx}: to_move({f:#06x}) != its own move"
            );
            assert!(
                p.pseudo_legal(m, false),
                "{ctx}: strict-legal {m:?} is not pseudo_legal(all=false)"
            );
            assert!(
                p.pseudo_legal(m, true),
                "{ctx}: strict-legal {m:?} is not pseudo_legal(all=true)"
            );
            assert!(p.is_legal(m), "{ctx}: strict-legal {m:?} is not legal");
            // The widen chain (all=false) accepts exactly `m` for `f`.
            let accepted = p
                .to_move(f)
                .filter(|&mm| mm.is_ok() && p.pseudo_legal(mm, false) && p.is_legal(mm));
            assert_eq!(
                accepted,
                Some(m),
                "{ctx}: chain does not accept {m:?} for {f:#06x}"
            );
        }
    }

    /// The totality check plus the widen-oracle equivalence at one position.
    fn widen_chain_full_gates(p: &Position, ctx: &str) {
        legal_move_chain_oracle(p, ctx);

        // The all-legal set is exactly what the generate-and-match widen oracle
        // accepts, and the strict set is what the widen chain admits.
        let mut perft_legal = Vec::new();
        p.generate_legal_all(&mut perft_legal);
        let perft_set: std::collections::HashSet<Move> = perft_legal.iter().copied().collect();
        let strict: std::collections::HashSet<Move> = strict_search_legal(p).into_iter().collect();

        // Drive every fragment through the chain, both `all` modes. The
        // loop completing proves totality (no panic); the `if` guard makes the
        // acceptance predicate pseudo-legal ∧ legal by construction. (A torn
        // drop fragment carrying a stray promote bit widens to the same clean
        // drop, so `move16` is not asserted to round-trip over the full sweep —
        // only over real moves, in `legal_move_chain_oracle`.) The count sanity
        // confirms the sweep actually reaches the real moves rather than
        // short-circuiting: every strict-legal move must be among the accepted.
        for all in [false, true] {
            let mut accepted = 0usize;
            for bits in 0u32..=0xFFFF {
                let m16 = bits as u16;
                if let Some(m) = p.to_move(m16)
                    && m.is_ok()
                    && p.pseudo_legal(m, all)
                    && p.is_legal(m)
                {
                    accepted += 1;
                }
            }
            assert!(
                accepted >= strict.len(),
                "{ctx}: {accepted} acceptances (all={all}) < {} strict-legal moves",
                strict.len()
            );
        }

        // Oracle equivalence: every fragment the widen oracle accepts (a
        // perft-legal move — lenient promotion rules, so compared under
        // `all == true`) is accepted by the chain with the SAME move.
        // `select_tt_move` over the generated list is the oracle without 65536
        // re-generations (tied to `widen_tt_move` by the sibling test).
        for bits in 0u32..=0xFFFF {
            let m16 = bits as u16;
            if let Some(old) = QSearch::select_tt_move(&perft_legal, m16) {
                let new = p
                    .to_move(m16)
                    .filter(|&m| m.is_ok() && p.pseudo_legal(m, true) && p.is_legal(m));
                assert_eq!(
                    new,
                    Some(old),
                    "{ctx}: the widen oracle accepts {old:?} for {m16:#06x}, the chain gives {new:?}"
                );
            }
        }

        // `strict ⊆ perft` with NO exception: the all-legal set
        // (`generate_legal_all`) and the strict search set are both
        // repetition-blind, so the only reason `strict` is
        // smaller is its promotion / cannot-move pruning — every strict-legal
        // move is an all-legal move.
        let missing: Vec<Move> = strict.difference(&perft_set).copied().collect();
        assert!(
            missing.is_empty(),
            "{ctx}: strict search-legal moves absent from the all-legal set: {missing:?}"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn to_move_widen_chain_totality_and_oracle() {
        for sfen in TORN_ENTRY_SFENS {
            let p = pos(sfen);
            widen_chain_full_gates(&p, sfen);
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn to_move_widen_chain_oracle_over_playouts() {
        // The legal-move oracle must hold along a deterministic
        // playout of >= 30 plies from each fixture. The move choice rotates by
        // ply so the line advances rather than shuffling in place.
        for sfen in TORN_ENTRY_SFENS {
            let mut p = pos(sfen);
            for ply in 0..30usize {
                legal_move_chain_oracle(&p, &format!("{sfen} @ ply {ply}"));
                let mut legal = Vec::new();
                p.generate_legal_all(&mut legal);
                if legal.is_empty() {
                    break; // terminal position (mate / stalemate)
                }
                let pick = legal[ply % legal.len()];
                let _ = p.do_move(pick);
            }
        }
    }

    // -----------------------------------------------------------------
    // Aborted searches and PV reporting.
    // -----------------------------------------------------------------

    /// Three distinct root moves of the start position, scored.
    fn scored_lines(scores: [Value; 3]) -> Vec<RootMove> {
        let p = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
        legal_moves(&p)
            .into_iter()
            .take(3)
            .zip(scores)
            .map(|(m, score)| {
                let mut rm = RootMove::new(m);
                rm.score = score;
                rm.uci_score = score;
                rm
            })
            .collect()
    }

    #[test]
    fn aborted_line_restores_an_exact_previous_score_no_better_than_the_line_before() {
        // Line 0 is a proven loss; the aborted line 1 claims a better score.
        let mut rms = scored_lines([mated_in(10), 100, -VALUE_INFINITE]);
        rms[1].previous_score = mated_in(8);
        rms[1].previous_score_exact = true;
        rms[1].previous_pv = vec![rms[1].mv, rms[0].mv];
        rms[1].inexact_lower = true;
        settle_aborted_line(&mut rms, 1, 3);
        assert_eq!(rms[1].score, mated_in(8));
        assert_eq!(rms[1].uci_score, mated_in(8));
        assert_eq!(rms[1].previous_score, -VALUE_INFINITE);
        assert_eq!(rms[1].pv, rms[1].previous_pv);
        assert!(!rms[1].is_inexact());
    }

    #[test]
    fn aborted_line_without_a_usable_previous_score_is_capped_or_bounded() {
        // Behind a proven loss: capped at that loss, PV cut to the move, upper
        // bound.
        let mut rms = scored_lines([mated_in(10), 100, -VALUE_INFINITE]);
        let reply = rms[0].mv;
        rms[1].pv.push(reply);
        rms[1].previous_score = 50;
        rms[1].previous_score_exact = false;
        settle_aborted_line(&mut rms, 1, 3);
        assert_eq!(rms[1].score, mated_in(10));
        assert_eq!(rms[1].pv.len(), 1);
        assert!(rms[1].inexact_upper && !rms[1].inexact_lower);

        // Its own exact loss behind a normal line: a lower bound, score kept.
        let mut rms = scored_lines([30, mated_in(8), -VALUE_INFINITE]);
        settle_aborted_line(&mut rms, 1, 3);
        assert_eq!(rms[1].score, mated_in(8));
        assert!(rms[1].inexact_lower && !rms[1].inexact_upper);
        assert!(!rms[1].is_exact_loss());
    }

    #[test]
    fn aborted_line_marks_later_exact_losses_inexact_and_leaves_others() {
        let mut rms = scored_lines([30, 20, mated_in(6)]);
        settle_aborted_line(&mut rms, 1, 3);
        assert!(!rms[1].is_inexact(), "a normal aborted line is left alone");
        assert!(rms[2].inexact_lower, "a later exact loss becomes a bound");
        // Beyond `multi_pv` nothing is touched.
        let mut rms = scored_lines([30, 20, mated_in(6)]);
        settle_aborted_line(&mut rms, 1, 2);
        assert!(!rms[2].is_inexact());
    }

    /// The bound printed for a line comes from that line's own flags, so a
    /// fail high of the first line still reads `lowerbound` while the second
    /// line is the one being searched.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn multipv_line_other_than_the_searched_one_keeps_its_bound() {
        let net = zero_net();
        let table = fresh_tt();
        let q = QSearch::new(&net, &table);
        let root = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
        let mut rms = scored_lines([40, 30, 10]);
        rms[0].inexact_lower = true;
        rms[1].inexact_upper = true;

        let infos = q.build_pv_infos(&root, &rms, 4, 2, 0);
        assert_eq!(infos.len(), 2);
        assert_eq!(infos[0].bound, PvBound::Lower);
        assert_eq!(infos[1].bound, PvBound::Upper);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn pv_lines_report_previous_scores_with_their_own_pv() {
        let net = zero_net();
        let table = fresh_tt();
        let q = QSearch::new(&net, &table);
        let root = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
        let mut rms = scored_lines([40, -VALUE_INFINITE, 10]);
        rms[0].inexact_lower = true;
        rms[0].uci_score = 35;
        rms[1].previous_score = 25;
        rms[1].previous_pv = vec![rms[1].mv, rms[0].mv];
        rms[2].inexact_upper = true;

        let infos = q.build_pv_infos(&root, &rms, 6, 3, 0);
        assert_eq!(infos.len(), 3);
        // A scored line carries its bound whatever its index.
        assert_eq!((infos[0].depth, infos[0].score), (6, 35));
        assert_eq!(infos[0].bound, PvBound::Lower);
        assert_eq!(infos[2].bound, PvBound::Upper);
        // An unscored line reports its previous score and PV, one ply
        // shallower and exact.
        assert_eq!((infos[1].depth, infos[1].score), (5, 25));
        assert_eq!(infos[1].bound, PvBound::Exact);
        assert_eq!(infos[1].pv, rms[1].previous_pv);

        // At depth 1 an unscored non-first line is skipped.
        assert_eq!(q.build_pv_infos(&root, &rms, 1, 3, 0).len(), 2);
    }

    /// A line never searched reads its PV from `previous_pv`, which a fresh
    /// root move already holds: the move alone, so a search stopped before
    /// its first iteration still prints that move as the PV.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn unsearched_line_prints_its_move_from_the_previous_pv() {
        let net = zero_net();
        let table = fresh_tt();
        let q = QSearch::new(&net, &table);
        let root = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
        let mut rms = scored_lines([-VALUE_INFINITE; 3]);
        assert_eq!(rms[0].previous_pv, vec![rms[0].mv]);
        // A distinct current PV shows which of the two the line printed.
        rms[0].pv = vec![rms[0].mv, rms[1].mv];

        let infos = q.build_pv_infos(&root, &rms, 1, 1, 0);
        assert_eq!(infos.len(), 1);
        assert_eq!(infos[0].pv, vec![rms[0].mv]);
        assert_eq!(infos[0].score, VALUE_DRAW);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn ponder_falls_back_to_the_candidate_on_a_moveless_tt_hit() {
        let net = zero_net();
        let mut table = fresh_tt();
        let root = pos("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1");
        let best = legal_moves(&root)[0];
        let mut child = root.clone();
        let _ = child.do_move(best);
        let candidate = legal_moves(&child)[0];
        // A score-only entry for the child position.
        prewrite(
            &mut table,
            &child,
            12,
            false,
            Bound::Lower,
            4,
            0,
            VALUE_NONE,
        );
        assert!(probe_root(&mut table, &child).0);

        let mut q = QSearch::new(&net, &table);
        let mut rm = RootMove::new(best);
        q.extract_ponder(&mut root.clone(), &mut rm, candidate);
        assert_eq!(rm.pv, vec![best, candidate]);
    }
}
