//! Tests for the transposition table, against the reference's semantics.
//!
//! # Addressing model used throughout
//!
//! With `resize(1)` the table holds `1 MiB / 32 = 2¹⁵` clusters, so
//!
//! ```text
//! cluster_index_pre_side = mul_hi64(key, 32768) = key >> 49
//! in_cluster_tag         = key & 0x1fffff
//! side_to_move           = key & 1
//! ```
//!
//! Those ranges are disjoint apart from bit 0, which is both the side to move
//! and the low tag bit; [`key`] sets the cluster and a fragment above bit 0,
//! and [`on_side`] sets bit 0. Bit 0 of the key is copied into cluster-index
//! bit 0, so fixing `hi` **and** the side keeps a family of keys in one
//! cluster while the fragment varies.

use attic_storage::{Bound, DEPTH_NONE, TTData, TranspositionTable};

/// Build a key that lands in cluster `hi` (before the side fold) with
/// in-cluster tag `frag << 1` and Black to move. Requires `hi < 2¹⁵`.
fn key(hi: u64, frag: u16) -> u64 {
    assert!(hi < (1 << 15));
    (hi << 49) | (frag as u64) << 1
}

/// `k` with `side` (0 or 1) to move, in bit 0.
fn on_side(k: u64, side: u8) -> u64 {
    assert_eq!(k & 1, 0, "the key already carries a side");
    k | side as u64
}

/// A probe's move check that accepts every stored move.
fn any(_: u16) -> bool {
    true
}

/// Probe `k` and store through the returned writer, at the table's current
/// generation as a real caller would.
#[allow(clippy::too_many_arguments)]
fn store(
    tt: &mut TranspositionTable,
    k: u64,
    side: u8,
    value: i32,
    pv: bool,
    bound: Bound,
    depth: i32,
    mv: u16,
    eval: i32,
) {
    let generation = tt.generation();
    let k = on_side(k, side);
    let (_, _, w) = tt.probe(k, any);
    w.write(k, value, pv, bound, depth, mv, eval, generation);
}

#[test]
#[cfg_attr(miri, ignore)]
fn store_probe_round_trip_every_field() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);

    let k = key(100, 0x1234);
    let side = 0;

    let (found, data, w) = tt.probe(on_side(k, side), any);
    assert!(!found);
    assert_eq!(data, miss_sentinel());
    w.write(
        k,
        -321,
        true,
        Bound::Lower,
        17,
        0x0abc,
        -654,
        tt_generation_zero(),
    );

    let (found, data, _) = tt.probe(on_side(k, side), any);
    assert!(found);
    assert_eq!(data.value, -321);
    assert_eq!(data.eval, -654);
    assert_eq!(data.depth, 17);
    assert_eq!(data.bound, Bound::Lower);
    assert!(data.is_pv);
    assert_eq!(data.move16, 0x0abc);
}

#[test]
#[cfg_attr(miri, ignore)]
fn every_bound_and_pv_combination_round_trips() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let side = 1;

    for (i, bound) in [Bound::None, Bound::Upper, Bound::Lower, Bound::Exact]
        .into_iter()
        .enumerate()
    {
        for pv in [false, true] {
            let frag = 0x100 + (i as u16) * 2 + pv as u16;
            let k = key(7, frag);
            store(&mut tt, k, side, 10 + i as i32, pv, bound, 5, frag, -10);
            let (found, data, _) = tt.probe(on_side(k, side), any);
            assert!(found, "bound={bound:?} pv={pv} should be found");
            assert_eq!(data.bound, bound);
            assert_eq!(data.is_pv, pv);
            assert_eq!(data.value, 10 + i as i32);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn miss_on_wrong_key() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let side = 0;

    let stored = key(42, 0xBEEF);
    store(
        &mut tt,
        stored,
        side,
        100,
        false,
        Bound::Exact,
        8,
        0x0111,
        100,
    );

    let (found, data, _) = tt.probe(on_side(key(42, 0xBEE0), side), any);
    assert!(!found);
    assert_eq!(data, miss_sentinel());

    let (found, _, _) = tt.probe(on_side(key(99, 0xBEEF), side), any);
    assert!(!found);

    // The opposite side lands in a different cluster.
    let (found, _, _) = tt.probe(on_side(stored, 1), any);
    assert!(!found);
}

#[test]
#[cfg_attr(miri, ignore)]
fn replacement_evicts_lowest_priority_entry() {
    // Fill one three-entry cluster, all written at generation 0 so every
    // relative_age is 0 and replace_priority == depth8 == depth − DEPTH_NONE.
    //
    //   slot 0: frag 1, depth 10 → depth8 13, priority 13
    //   slot 1: frag 2, depth  5 → depth8  8, priority  8   ← lowest
    //   slot 2: frag 3, depth 20 → depth8 23, priority 23
    //
    // A miss then replaces the lowest-priority entry, i.e. slot 1 (frag 2).
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let side = 0;
    let hi = 100;

    store(&mut tt, key(hi, 1), side, 0, false, Bound::Lower, 10, 1, 0);
    store(&mut tt, key(hi, 2), side, 0, false, Bound::Lower, 5, 2, 0);
    store(&mut tt, key(hi, 3), side, 0, false, Bound::Lower, 20, 3, 0);

    assert!(tt.probe(on_side(key(hi, 1), side), any).0);
    assert!(tt.probe(on_side(key(hi, 2), side), any).0);
    assert!(tt.probe(on_side(key(hi, 3), side), any).0);

    store(&mut tt, key(hi, 4), side, 0, false, Bound::Lower, 1, 4, 0);

    assert!(
        !tt.probe(on_side(key(hi, 2), side), any).0,
        "frag 2 should have been evicted"
    );
    assert!(
        tt.probe(on_side(key(hi, 1), side), any).0,
        "frag 1 should survive"
    );
    assert!(
        tt.probe(on_side(key(hi, 3), side), any).0,
        "frag 3 should survive"
    );
    assert!(
        tt.probe(on_side(key(hi, 4), side), any).0,
        "frag 4 should now be present"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn generation_aging_lowers_replacement_priority() {
    // A deep-but-old entry loses to a shallow-but-fresh one once enough
    // generations pass, because replace_priority = depth8 − 8·relative_age.
    //
    // After three new_search() bumps the table is at generation 3:
    //   P: frag 1, depth 20, gen 0 → depth8 23, age 3, priority 23 − 24 = −1  ← lowest
    //   Q: frag 2, depth  3, gen 3 → depth8  6, age 0, priority  6
    //   R: frag 3, depth  8, gen 3 → depth8 11, age 0, priority 11
    //
    // Without aging P's priority would be 23 (highest, never evicted); aging
    // flips it to the lowest, so the miss evicts P.
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let side = 0;
    let hi = 200;

    assert_eq!(tt.generation(), 0);
    store(&mut tt, key(hi, 1), side, 0, false, Bound::Lower, 20, 1, 0);

    tt.new_search();
    tt.new_search();
    tt.new_search();
    assert_eq!(tt.generation(), 3);
    store(&mut tt, key(hi, 2), side, 0, false, Bound::Lower, 3, 2, 0);
    store(&mut tt, key(hi, 3), side, 0, false, Bound::Lower, 8, 3, 0);

    assert!(tt.probe(on_side(key(hi, 1), side), any).0);
    assert!(tt.probe(on_side(key(hi, 2), side), any).0);
    assert!(tt.probe(on_side(key(hi, 3), side), any).0);

    store(&mut tt, key(hi, 4), side, 0, false, Bound::Lower, 1, 4, 3);
    assert!(
        !tt.probe(on_side(key(hi, 1), side), any).0,
        "aged deep entry P should be evicted"
    );
    assert!(
        tt.probe(on_side(key(hi, 2), side), any).0,
        "fresh shallow entry Q should survive"
    );
    assert!(
        tt.probe(on_side(key(hi, 3), side), any).0,
        "fresh entry R should survive"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn save_preserves_move_when_new_move_absent() {
    // The reference keeps the old move when the incoming one is none and the
    // key still matches, refreshing only the value.
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let side = 0;
    let k = key(300, 0x55);

    store(&mut tt, k, side, 1, false, Bound::Lower, 10, 0x0777, 1);
    store(&mut tt, k, side, 2, false, Bound::Lower, 12, 0, 2);

    let (found, data, _) = tt.probe(on_side(k, side), any);
    assert!(found);
    assert_eq!(
        data.move16, 0x0777,
        "old move retained when new move is absent"
    );
    assert_eq!(data.value, 2, "value refreshed");
    assert_eq!(data.depth, 12, "depth refreshed");
}

#[test]
#[cfg_attr(miri, ignore)]
fn tags_are_the_low_21_key_bits() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let side = 0;
    let hi = 400;
    let k = key(hi, 0x5);

    store(&mut tt, k, side, 9, false, Bound::Lower, 6, 0, 9);

    // Bits 16..21 are part of the tag.
    assert!(!tt.probe(on_side(k | 1 << 16, side), any).0);
    assert!(!tt.probe(on_side(k | 1 << 20, side), any).0);
    // Bits 21..49 are neither tag nor cluster index: such a key collides.
    let (found, data, _) = tt.probe(on_side(k | 1 << 21, side), any);
    assert!(found, "a key differing only above the tag reads the entry");
    assert_eq!(data.value, 9);
}

#[test]
#[cfg_attr(miri, ignore)]
fn tag_match_whose_move_does_not_rebuild_is_a_miss() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let side = 0;
    let k = key(500, 0x77);
    let generation = tt.generation();
    let not_0111 = |m: u16| m != 0x0111;

    // Entry 0: the tag matches, its move does not rebuild.
    store(&mut tt, k, side, 11, false, Bound::Lower, 10, 0x0111, 0);

    let (found, data, w) = tt.probe(on_side(k, side), not_0111);
    assert!(!found);
    assert_eq!(data, miss_sentinel());
    // The miss's writer targets the replacement slot, so a second entry with
    // the same tag lands beside the first.
    w.write(k, 22, false, Bound::Lower, 4, 0x0222, 0, generation);

    // The later entry is taken when the first one's move does not rebuild…
    let (found, data, _) = tt.probe(on_side(k, side), not_0111);
    assert!(found);
    assert_eq!((data.value, data.move16), (22, 0x0222));
    // …and the lowest one is taken when it does.
    let (found, data, _) = tt.probe(on_side(k, side), any);
    assert!(found);
    assert_eq!((data.value, data.move16), (11, 0x0111));
    // No entry rebuilds: a miss.
    assert!(!tt.probe(on_side(k, side), |_| false).0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn tag_match_without_a_move_is_a_hit_whatever_the_check() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let side = 1;
    let k = key(600, 0x99);

    store(&mut tt, k, side, 5, false, Bound::Upper, 3, 0, 5);
    let (found, data, _) = tt.probe(on_side(k, side), |_| false);
    assert!(found);
    assert_eq!(data.value, 5);
}

/// Store at `depth` with `bound` and `value`, then write the same key again at
/// depth 0 with no move, a write the replacement rule refuses; returns the
/// depth read back afterwards.
fn depth_after_refused_write(depth: i32, bound: Bound, value: i32) -> i32 {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let k = key(700, 0x31);
    store(&mut tt, k, 0, value, false, bound, depth, 0x0123, 0);
    store(&mut tt, k, 0, 0, false, Bound::Lower, 0, 0, 0);
    let (found, data, _) = tt.probe(on_side(k, 0), any);
    assert!(found);
    assert_eq!(data.value, value, "a refused write keeps the value");
    assert_eq!(data.move16, 0x0123, "a refused write keeps the move");
    data.depth
}

#[test]
#[cfg_attr(miri, ignore)]
fn secondary_aging_shortens_a_kept_decisive_non_exact_entry() {
    let mate = 32000 - 10;
    let mated = -32000 + 10;

    assert_eq!(depth_after_refused_write(10, Bound::Lower, mate), 9);
    assert_eq!(depth_after_refused_write(10, Bound::Upper, mated), 9);
    // Depth 5 is the shallowest that ages.
    assert_eq!(depth_after_refused_write(5, Bound::Lower, mate), 4);
    assert_eq!(depth_after_refused_write(4, Bound::Lower, mate), 4);
    // An exact entry, or a non-decisive value, is left alone.
    assert_eq!(depth_after_refused_write(10, Bound::Exact, mate), 10);
    assert_eq!(depth_after_refused_write(10, Bound::Lower, 1500), 10);
    // The smallest decisive magnitude ages; one below it does not.
    assert_eq!(depth_after_refused_write(10, Bound::Lower, 32000 - 246), 9);
    assert_eq!(depth_after_refused_write(10, Bound::Lower, 32000 - 247), 10);
}

#[test]
#[cfg_attr(miri, ignore)]
fn penalize_lowers_the_stored_depth_and_floors_at_unoccupied() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let k = key(710, 0x77);
    store(&mut tt, k, 1, 120, false, Bound::Upper, 10, 0x0456, -3);

    let (_, _, w) = tt.probe(on_side(k, 1), any);
    w.penalize(1);
    let (found, data, slot) = tt.locate(on_side(k, 1), any);
    assert!(found);
    assert_eq!(data.depth, 9);
    assert_eq!(data.value, 120, "only the depth changes");
    assert_eq!(data.move16, 0x0456);

    tt.penalize_at(slot, 2);
    assert_eq!(tt.probe(on_side(k, 1), any).1.depth, 7);

    // `DEPTH_NONE + 1` is the shallowest occupied depth; a larger penalty
    // leaves the entry unoccupied rather than wrapping.
    let k = key(711, 0x78);
    store(&mut tt, k, 1, 0, false, Bound::Lower, DEPTH_NONE + 1, 0, 0);
    let (found, data, w) = tt.probe(on_side(k, 1), any);
    assert!(found);
    assert_eq!(data.depth, DEPTH_NONE + 1);
    w.penalize(3);
    let (found, data, _) = tt.probe(on_side(k, 1), any);
    assert!(!found);
    assert_eq!(data.depth, DEPTH_NONE);
}

/// An entry penalised down to unoccupied keeps its tag and its other fields
/// in the table. A probe that matches that tag is a miss and returns the empty
/// record, not those fields, and the writer it returns still stores into the
/// entry.
#[test]
#[cfg_attr(miri, ignore)]
fn miss_on_an_unoccupied_matching_entry_returns_the_empty_record() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let k = on_side(key(712, 0x79), 0);
    store(&mut tt, k, 0, 123, true, Bound::Exact, 8, 0x0457, 45);
    let (found, _, w) = tt.probe(k, any);
    assert!(found);
    w.penalize(255);

    let (found, data, w) = tt.probe(k, any);
    assert!(!found);
    assert_eq!(data, miss_sentinel(), "no field of the old entry may show");
    let (found, data, slot) = tt.locate(k, any);
    assert!(!found);
    assert_eq!(data, TTData::none());

    w.write(k, 100, false, Bound::Lower, 8, 0x0458, 20, tt.generation());
    let (found, data, _) = tt.probe(k, any);
    assert!(found, "the writer returned with the miss must be usable");
    assert_eq!(data.value, 100);
    assert_eq!(data.move16, 0x0458);
    assert_eq!(data.eval, 20);
    assert_eq!(data.depth, 8);
    assert_eq!(data.bound, Bound::Lower);
    assert!(!data.is_pv);

    // The slot from `locate` names the same entry.
    tt.penalize_at(slot, 255);
    assert!(!tt.probe(k, any).0);
    tt.write_at(slot, k, -7, true, Bound::Upper, 3, 0, -9, tt.generation());
    let (found, data, _) = tt.probe(k, any);
    assert!(found);
    assert_eq!((data.value, data.eval, data.depth), (-7, -9, 3));
}

#[test]
#[cfg_attr(miri, ignore)]
fn resize_sizes_by_formula_and_clears() {
    let mut tt = TranspositionTable::new();
    assert_eq!(tt.cluster_count(), 0, "fresh table is empty");

    tt.resize(1);
    assert_eq!(tt.cluster_count(), 32_768);
    tt.resize(4);
    assert_eq!(tt.cluster_count(), 4 * 32_768);

    let k = key(1, 0x1);
    store(&mut tt, k, 0, 5, false, Bound::Exact, 9, 0x1, 5);
    assert!(tt.probe(on_side(k, 0), any).0);

    tt.resize(2);
    assert_eq!(tt.cluster_count(), 2 * 32_768);
    assert!(
        !tt.probe(on_side(k, 0), any).0,
        "resize to a new size clears the table"
    );

    store(&mut tt, k, 0, 7, false, Bound::Exact, 9, 0x1, 7);
    assert_eq!(tt.probe(on_side(k, 0), any).1.value, 7);
}

#[test]
#[cfg_attr(miri, ignore)]
fn resize_to_same_size_is_a_no_op() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let k = key(5, 0x9);
    store(&mut tt, k, 0, 5, false, Bound::Exact, 9, 0x9, 5);
    let before = tt.checksum();

    // The same MiB yields the same cluster count, which the reference's early
    // return leaves untouched.
    tt.resize(1);
    assert_eq!(tt.cluster_count(), 32_768);
    assert_eq!(
        tt.checksum(),
        before,
        "same-size resize leaves the table intact"
    );
    assert!(tt.probe(on_side(k, 0), any).0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn reallocate_to_same_size_clears() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let k = key(5, 0x9);
    store(&mut tt, k, 0, 5, false, Bound::Exact, 9, 0x9, 5);
    assert!(tt.probe(on_side(k, 0), any).0);

    tt.reallocate(1);
    assert_eq!(tt.cluster_count(), 32_768);
    assert!(
        !tt.probe(on_side(k, 0), any).0,
        "a forced reallocation starts from an empty table"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn clear_zeroes_entries_and_generation() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    tt.new_search();
    let k = key(11, 0x22);
    store(&mut tt, k, 0, 5, false, Bound::Exact, 9, 0x22, 5);
    assert!(tt.probe(on_side(k, 0), any).0);

    tt.clear();
    assert_eq!(tt.generation(), 0, "clear resets generation");
    assert!(!tt.probe(on_side(k, 0), any).0, "clear empties every entry");
}

/// Fill `tt` (sized at 1 MiB) so that every cluster holds entries and the
/// generation is non-zero.
fn fill_every_cluster(tt: &mut TranspositionTable) {
    tt.new_search();
    for hi in 0..(1u64 << 15) {
        for side in 0..2u8 {
            for frag in 1..=3u16 {
                store(tt, key(hi, frag), side, 5, true, Bound::Exact, 9, frag, 5);
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn clear_with_threads_empties_every_entry_at_any_thread_count() {
    let mut empty = TranspositionTable::new();
    empty.resize(1);
    let empty_sum = empty.checksum();

    let mut tt = TranspositionTable::new();
    tt.resize(1);
    // Thread counts that do and do not divide the table's byte size, and one
    // whose stride is not a whole number of clusters.
    for threads in [1usize, 2, 3, 7, 64] {
        fill_every_cluster(&mut tt);
        assert_ne!(tt.checksum(), empty_sum);

        tt.clear_with_threads(threads, |_| {});
        assert_eq!(tt.generation(), 0, "{threads} threads: generation reset");
        assert_eq!(
            tt.checksum(),
            empty_sum,
            "{threads} threads: every entry cleared",
        );
    }

    fill_every_cluster(&mut tt);
    tt.clear();
    assert_eq!(tt.checksum(), empty_sum, "single-thread clear");
}

#[test]
fn clear_with_threads_starts_each_thread_once() {
    use std::sync::Mutex;

    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let started = Mutex::new(Vec::new());
    tt.clear_with_threads(5, |i| started.lock().unwrap().push(i));
    let mut started = started.into_inner().unwrap();
    started.sort_unstable();
    assert_eq!(started, vec![0, 1, 2, 3, 4]);
}

#[test]
fn clear_with_threads_on_an_unsized_table_is_a_no_op() {
    let mut tt = TranspositionTable::new();
    tt.new_search();
    tt.clear_with_threads(4, |_| {});
    assert_eq!(tt.cluster_count(), 0);
    assert_eq!(tt.generation(), 0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn resize_reports_whether_it_allocated() {
    let mut tt = TranspositionTable::new();
    assert!(tt.resize(1));
    assert!(!tt.resize(1));
    assert!(tt.resize(2));
}

#[test]
fn new_search_wraps_within_five_bits() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    // The generation is 5 bits, so 32 bumps wrap back to 0.
    for _ in 0..31 {
        tt.new_search();
    }
    assert_eq!(tt.generation(), 31);
    tt.new_search();
    assert_eq!(tt.generation(), 0, "generation wraps at 2^5");
}

#[test]
#[cfg_attr(miri, ignore)]
fn determinism_identical_sequences_yield_identical_tables() {
    fn run() -> TranspositionTable {
        let mut tt = TranspositionTable::new();
        tt.resize(1);
        for round in 0..4 {
            tt.new_search();
            for f in 1..=6u16 {
                let k = key((f as u64) * 3, f.wrapping_mul(37).wrapping_add(1));
                store(
                    &mut tt,
                    k,
                    (f & 1) as u8,
                    (round * 100 + f as i32) - 250,
                    f % 2 == 0,
                    Bound::Lower,
                    (f as i32) + round,
                    f,
                    round * 10,
                );
            }
        }
        tt
    }

    assert_eq!(run().checksum(), run().checksum());
}

/// The alignment the TT allocation uses on this target, mirroring the private
/// `TT_ALLOC_ALIGN`.
const EXPECTED_TT_ALIGN: usize = if cfg!(target_os = "linux") {
    2 * 1024 * 1024
} else {
    4096
};

#[test]
#[cfg_attr(miri, ignore)]
fn resized_table_base_pointer_is_page_aligned() {
    let mut tt = TranspositionTable::new();
    assert_eq!(tt.backing_ptr_addr(), 0, "unsized table reports no address");

    for &mb in &[1usize, 2, 8, 64] {
        tt.resize(mb);
        let addr = tt.backing_ptr_addr();
        assert_ne!(addr, 0);
        assert_eq!(
            addr % EXPECTED_TT_ALIGN,
            0,
            "TT base for {mb} MiB not {EXPECTED_TT_ALIGN}-aligned",
        );
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn fresh_resize_reads_back_all_misses() {
    // The allocation is zeroed, so a freshly resized table is fully unoccupied,
    // exactly like the reference's post-resize clear.
    let mut tt = TranspositionTable::new();
    tt.resize(2);
    for hi in 0..2048u64 {
        for side in 0..2u8 {
            // A nonzero fragment cannot match the zeroed entries' `key == 0`,
            // so this takes the true miss path.
            let k = key(hi & 0x7fff, (hi as u16).wrapping_mul(7) | 1);
            let (found, data, _) = tt.probe(on_side(k, side), any);
            assert!(!found, "fresh table entry occupied at hi={hi}");
            assert_eq!(data, miss_sentinel());
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn resize_grow_shrink_same_cycles_preserve_semantics() {
    let mut tt = TranspositionTable::new();
    let k = key(3, 0xabcd);

    for &mb in &[1usize, 4, 2, 8, 8, 1, 1, 16] {
        let prev_count = tt.cluster_count();
        let prev_sum = tt.checksum();
        tt.resize(mb);
        assert_eq!(tt.cluster_count(), mb * 32_768);

        if tt.cluster_count() == prev_count {
            assert_eq!(tt.checksum(), prev_sum, "same-size resize must be a no-op");
        } else {
            assert_eq!(tt.backing_ptr_addr() % EXPECTED_TT_ALIGN, 0);
            assert!(
                !tt.probe(on_side(k, 0), any).0,
                "grow/shrink clears the table"
            );
            store(&mut tt, k, 0, 42, false, Bound::Exact, 9, 0xabcd, 42);
            assert_eq!(tt.probe(on_side(k, 0), any).1.value, 42);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn many_resizes_do_not_leak_or_corrupt() {
    // A double free or mismatched layout would trip the allocator here, and the
    // final store/probe proves the last allocation is sound.
    let mut tt = TranspositionTable::new();
    for i in 0..40u64 {
        let mb = 1 + (i % 4) as usize; // cycles 1,2,3,4 → forces real reallocs
        tt.resize(mb);
        let k = key(i & 0x7fff, i as u16);
        store(&mut tt, k, 0, 3, false, Bound::Exact, 5, i as u16, 3);
        assert!(tt.probe(on_side(k, 0), any).0);
    }
}

/// A best-effort transparent-huge-page uptake diagnostic, reporting the
/// `AnonHugePages` figure `/proc/self/smaps` gives for the TT's mapping right
/// after the allocation and again after a multi-threaded clear has written it.
/// It never fails the suite: THP availability is environmental.
#[test]
#[cfg(target_os = "linux")]
#[cfg_attr(miri, ignore)]
fn thp_uptake_diagnostic_over_64mib() {
    let mut tt = TranspositionTable::new();
    tt.resize(64); // large enough that the kernel can back it with huge pages
    let base = tt.backing_ptr_addr();
    assert_ne!(base, 0);

    report_anon_huge_pages("after allocation", base);
    tt.clear_with_threads(2, |_| {});
    report_anon_huge_pages("after a 2-thread clear", base);
}

#[cfg(target_os = "linux")]
fn report_anon_huge_pages(when: &str, base: usize) {
    use std::fs;

    let smaps = match fs::read_to_string("/proc/self/smaps") {
        Ok(s) => s,
        Err(e) => {
            eprintln!("THP diagnostic: /proc/self/smaps unreadable ({e}); skipping");
            return;
        }
    };

    // smaps is a sequence of blocks, each headed by `start-end perms ...`.
    fn header_contains(line: &str, base: u64) -> Option<bool> {
        let range = line
            .split_once(' ')
            .map(|(r, _)| r)
            .filter(|r| r.contains('-'))?;
        let (start, end) = range.split_once('-')?;
        let s = u64::from_str_radix(start, 16).ok()?;
        let e = u64::from_str_radix(end, 16).ok()?;
        Some((s..e).contains(&base))
    }

    let mut in_region = false;
    let mut anon_huge_kb: Option<u64> = None;
    for line in smaps.lines() {
        if let Some(contains) = header_contains(line, base as u64) {
            in_region = contains;
        } else if in_region && let Some(rest) = line.strip_prefix("AnonHugePages:") {
            anon_huge_kb = rest
                .trim()
                .strip_suffix(" kB")
                .and_then(|n| n.trim().parse::<u64>().ok());
            break;
        }
    }

    match anon_huge_kb {
        Some(kb) => eprintln!(
            "THP diagnostic ({when}): TT region at {base:#x} backed by {kb} kB \
             AnonHugePages (0 means THP disabled or not yet faulted in)"
        ),
        None => eprintln!(
            "THP diagnostic: no AnonHugePages line found for TT region at {base:#x} \
             (kernel without THP accounting); skipping"
        ),
    }
}

/// The `TTData` a miss returns.
fn miss_sentinel() -> TTData {
    TTData {
        move16: 0,
        value: attic_storage::VALUE_NONE,
        eval: attic_storage::VALUE_NONE,
        depth: DEPTH_NONE,
        bound: Bound::None,
        is_pv: false,
    }
}

/// The generation of a freshly resized table.
fn tt_generation_zero() -> u8 {
    0
}
