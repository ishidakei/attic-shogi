//! Transposition table, a port of the reference's, specialised to the engine's
//! default build configuration: a 64-bit position key whose low 21 bits are the
//! in-cluster tag, and 32-byte clusters each holding one `u64` that packs three
//! 21-bit tags, followed by three 8-byte entries.
//!
//! Those choices are load-bearing for search-node parity. The cluster size and
//! the `clusterCount = mb·2²⁰ / sizeof(Cluster)` arithmetic together decide
//! which positions collide, the tag width decides which collisions go
//! unnoticed, and the in-cluster replacement and aging policies decide which
//! entry survives.
//!
//! The Storage layer must not depend on the State layer, so this module speaks
//! in primitives: a `u64` key whose bit zero is the side to move, and the best
//! move as its low-16-bit fragment. A probe asks its caller whether a stored fragment
//! rebuilds into a move in the probed position, since a tag match whose move
//! does not rebuild counts as a miss; widening the fragment and validating it
//! further is the Search layer's job.
//!
//! # Threading
//!
//! The table is shared as `Arc<TranspositionTable>`, and every tag word and
//! entry field is an atomic accessed with [`Ordering::Relaxed`] — the
//! Rust-sound equivalent of the reference's racy, lock-free cluster.
//!
//! Relaxed atomics make each *field* access indivisible, but a tag and its
//! entry are six fields with no cross-field atomicity, so a concurrent write
//! can land between this thread's reads and a probe can return a payload
//! mixing an old tag with a new value. **This is tolerated, as the reference
//! tolerates it**: a mismatched tag reads back as a miss or a wrong-position
//! hit, and the Search layer validates every TT move against the actual
//! position before trusting it.
//!
//! [`TranspositionTable::resize`] and [`TranspositionTable::clear`] take
//! `&mut self`, so the driver must reach them through [`Arc::get_mut`], which
//! returns `Some` only once every worker has dropped its clone. The type system
//! therefore enforces that a resize or clear never races a probe.

use std::marker::PhantomData;
use std::mem::{size_of, size_of_val};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicI16, AtomicU8, AtomicU16, AtomicU64, Ordering};

use crate::large_page::{self, LargePageAlloc, Zeroable};

/// The single memory ordering used for every entry field access, matching the
/// reference's unsynchronised reads and writes.
const REL: Ordering = Ordering::Relaxed;

/// Search value, mirroring the reference's `int`-typed `Value`. Stored in an
/// entry truncated to `i16`, which every real value fits.
pub type Value = i32;

/// Search depth, mirroring the reference's `int`-typed `Depth`. Stored in an
/// entry offset by [`DEPTH_NONE`] and truncated to `u8`.
pub type Depth = i32;

/// `DEPTH_NONE`. Entries store `depth8 = depth − DEPTH_NONE`, so an all-zero
/// entry reads back as `DEPTH_NONE` and counts as unoccupied.
pub const DEPTH_NONE: Depth = -3;

/// `VALUE_NONE`, the sentinel returned for a miss.
pub const VALUE_NONE: Value = 32002;

/// `VALUE_INFINITE`. A stored value at or beyond it is not a search result.
const VALUE_INFINITE: Value = 32001;

/// `VALUE_TB_WIN_IN_MAX_PLY` (`VALUE_MATE − MAX_PLY`): the smallest decisive
/// magnitude.
const VALUE_TB_WIN_IN_MAX_PLY: Value = 32000 - 246;

/// The reference's default `USI_Hash` in MiB. Only the default the driver
/// passes to `resize`: a fresh table is empty, like the reference's
/// default-constructed one.
pub const DEFAULT_HASH_MB: usize = 1024;

// The `genBound8` bit layout: `generation (5) | bound (2) << 5 | pv (1) << 7`.
const GENERATION_BITS: u8 = 5;
const GENERATION_MASK: u8 = (1 << GENERATION_BITS) - 1;
const BOUND_SHIFT: u8 = GENERATION_BITS;
const BOUND_MASK: u8 = 0b11 << BOUND_SHIFT;
const PV_SHIFT: u8 = BOUND_SHIFT + 2;
const PV_MASK: u8 = 1 << PV_SHIFT;

/// Number of entries per cluster.
const CLUSTER_SIZE: usize = 3;

/// Width of an in-cluster tag: the low bits of the position key.
const KEY_BITS: u32 = 21;
const KEY_MASK: u64 = (1 << KEY_BITS) - 1;

/// Bound type of a stored value. The discriminants matter:
/// `Exact == Upper | Lower`, and the value is packed into `genBound8`.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    /// No bound — used when only a move / static eval is stored.
    None = 0,
    /// Upper bound: the true value is `≤` the stored value (fail-low).
    Upper = 1,
    /// Lower bound: the true value is `≥` the stored value (fail-high).
    Lower = 2,
    /// Exact value (PV node, non-mate).
    Exact = 3,
}

impl Bound {
    /// Recover a `Bound` from its 2-bit encoding. Every value `0..=3` is valid.
    #[inline]
    fn from_u8(v: u8) -> Bound {
        match v & 0b11 {
            0 => Bound::None,
            1 => Bound::Upper,
            2 => Bound::Lower,
            _ => Bound::Exact,
        }
    }
}

/// A decoded copy of an entry's payload (`TTData`). Nothing here borrows the
/// table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TTData {
    /// Best move for this position, as a 16-bit fragment (`0` = none).
    pub move16: u16,
    /// Search value returned at this node.
    pub value: Value,
    /// Static / qsearch evaluation at this node.
    pub eval: Value,
    /// Depth the value was searched to.
    pub depth: Depth,
    /// Bound type of `value`.
    pub bound: Bound,
    /// Whether this was a PV node.
    pub is_pv: bool,
}

impl TTData {
    /// The empty record every miss of [`TranspositionTable::probe`] returns: no
    /// move, no value, no evaluation, no depth, no bound, not PV.
    #[inline]
    pub fn none() -> TTData {
        TTData {
            move16: 0,
            value: VALUE_NONE,
            eval: VALUE_NONE,
            depth: DEPTH_NONE,
            bound: Bound::None,
            is_pv: false,
        }
    }
}

/// This entry's age relative to `curr_generation` (`TTEntry::relative_age`),
/// computed from a raw `gen_bound8` byte.
///
/// Generations are counted like clock hours: `0 − 1 == 31`. Wrapping
/// subtraction then masking to 5 bits gives the required borrow whatever the
/// pv / bound bits packed alongside hold.
#[inline]
fn relative_age(gen_bound8: u8, curr_generation: u8) -> u8 {
    curr_generation.wrapping_sub(gen_bound8) & GENERATION_MASK
}

/// `is_decisive`: a mate or mated score, at any distance within `MAX_PLY`.
#[inline]
fn is_decisive(v: Value) -> bool {
    v >= VALUE_TB_WIN_IN_MAX_PLY || v <= -VALUE_TB_WIN_IN_MAX_PLY
}

/// A single transposition-table entry — 8 bytes, laid out field-for-field like
/// the reference's `TTEntry`, with each field an atomic. Its tag lives in the
/// owning [`Cluster`]'s `keys` word. `#[repr(C)]` pins the layout so that a
/// [`Cluster`] is exactly 32 bytes and the `clusterCount` arithmetic matches
/// the reference.
#[repr(C)]
#[derive(Default)]
struct TTEntry {
    /// `depth − DEPTH_NONE`; `0` means unoccupied.
    depth8: AtomicU8,
    /// Packed `generation | bound << 5 | pv << 7`.
    gen_bound8: AtomicU8,
    /// Best move fragment (`Move16`).
    move16: AtomicU16,
    /// Search value.
    value16: AtomicI16,
    /// Static / qsearch eval.
    eval16: AtomicI16,
}

impl TTEntry {
    /// Decode the packed bitfields into external types (`TTEntry::read`).
    /// Under contention the six independent loads can straddle a concurrent
    /// write and yield a torn payload; see the module head.
    #[inline]
    fn read(&self) -> TTData {
        let gen_bound8 = self.gen_bound8.load(REL);
        TTData {
            move16: self.move16.load(REL),
            value: self.value16.load(REL) as Value,
            eval: self.eval16.load(REL) as Value,
            depth: DEPTH_NONE + self.depth8.load(REL) as Depth,
            bound: Bound::from_u8((gen_bound8 & BOUND_MASK) >> BOUND_SHIFT),
            is_pv: (gen_bound8 & PV_MASK) != 0,
        }
    }

    /// `TTEntry::is_occupied`: the external depth is not `DEPTH_NONE`.
    #[inline]
    fn is_occupied(&self) -> bool {
        self.depth8.load(REL) != 0
    }

    /// Replacement priority, lower being more replaceable. Computed in `i32` to
    /// match the reference's `int` promotion: the subtraction can go negative.
    #[inline]
    fn replace_priority(&self, curr_generation: u8) -> i32 {
        let depth8 = self.depth8.load(REL) as i32;
        let gen_bound8 = self.gen_bound8.load(REL);
        depth8 - 8 * relative_age(gen_bound8, curr_generation) as i32
    }

    /// `TTWriter::penalize`: `depth8 = max(depth8 - penalty, 0)`.
    #[inline]
    fn penalize(&self, penalty: u8) {
        let depth8 = self.depth8.load(REL);
        self.depth8.store(depth8.saturating_sub(penalty), REL);
    }
}

/// A cluster: the [`KEY_BITS`]-bit tags of its [`CLUSTER_SIZE`] entries packed
/// into one word (entry `i` at bit `KEY_BITS · i`; bit 63 is always clear),
/// then the entries. Entries in one cluster share a hash slot.
#[repr(C)]
#[derive(Default)]
struct Cluster {
    keys: AtomicU64,
    entry: [TTEntry; CLUSTER_SIZE],
}

impl Cluster {
    /// The tag stored for entry `i`, from a `keys` word read once.
    #[inline]
    fn tag(keys: u64, i: usize) -> u64 {
        (keys >> (KEY_BITS * i as u32)) & KEY_MASK
    }

    /// Store a new node's data into entry `index`, possibly overwriting an
    /// older position (`TTWriter::write`). `curr_generation` is an argument
    /// rather than read from the table because the reference lets learners pass
    /// a per-thread one.
    ///
    /// The tag word and the entry's `depth8` / `gen_bound8` are each read once
    /// before any store, so the replacement decision sees the pre-save state.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn save(
        &self,
        index: usize,
        k: u64,
        v: Value,
        pv: bool,
        b: Bound,
        d: Depth,
        m: u16,
        ev: Value,
        curr_generation: u8,
    ) {
        let shift = KEY_BITS * index as u32;
        let keys = self.keys.load(REL);
        let key_diff = ((keys >> shift) ^ k) & KEY_MASK;
        let entry = &self.entry[index];
        let old_depth8 = entry.depth8.load(REL);
        let old_gen_bound8 = entry.gen_bound8.load(REL);

        if m != 0 || key_diff != 0 {
            entry.move16.store(m, REL);
        }

        // The depth comparison is in `i32` to match the reference's `int`
        // promotion: `depth8 - 4` may be negative.
        if b == Bound::Exact
            || key_diff != 0
            || d - DEPTH_NONE + 2 * pv as Depth > old_depth8 as Depth - 4
            || relative_age(old_gen_bound8, curr_generation) != 0
        {
            debug_assert!(d > DEPTH_NONE);
            debug_assert!(d - DEPTH_NONE < 256);
            debug_assert!(curr_generation <= GENERATION_MASK);

            self.keys.store(keys ^ (key_diff << shift), REL);
            entry.depth8.store((d - DEPTH_NONE) as u8, REL);
            entry.gen_bound8.store(
                curr_generation | (b as u8) << BOUND_SHIFT | (pv as u8) << PV_SHIFT,
                REL,
            );
            entry.value16.store(v as i16, REL);
            entry.eval16.store(ev as i16, REL);
        } else if old_depth8 as Depth + DEPTH_NONE >= 5
            && Bound::from_u8((old_gen_bound8 & BOUND_MASK) >> BOUND_SHIFT) != Bound::Exact
        {
            // Secondary aging: a kept, deep, non-exact entry holding a decisive
            // value loses one ply of depth on every refused write, so that a
            // stale mate bound gives way. The range check guards against a torn
            // value; a racy underflow saturates at "unoccupied".
            let v16 = entry.value16.load(REL) as Value;
            if v16.abs() < VALUE_INFINITE && is_decisive(v16) {
                entry.depth8.store(old_depth8.saturating_sub(1), REL);
            }
        }
    }
}

// The `clusterCount` arithmetic assumes a 32-byte cluster, so a layout
// regression must be a compile error.
const _: () = assert!(size_of::<Cluster>() == 32);

// SAFETY: every field of a `Cluster` is an atomic integer, and an all-zero
// cluster is a valid, unoccupied one.
unsafe impl Zeroable for Cluster {}

/// The bytes of the cluster block, handed to the threads of
/// [`TranspositionTable::clear_with_threads`] for the length of the `&mut`
/// borrow of the table they were taken from, so that the threads write through
/// a raw pointer rather than through a shared reference.
struct TableBytes<'a> {
    base: NonNull<u8>,
    len: usize,
    _table: PhantomData<&'a mut [Cluster]>,
}

// SAFETY: a `TableBytes` holds the exclusive borrow of the table it was taken
// from, and its users write disjoint ranges.
unsafe impl Send for TableBytes<'_> {}
unsafe impl Sync for TableBytes<'_> {}

impl<'a> TableBytes<'a> {
    fn new(table: &'a mut [Cluster]) -> Self {
        TableBytes {
            len: size_of_val(table),
            base: NonNull::from(table).cast(),
            _table: PhantomData,
        }
    }

    /// Zero the `i`-th of `parts` equal byte ranges, the last taking the
    /// remainder.
    ///
    /// # Safety
    ///
    /// Nothing else may access the range while this runs.
    unsafe fn zero_part(&self, i: usize, parts: usize) {
        let stride = self.len / parts;
        let start = stride * i;
        let len = if i + 1 == parts {
            self.len - start
        } else {
            stride
        };
        // SAFETY: `start + len <= self.len`, which lies within the allocation
        // (or is zero for an unsized table, whose dangling base is aligned);
        // exclusivity is the caller's. Every all-zero `Cluster` is valid.
        unsafe { self.base.as_ptr().add(start).write_bytes(0, len) };
    }
}

/// High 64 bits of the 128-bit product `a · b` (`mul_hi64`), which maps a key
/// onto `0..clusterCount` without a power-of-two table size.
#[inline]
fn mul_hi64(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) >> 64) as u64
}

/// The engine's single global transposition table, a contiguous array of
/// [`Cluster`].
pub struct TranspositionTable {
    /// Allocated clusters, empty until [`Self::resize`].
    table: Box<[Cluster], LargePageAlloc>,
    /// Generation counter, bumped once per [`Self::new_search`]. Only the low
    /// [`GENERATION_BITS`] bits are significant.
    generation8: AtomicU8,
}

impl Default for TranspositionTable {
    fn default() -> Self {
        Self::new()
    }
}

impl TranspositionTable {
    /// A fresh, empty table. Call [`Self::resize`] before use.
    pub fn new() -> Self {
        TranspositionTable {
            table: large_page::zeroed_slice(0),
            generation8: AtomicU8::new(0),
        }
    }

    /// Number of allocated clusters (the reference's `clusterCount`).
    #[inline]
    pub fn cluster_count(&self) -> usize {
        self.table.len()
    }

    /// Base virtual address of the cluster allocation, so that a caller can
    /// match it against a `/proc/self/smaps` region and read how much of the TT
    /// the kernel backed with huge pages. `0` on an unsized table.
    #[inline]
    pub fn backing_ptr_addr(&self) -> usize {
        if self.table.is_empty() {
            0
        } else {
            self.table.as_ptr() as usize
        }
    }

    /// Resize the table to `mb_size` MiB (`TranspositionTable::resize`),
    /// returning whether it allocated a fresh, empty table.
    ///
    /// `clusterCount = mb_size · 1024 · 1024 / sizeof(Cluster)` is always even,
    /// which is what keeps the side-to-move fold into cluster-index bit 0 in
    /// range. A request yielding the current cluster count leaves the table
    /// untouched, as the reference does.
    pub fn resize(&mut self, mb_size: usize) -> bool {
        let new_cluster_count = mb_size * 1024 * 1024 / size_of::<Cluster>();
        debug_assert!(new_cluster_count & 1 == 0);

        if new_cluster_count == self.table.len() {
            return false;
        }

        self.reallocate(mb_size);
        true
    }

    /// Allocate a fresh `mb_size` MiB table even when the cluster count is
    /// unchanged — the reference's forced resize after a NUMA or thread-count
    /// change, so the pages are first-touched under the new layout.
    ///
    /// The fresh table reads as empty, but none of its pages is written yet:
    /// the first [`Self::clear_with_threads`] decides which NUMA node each part
    /// lands on.
    pub fn reallocate(&mut self, mb_size: usize) {
        let new_cluster_count = mb_size * 1024 * 1024 / size_of::<Cluster>();
        debug_assert!(new_cluster_count & 1 == 0);
        // Drop the old region first so the two never coexist in memory.
        self.table = large_page::zeroed_slice(0);
        self.table = large_page::zeroed_slice(new_cluster_count);
    }

    /// Zero every entry and reset the generation on the calling thread.
    pub fn clear(&mut self) {
        *self.generation8.get_mut() = 0;
        let bytes = TableBytes::new(&mut self.table);
        // SAFETY: `&mut self` excludes every other access to the table, and the
        // range is the whole of it.
        unsafe { bytes.zero_part(0, 1) };
    }

    /// Zero every entry with `thread_count` threads and reset the generation
    /// (`TranspositionTable::clear`).
    ///
    /// Thread `i` first runs `on_thread_start(i)`, where the caller binds it as
    /// it binds search worker `i`, then zeroes the `i`-th of `thread_count`
    /// equal byte ranges of the table, the last range also taking the
    /// remainder. The pages of a freshly allocated table are first written
    /// here, so each range lands on its thread's NUMA node, and the kernel can
    /// back it with huge pages from the first fault.
    pub fn clear_with_threads<F>(&mut self, thread_count: usize, on_thread_start: F)
    where
        F: Fn(usize) + Sync,
    {
        *self.generation8.get_mut() = 0;
        if self.table.is_empty() {
            return;
        }
        let thread_count = thread_count.max(1);
        let bytes = TableBytes::new(&mut self.table);
        std::thread::scope(|s| {
            for i in 0..thread_count {
                let bytes = &bytes;
                let on_thread_start = &on_thread_start;
                s.spawn(move || {
                    on_thread_start(i);
                    // SAFETY: `&mut self` excludes every access to the table
                    // other than these threads, and their ranges are disjoint.
                    unsafe { bytes.zero_part(i, thread_count) };
                });
            }
        });
    }

    /// Bump the generation at the start of a root search
    /// (`TranspositionTable::new_search`), wrapping within [`GENERATION_BITS`]
    /// so that it never spills into the bound / pv bits of `genBound8`.
    pub fn new_search(&self) {
        let next = self.generation8.load(REL).wrapping_add(1) & GENERATION_MASK;
        self.generation8.store(next, REL);
    }

    /// The current generation used when writing new data
    /// (`TranspositionTable::generation`).
    #[inline]
    pub fn generation(&self) -> u8 {
        self.generation8.load(REL)
    }

    /// Approximate table occupancy in permille, counting only entries younger
    /// than `max_age` (`TranspositionTable::hashfull`). Samples the first 1000
    /// clusters; the reference requires the table to hold at least that many,
    /// while a shorter table here is simply sampled whole, which keeps the
    /// unsized table answering `0` instead of reading out of bounds.
    pub fn hashfull(&self, max_age: u8) -> u32 {
        let generation = self.generation8.load(REL);
        let mut cnt = 0u32;
        for cluster in self.table.iter().take(1000) {
            for entry in &cluster.entry {
                if entry.is_occupied()
                    && relative_age(entry.gen_bound8.load(REL), generation) <= max_age
                {
                    cnt += 1;
                }
            }
        }
        cnt / CLUSTER_SIZE as u32
    }

    /// Cluster index for `key` (`TranspositionTable::get_cluster`). Bit zero
    /// of a position key is its side to move, and it is copied into bit zero
    /// of the index.
    ///
    /// `mul_hi64(key, clusterCount)` lands in `0..clusterCount`; clearing bit 0
    /// and OR-ing in the key's bit 0 keeps it in range, `clusterCount` being
    /// even, while guaranteeing the two sides never share a cluster.
    #[inline]
    fn cluster_index(&self, key: u64) -> usize {
        let index = mul_hi64(key, self.table.len() as u64) as usize;
        (index & !1) | (key as usize & 1)
    }

    /// Software-prefetch the cluster [`Self::probe`] would select for `key`.
    /// A no-op on an unsized table and off x86-64.
    ///
    /// The reference issues this mid-`do_move`, the instant the post-move key
    /// is known, because its `Position` holds a TT pointer. The layering rules
    /// forbid that here, so the hint comes from the Search layer just after
    /// `do_move` returns — a few nanoseconds later, and output-preserving, a
    /// prefetch having no architectural semantics.
    #[inline]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            // On an unsized table `cluster_index` would form an out-of-bounds
            // pointer: bit 0 can be set with zero clusters.
            if self.table.is_empty() {
                return;
            }
            let ci = self.cluster_index(key);
            // SAFETY: `_mm_prefetch` is a pure hardware hint — it neither reads
            // nor writes the pointed-to memory in any observable way and cannot
            // fault. `ci` is in `0..table.len()`, guaranteed by
            // `cluster_index`, so the pointer is a live, in-bounds address of an
            // allocated `Cluster`.
            unsafe {
                use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                let ptr = self.table.as_ptr().add(ci) as *const i8;
                _mm_prefetch::<_MM_HINT_T0>(ptr);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = key;
        }
    }

    /// Look up `key` (`TranspositionTable::probe`). Bit zero of `key` must be
    /// the probed position's side to move: it selects the cluster partition.
    ///
    /// `rebuilds(move16)` tells whether a stored, non-zero move fragment
    /// rebuilds into a move in the probed position (`Position::to_move`). The
    /// lowest entry whose tag matches is taken unless its move fails to
    /// rebuild; then the later entries with the same tag are tried, and if none
    /// has a move that rebuilds (or no move), the probe is a miss.
    ///
    /// Returns `(found, data, writer)`:
    /// - `found` is `true` when a matching, occupied entry exists (possibly a
    ///   21-bit tag collision);
    /// - `data` is a copy of that entry's payload, or [`TTData::none`] on any
    ///   miss, including a tag match over an unoccupied entry;
    /// - `writer` targets the entry whose tag matched, occupied or not, or the
    ///   least-valuable entry to replace when no tag matched.
    ///
    /// Panics if the table has not been sized (`clusterCount == 0`).
    pub fn probe(&self, key: u64, rebuilds: impl Fn(u16) -> bool) -> (bool, TTData, TTWriter<'_>) {
        let (found, data, slot) = self.locate(key, rebuilds);
        (
            found,
            data,
            TTWriter {
                cluster: &self.table[slot.cluster],
                index: slot.entry,
            },
        )
    }

    /// Like [`Self::probe`] but returning the chosen entry's *location* rather
    /// than a borrowing [`TTWriter`], so that the caller can hold it across the
    /// recursive search calls that also mutate the table. The reference obtains
    /// one `TTWriter` at a node's probe and writes through it at every write
    /// site; a re-probe at write time would re-run the replacement selection
    /// against a cluster the children have since churned, and could land on a
    /// different slot.
    ///
    /// Panics if the table has not been sized (`clusterCount == 0`).
    pub fn locate(&self, key: u64, rebuilds: impl Fn(u16) -> bool) -> (bool, TTData, TtSlot) {
        assert!(
            !self.table.is_empty(),
            "TranspositionTable::probe called before resize"
        );

        let ci = self.cluster_index(key);
        let key21 = key & KEY_MASK;
        let generation = self.generation8.load(REL);
        let cluster = &self.table[ci];
        let keys = cluster.keys.load(REL);

        for (i, entry) in cluster.entry.iter().enumerate() {
            if Cluster::tag(keys, i) != key21 {
                continue;
            }
            let data = entry.read();
            if data.move16 != 0 && !rebuilds(data.move16) {
                continue;
            }
            let slot = TtSlot {
                cluster: ci,
                entry: i,
            };
            // A matching tag over an unoccupied entry (a zeroed entry whose tag
            // happens to match, or one penalised down to depth zero) can still
            // hold old fields. A miss never exposes them.
            return if entry.is_occupied() {
                (true, data, slot)
            } else {
                (false, TTData::none(), slot)
            };
        }

        let mut replace = 0;
        for i in 1..CLUSTER_SIZE {
            if cluster.entry[replace].replace_priority(generation)
                > cluster.entry[i].replace_priority(generation)
            {
                replace = i;
            }
        }

        (
            false,
            TTData::none(),
            TtSlot {
                cluster: ci,
                entry: replace,
            },
        )
    }

    /// Store into the exact entry [`Self::locate`] captured, under the same
    /// replacement policy as [`TTWriter::write`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn write_at(
        &self,
        slot: TtSlot,
        key: u64,
        value: Value,
        pv: bool,
        bound: Bound,
        depth: Depth,
        mv: u16,
        eval: Value,
        generation: u8,
    ) {
        self.table[slot.cluster].save(
            slot.entry, key, value, pv, bound, depth, mv, eval, generation,
        );
    }

    /// Lower the stored depth of the entry [`Self::locate`] captured by
    /// `penalty`, as [`TTWriter::penalize`] does.
    #[inline]
    pub fn penalize_at(&self, slot: TtSlot, penalty: u8) {
        self.table[slot.cluster].entry[slot.entry].penalize(penalty);
    }

    /// A stable checksum over the whole table, for determinism tests.
    pub fn checksum(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |x: u64| {
            h ^= x;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for cluster in self.table.iter() {
            mix(cluster.keys.load(REL));
            for e in &cluster.entry {
                mix(e.depth8.load(REL) as u64);
                mix(e.gen_bound8.load(REL) as u64);
                mix(e.move16.load(REL) as u64);
                mix(e.value16.load(REL) as u16 as u64);
                mix(e.eval16.load(REL) as u16 as u64);
            }
        }
        mix(self.generation8.load(REL) as u64);
        h
    }
}

/// The location of a resolved TT entry, captured at
/// [`TranspositionTable::locate`] time. Holds no borrow, so it survives the
/// recursive search calls between a node's probe and its writes.
#[derive(Clone, Copy, Debug)]
pub struct TtSlot {
    cluster: usize,
    entry: usize,
}

/// A single-use handle for writing one entry (`TTWriter`), obtained from
/// [`TranspositionTable::probe`].
pub struct TTWriter<'a> {
    cluster: &'a Cluster,
    index: usize,
}

impl TTWriter<'_> {
    /// Store data into the targeted entry, subject to the replacement policy
    /// (`TTWriter::write`). `key` is the full 64-bit position key (its low 21
    /// bits become the stored tag); `mv` is the 16-bit move fragment;
    /// `generation` is the current [`TranspositionTable::generation`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn write(
        self,
        key: u64,
        value: Value,
        pv: bool,
        bound: Bound,
        depth: Depth,
        mv: u16,
        eval: Value,
        generation: u8,
    ) {
        self.cluster.save(
            self.index, key, value, pv, bound, depth, mv, eval, generation,
        );
    }

    /// Lower the targeted entry's stored depth by `penalty`
    /// (`TTWriter::penalize`). It floors at the unoccupied value, so a racing
    /// writer can never make it wrap.
    #[inline]
    pub fn penalize(self, penalty: u8) {
        self.cluster.entry[self.index].penalize(penalty);
    }
}

#[cfg(test)]
mod alloc_tests {
    //! Checks on the backing store that the public API cannot observe:
    //! base-pointer alignment, size round-up, zeroed initial contents, and the
    //! unsized shape.

    use super::*;

    /// Base alignment of the cluster allocation.
    const TT_ALLOC_ALIGN: usize = crate::large_page::LARGE_PAGE_ALIGN;

    /// The alignment the current target uses, mirroring [`TT_ALLOC_ALIGN`].
    const EXPECTED_ALIGN: usize = if cfg!(target_os = "linux") {
        2 * 1024 * 1024
    } else {
        4096
    };

    #[test]
    fn align_constant_matches_target() {
        assert_eq!(TT_ALLOC_ALIGN, EXPECTED_ALIGN);
    }

    #[test]
    fn base_pointer_is_aligned() {
        for &cc in &[2usize, 32768, 3 * 32768, 1024 * 1024 / size_of::<Cluster>()] {
            let a = large_page::zeroed_slice::<Cluster>(cc);
            assert_eq!(
                a.as_ptr() as usize % TT_ALLOC_ALIGN,
                0,
                "base pointer for {cc} clusters not {TT_ALLOC_ALIGN}-aligned",
            );
            assert_eq!(a.len(), cc);
        }
    }

    #[test]
    fn resize_exposes_exactly_the_requested_clusters() {
        let mut tt = TranspositionTable::new();
        assert!(tt.resize(1));
        assert_eq!(tt.cluster_count(), 1024 * 1024 / size_of::<Cluster>());
        assert_eq!(tt.backing_ptr_addr() % TT_ALLOC_ALIGN, 0);
        assert!(!tt.resize(1));

        // The clear writes through raw pointers taken from the table's `&mut`
        // borrow; the table's own accesses afterwards must still be valid.
        tt.table[0].keys.store(1, REL);
        tt.clear_with_threads(2, |_| {});
        assert_eq!(tt.table[0].keys.load(REL), 0);
        tt.table[0].keys.store(1, REL);
        tt.clear();
        assert_eq!(tt.table[0].keys.load(REL), 0);

        tt.reallocate(2);
        assert_eq!(tt.cluster_count(), 2 * 1024 * 1024 / size_of::<Cluster>());
    }

    #[test]
    fn fresh_allocation_is_zeroed() {
        let a = large_page::zeroed_slice::<Cluster>(4096);
        for cluster in a.iter() {
            assert_eq!(cluster.keys.load(REL), 0);
            for e in &cluster.entry {
                assert!(!e.is_occupied());
                assert_eq!(e.gen_bound8.load(REL), 0);
                assert_eq!(e.move16.load(REL), 0);
                assert_eq!(e.value16.load(REL), 0);
                assert_eq!(e.eval16.load(REL), 0);
            }
        }
    }

    #[test]
    fn empty_backing_store_allocates_nothing() {
        let tt = TranspositionTable::new();
        assert_eq!(tt.cluster_count(), 0);
        assert_eq!(tt.backing_ptr_addr(), 0);
        let z = large_page::zeroed_slice::<Cluster>(0);
        assert!(z.is_empty());
    }

    #[test]
    fn repeated_alloc_and_drop_reuses_cleanly() {
        // Under a matching-layout free, repetition neither leaks nor corrupts
        // the allocator.
        for _ in 0..64 {
            let a = large_page::zeroed_slice::<Cluster>(32768);
            assert_eq!(a.len(), 32768);
            drop(a);
        }
    }
}
