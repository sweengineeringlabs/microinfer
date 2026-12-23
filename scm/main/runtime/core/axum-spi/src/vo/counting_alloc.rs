//! Lock-free process-wide heap allocation counter wrapping [`std::alloc::System`].

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static ALLOC_TRACKING_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static DEALLOC_CALLS: AtomicU64 = AtomicU64::new(0);
static DEALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

/// Size-bucket upper bounds (inclusive) for live allocation profiling:
/// `[<=64B, 65B..1KB, 1KB..16KB, 16KB..256KB, 256KB..4MB, >4MB]`.
pub const ALLOC_BUCKET_LABELS: [&str; 6] = [
    "<=64B",
    "65B..1KB",
    "1KB..16KB",
    "16KB..256KB",
    "256KB..4MB",
    ">4MB",
];

static BUCKET_CALLS: [AtomicU64; 6] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static BUCKET_BYTES: [AtomicU64; 6] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Counting wrapper around [`System`] for live heap-allocation telemetry in `GET /v1/bench`.
pub struct CountingAlloc;

impl CountingAlloc {
    /// Enable or disable live allocation counting (disabled by default for zero-overhead prod serving).
    pub fn configure_tracking(enabled: bool) {
        ALLOC_TRACKING_ENABLED.store(enabled, Ordering::Relaxed);
    }

    /// Snapshot `(alloc_calls, alloc_bytes, dealloc_calls, dealloc_bytes)` since start or last reset.
    pub fn snapshot() -> (u64, u64, u64, u64) {
        (
            ALLOC_CALLS.load(Ordering::Relaxed),
            ALLOC_BYTES.load(Ordering::Relaxed),
            DEALLOC_CALLS.load(Ordering::Relaxed),
            DEALLOC_BYTES.load(Ordering::Relaxed),
        )
    }

    /// Snapshot per-size-bucket `(calls, bytes)` matching [`ALLOC_BUCKET_LABELS`].
    pub fn snapshot_buckets() -> [(u64, u64); 6] {
        [
            (BUCKET_CALLS[0].load(Ordering::Relaxed), BUCKET_BYTES[0].load(Ordering::Relaxed)),
            (BUCKET_CALLS[1].load(Ordering::Relaxed), BUCKET_BYTES[1].load(Ordering::Relaxed)),
            (BUCKET_CALLS[2].load(Ordering::Relaxed), BUCKET_BYTES[2].load(Ordering::Relaxed)),
            (BUCKET_CALLS[3].load(Ordering::Relaxed), BUCKET_BYTES[3].load(Ordering::Relaxed)),
            (BUCKET_CALLS[4].load(Ordering::Relaxed), BUCKET_BYTES[4].load(Ordering::Relaxed)),
            (BUCKET_CALLS[5].load(Ordering::Relaxed), BUCKET_BYTES[5].load(Ordering::Relaxed)),
        ]
    }

    /// Reset all window allocation counters to zero.
    pub fn reset() {
        ALLOC_CALLS.store(0, Ordering::Relaxed);
        ALLOC_BYTES.store(0, Ordering::Relaxed);
        DEALLOC_CALLS.store(0, Ordering::Relaxed);
        DEALLOC_BYTES.store(0, Ordering::Relaxed);
        for i in 0..6 {
            BUCKET_CALLS[i].store(0, Ordering::Relaxed);
            BUCKET_BYTES[i].store(0, Ordering::Relaxed);
        }
    }
}

// SAFETY: Delegates all allocation and deallocation directly to `std::alloc::System`.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && ALLOC_TRACKING_ENABLED.load(Ordering::Relaxed) {
            let sz = layout.size();
            let b = if sz <= 64 { 0 } else if sz <= 1024 { 1 } else if sz <= 16 * 1024 { 2 } else if sz <= 256 * 1024 { 3 } else if sz <= 4 * 1024 * 1024 { 4 } else { 5 };
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(sz as u64, Ordering::Relaxed);
            BUCKET_CALLS[b].fetch_add(1, Ordering::Relaxed);
            BUCKET_BYTES[b].fetch_add(sz as u64, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ALLOC_TRACKING_ENABLED.load(Ordering::Relaxed) {
            DEALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            DEALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() && ALLOC_TRACKING_ENABLED.load(Ordering::Relaxed) {
            let sz = layout.size();
            let b = if sz <= 64 { 0 } else if sz <= 1024 { 1 } else if sz <= 16 * 1024 { 2 } else if sz <= 256 * 1024 { 3 } else if sz <= 4 * 1024 * 1024 { 4 } else { 5 };
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(sz as u64, Ordering::Relaxed);
            BUCKET_CALLS[b].fetch_add(1, Ordering::Relaxed);
            BUCKET_BYTES[b].fetch_add(sz as u64, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        if !out.is_null() && ALLOC_TRACKING_ENABLED.load(Ordering::Relaxed) {
            let b = if new_size <= 64 { 0 } else if new_size <= 1024 { 1 } else if new_size <= 16 * 1024 { 2 } else if new_size <= 256 * 1024 { 3 } else if new_size <= 4 * 1024 * 1024 { 4 } else { 5 };
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
            BUCKET_CALLS[b].fetch_add(1, Ordering::Relaxed);
            BUCKET_BYTES[b].fetch_add(new_size as u64, Ordering::Relaxed);
            DEALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            DEALLOC_BYTES.fetch_add(layout.size() as u64, Ordering::Relaxed);
        }
        out
    }
}
