//! Process-wide reservations for explicit GPU, mapping and spill allocations.
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug)]
pub struct Budget {
    bytes: AtomicU64,
    limit: u64,
}

pub static GPU: Budget = Budget::new(crate::gpu::MAX_VRAM_BYTES);
pub static MAPPED: Budget = Budget::new(4_500_000_000);
pub static SPILL: Budget = Budget::new(52_000_000_000);

#[derive(Debug)]
pub struct Reservation(&'static Budget, u64);

impl Budget {
    const fn new(limit: u64) -> Self {
        Self {
            bytes: AtomicU64::new(0),
            limit,
        }
    }
    pub fn used(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
    pub(crate) fn reserve(&'static self, n: u64) -> Option<Reservation> {
        self.bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(n).filter(|end| *end <= self.limit)
            })
            .ok()?;
        Some(Reservation(self, n))
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        self.0.bytes.fetch_sub(self.1, Ordering::AcqRel);
    }
}

#[test]
fn concurrent_limit_and_release() {
    static B: Budget = Budget::new(100);
    let hold = B.reserve(90).unwrap();
    std::thread::spawn(|| {
        assert!(B.reserve(11).is_none());
        assert!(B.reserve(u64::MAX).is_none());
        assert!(B.reserve(10).is_some());
    })
    .join()
    .unwrap();
    drop(hold);
    assert_eq!(B.used(), 0);
}
