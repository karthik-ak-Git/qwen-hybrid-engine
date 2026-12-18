//! Central GPU allocator: persistent arenas with aligned bump suballocation,
//! a hard engine-controlled ceiling, and lifetime accounting. Buffers are
//! never freed to the driver per-tensor; an arena is reset only by the caller
//! once all streams/events using it have completed (stream-safe by contract).
#![allow(clippy::unnecessary_map_or)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::driver::{CUstream, Context, DevBuf, Driver, Event};
use std::sync::Arc;

pub const GPU_CEILING_BYTES: u64 = 2_000_000_000;

#[derive(Default, Debug, Clone, Copy)]
pub struct Budget {
    pub limit: u64,
    pub reserved: u64,
    pub peak: u64,
}
impl Budget {
    pub fn new(limit: u64) -> Budget {
        Budget {
            limit,
            reserved: 0,
            peak: 0,
        }
    }
    pub fn reserve(&mut self, n: u64) -> Result<(), String> {
        if self
            .reserved
            .checked_add(n)
            .map_or(true, |t| t > self.limit)
        {
            return Err(format!(
                "GPU ceiling: reserving {} would exceed {} (reserved {})",
                n, self.limit, self.reserved
            ));
        }
        self.reserved += n;
        self.peak = self.peak.max(self.reserved);
        Ok(())
    }
    pub fn release(&mut self, n: u64) {
        self.reserved = self.reserved.saturating_sub(n);
    }
}

pub struct Arena {
    buf: DevBuf,
    cap: usize,
    used: usize,
    budget_acct: u64,
    /// Event recorded on the last stream that used this arena. The arena
    /// must not be reset/reused while this event is incomplete.
    pending: Vec<Event>,
    drv: Arc<Driver>,
}
impl Arena {
    pub fn new(
        drv: &Arc<Driver>,
        ctx: &Context,
        budget: &mut Budget,
        cap: usize,
    ) -> Result<Arena, String> {
        budget.reserve(cap as u64)?;
        match DevBuf::alloc(drv, ctx, cap) {
            Ok(buf) => Ok(Arena {
                buf,
                cap,
                used: 0,
                budget_acct: cap as u64,
                pending: Vec::new(),
                drv: drv.clone(),
            }),
            Err(e) => {
                budget.release(cap as u64);
                Err(e)
            }
        }
    }
    pub fn base(&self) -> u64 {
        self.buf.ptr
    }
    pub fn capacity(&self) -> usize {
        self.cap
    }
    pub fn used(&self) -> usize {
        self.used
    }
    pub fn high_water(&self) -> usize {
        self.used
    }
    /// Fragmentation proxy for a bump allocator: bytes lost to alignment + tail slack.
    pub fn wasted(&self) -> usize {
        self.cap - self.used
    }
    pub fn alloc(&mut self, size: usize, align: usize) -> Result<u64, String> {
        let align = align.max(1);
        let start = (self.used + align - 1) & !(align - 1);
        let end = start.checked_add(size).ok_or("arena overflow")?;
        if end > self.cap {
            return Err(format!(
                "arena exhausted: want {}B at {} (cap {})",
                size, start, self.cap
            ));
        }
        self.used = end;
        Ok(self.base() + start as u64)
    }
    /// Record completion of GPU work using this arena on `stream`.
    pub fn mark_used(&mut self, ctx: &Context, stream: CUstream) -> Result<(), String> {
        let ev = Event::new(&self.drv, ctx)?;
        self.drv.check(
            unsafe { (self.drv.cuEventRecord)(ev.e, stream) },
            "arena mark_used",
        )?;
        self.pending.push(ev);
        Ok(())
    }
    pub fn is_safe_to_reuse(&self) -> bool {
        self.pending
            .iter()
            .all(|ev| unsafe { (self.drv.cuEventQuery)(ev.e) == 0 })
    }
    /// Reset watermark only if no recorded GPU work is still in flight.
    pub fn try_reset(&mut self) -> Result<(), String> {
        if !self.is_safe_to_reuse() {
            return Err("arena still in use by GPU work (event incomplete)".into());
        }
        self.pending.clear();
        self.used = 0;
        Ok(())
    }
    /// Synchronize on the pending event, then reset.
    pub fn reset(&mut self) -> Result<(), String> {
        for ev in &self.pending {
            self.drv.check(
                unsafe { (self.drv.cuEventSynchronize)(ev.e) },
                "arena reset sync",
            )?;
        }
        self.pending.clear();
        self.used = 0;
        Ok(())
    }
    pub fn into_budget(self, budget: &mut Budget) -> u64 {
        let n = self.budget_acct;
        budget.release(n);
        n
    }
}
impl Drop for Arena {
    fn drop(&mut self) { /* budget accounting is explicit via into_budget; raw free via DevBuf drop */
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budget_ceiling_enforced() {
        let mut b = Budget::new(100);
        b.reserve(80).unwrap();
        assert!(b.reserve(30).is_err());
        b.release(80);
        b.reserve(100).unwrap();
        assert_eq!(b.peak, 100);
    }
    #[test]
    fn arena_alignment_and_exhaustion() {
        let ctx = Context::new().unwrap();
        let mut budget = Budget::new(GPU_CEILING_BYTES);
        let mut a = Arena::new(&ctx.drv, &ctx, &mut budget, 4096).unwrap();
        let p1 = a.alloc(3, 256).unwrap();
        let p2 = a.alloc(3, 256).unwrap();
        assert_eq!(p1 % 256, 0);
        assert_eq!(p2 % 256, 0);
        assert!(p2 > p1);
        assert!(a.alloc(8192, 16).is_err());
        a.try_reset().unwrap();
        assert_eq!(a.used(), 0);
        assert!(Budget::new(10).reserve(11).is_err());
    }
}
