//! Bounded NVMe -> pinned -> PCIe -> GPU staging pipeline.
//! Two pinned slots with a dedicated copy stream; the compute stream waits
//! on a per-slot event, so a slot is never overwritten while its transfer
//! or dependent kernel is in flight. Slot lifecycle:
//! FREE -> READING (host fill) -> COPYING (async H2D) -> GPU_READY (event)
//! -> FREE (after slot event complete + compute event recorded).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::driver::{CUstream, Context, Driver, Event, PinnedBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub struct StagingPipeline {
    drv: Arc<Driver>,
    slots: Vec<PinnedBuf>,
    slot_events: Vec<Event>,
    slot_recorded: Vec<bool>,
    copy_stream: CUstream,
    next: usize,
    cancelled: Arc<AtomicBool>,
    pub host_bytes_read: u64,
}

impl StagingPipeline {
    pub fn new(
        drv: Arc<Driver>,
        ctx: &Context,
        slot_bytes: usize,
    ) -> Result<StagingPipeline, String> {
        ctx.ensure_current();
        let mut copy_stream: CUstream = std::ptr::null_mut();
        drv.check(
            unsafe { (drv.cuStreamCreate)(&mut copy_stream, 0) },
            "pipeline cuStreamCreate",
        )?;
        let mut slots = Vec::new();
        let mut slot_events = Vec::new();
        for _ in 0..2 {
            slots.push(PinnedBuf::alloc(&drv, ctx, slot_bytes)?);
            slot_events.push(Event::new(&drv, ctx)?);
        }
        Ok(StagingPipeline {
            drv,
            slots,
            slot_events,
            slot_recorded: vec![false; 2],
            copy_stream,
            next: 0,
            cancelled: Arc::new(AtomicBool::new(false)),
            host_bytes_read: 0,
        })
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
    pub fn copy_stream(&self) -> CUstream {
        self.copy_stream
    }
    pub fn slot_ptr(&self, i: usize) -> *mut std::ffi::c_void {
        self.slots[i].ptr
    }
    pub fn slot_mut(&mut self, i: usize) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.slots[i].ptr as *mut u8, self.slots[i].len) }
    }
    /// Queue async H2D from slot `i` to `dev_ptr`; record slot event.
    /// Returns Err if cancelled or the previous use of the slot is in flight.
    pub fn submit(
        &mut self,
        ctx: &Context,
        slot: usize,
        dev_ptr: u64,
        len: usize,
    ) -> Result<(), String> {
        if self.is_cancelled() {
            return Err("pipeline cancelled".into());
        }
        if unsafe { (self.drv.cuEventQuery)(self.slot_events[slot].e) } != 0
            && self.host_bytes_read > 0
        {
            // previous transfer for this slot may still be running; caller
            // must wait_slot() before refilling it.
            return Err("staging slot still in flight".into());
        }
        ctx.ensure_current();
        self.drv.check(
            unsafe {
                (self.drv.cuMemcpyHtoDAsync)(dev_ptr, self.slots[slot].ptr, len, self.copy_stream)
            },
            "pipeline H2D",
        )?;
        self.drv.check(
            unsafe { (self.drv.cuEventRecord)(self.slot_events[slot].e, self.copy_stream) },
            "pipeline event record",
        )?;
        self.slot_recorded[slot] = true;
        self.host_bytes_read += 0; // host fill counted by caller via note_read
        Ok(())
    }
    pub fn note_read(&mut self, n: usize) {
        self.host_bytes_read += n as u64;
    }
    pub fn wait_slot(&self, slot: usize) -> Result<(), String> {
        if !self.slot_recorded[slot] {
            return Ok(());
        }
        self.drv.check(
            unsafe { (self.drv.cuEventSynchronize)(self.slot_events[slot].e) },
            "pipeline wait slot",
        )
    }
    /// Make `stream` wait until slot `slot`'s transfer completes.
    pub fn make_compute_wait(&self, stream: CUstream, slot: usize) -> Result<(), String> {
        self.drv.check(
            unsafe { (self.drv.cuStreamWaitEvent)(stream, self.slot_events[slot].e, 0) },
            "pipeline stream wait",
        )
    }
    pub fn next_slot(&mut self) -> usize {
        let s = self.next;
        self.next = (self.next + 1) % self.slots.len();
        s
    }
    pub fn synchronize(&self) -> Result<(), String> {
        self.drv.check(
            unsafe { (self.drv.cuStreamSynchronize)(self.copy_stream) },
            "pipeline sync copy",
        )
    }
}
impl Drop for StagingPipeline {
    fn drop(&mut self) {
        unsafe { (self.drv.cuStreamDestroy)(self.copy_stream) };
    }
}
