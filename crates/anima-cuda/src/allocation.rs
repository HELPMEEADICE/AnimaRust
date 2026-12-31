//! Avoid two inter-stream events per temporary. Keep host DMA fences enabled.
use super::*;

struct RestoreTracking<'a>(&'a CudaContext);

impl Drop for RestoreTracking<'_> {
    fn drop(&mut self) {
        // SAFETY: the only untracked slice created in this scope is confined
        // to the private engine stream. Transfers are outside this scope.
        unsafe { self.0.enable_event_tracking() }
    }
}

impl Cuda {
    /// # Safety
    /// The allocation is uninitialized. Write every element before reading.
    /// All uses, including frees, must remain ordered on self.stream.
    pub(super) unsafe fn stream_alloc<T: DeviceRepr>(&self, len: usize) -> Result<CudaSlice<T>> {
        let ctx = self.stream.context();
        // SAFETY: this CUDA context is private to a thread-confined engine
        // (!Send, !Sync). No stream except self.stream receives these slices.
        // Backend entry points reject other engines' buffers. No host copies
        // or kernel launches occur while tracking is disabled. Restoring on
        // both success and error preserves cudarc's pinned host DMA fences.
        unsafe {
            let _guard = if self.track_all {
                None
            } else {
                ctx.disable_event_tracking();
                Some(RestoreTracking(ctx))
            };
            Ok(self.stream.alloc(len)?)
        }
    }
}
