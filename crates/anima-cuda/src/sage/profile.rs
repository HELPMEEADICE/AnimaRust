//! Borrow the owning backend's event pool. Keep each GPU interval disjoint,
//! including across the five launches of the fused-attention path. A cuBLASLt
//! interval covers a projection call (output allocation and selection included).
use crate::profile::{Interval, Profile};
use anyhow::Result;
use cudarc::driver::{CudaSlice, CudaStream};
use std::{rc::Rc, sync::Arc};

/// Only the production pipeline shares the engine's report. The independent
/// operator probe has its own event methodology and leaves this disabled.
#[derive(Clone, Default)]
pub(super) struct Capture(pub(super) Option<Rc<Profile>>);

impl Capture {
    #[inline]
    pub(super) fn stage(&self, name: &'static str) {
        if let Some(p) = &self.0 {
            p.report.label(name);
        }
    }

    #[inline]
    pub(super) fn begin<'a>(
        &'a self,
        stream: &'a CudaStream,
        name: &'static str,
    ) -> Result<Option<Box<Interval<'a>>>> {
        self.0
            .as_ref()
            .map(|p| p.begin(stream, name, None, 0))
            .transpose()
    }

    #[inline]
    pub(super) fn copy<'a>(
        &'a self,
        stream: &'a CudaStream,
        name: &'static str,
        bytes: usize,
    ) -> Result<Option<Box<Interval<'a>>>> {
        self.0
            .as_ref()
            .map(|p| p.begin(stream, name, None, bytes as u64))
            .transpose()
    }

    pub(super) fn upload<T: cudarc::driver::DeviceRepr>(
        &self,
        stream: &Arc<CudaStream>,
        name: &'static str,
        values: &[T],
    ) -> Result<CudaSlice<T>> {
        let _event = self.copy(stream, name, size_of_val(values))?;
        Ok(stream.clone_htod(values)?)
    }

    pub(super) fn download(
        &self,
        stream: &Arc<CudaStream>,
        name: &'static str,
        values: &CudaSlice<u16>,
    ) -> Result<Vec<u16>> {
        let _event = self.copy(stream, name, values.num_bytes())?;
        Ok(stream.clone_dtoh(values)?)
    }
}
