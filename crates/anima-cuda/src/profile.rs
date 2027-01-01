//! Optional CUDA event pairs on the engine stream. Events are recycled only
//! after readback. The bound also keeps very long runs from exhausting handles.
use super::{Cuda, Op};
use anima_tensor::profile::{HostTimer, Report, Sample};
use anyhow::Result;
use cudarc::driver::{CudaContext, CudaEvent, CudaStream, sys::CUevent_flags};
use std::cell::RefCell;

const LIMIT: usize = 4096;
type Pair = (CudaEvent, CudaEvent);

#[derive(Default)]
struct Events {
    pending: Vec<(Sample, Pair)>,
    free: Vec<Pair>,
}

pub(super) struct Profile {
    pub report: Report,
    events: RefCell<Events>,
}

impl Profile {
    pub fn open(context: &CudaContext) -> Result<Option<Box<Self>>> {
        Ok(Report::open("cuda", || Ok(context.name()?))?.map(|report| {
            Box::new(Self {
                report,
                events: Default::default(),
            })
        }))
    }

    pub fn collect(&self) -> Result<()> {
        let mut events = self.events.borrow_mut();
        if events.pending.is_empty() {
            return Ok(());
        }
        let _timer = self.report.host("events.collect");
        // Waiting for the last marker also completes all earlier markers.
        events.pending.last().unwrap().1.1.synchronize()?;
        while let Some((sample, pair)) = events.pending.pop() {
            self.report.gpu(sample, pair.0.elapsed_ms(&pair.1)?.into());
            events.free.push(pair);
        }
        Ok(())
    }

    pub(super) fn begin<'a>(
        &'a self,
        stream: &'a CudaStream,
        name: &'static str,
        op: Option<Op>,
        bytes: u64,
    ) -> Result<Box<Interval<'a>>> {
        if self.events.borrow().pending.len() >= LIMIT {
            self.collect()?;
        }
        let pair = if let Some(pair) = self.events.borrow_mut().free.pop() {
            pair
        } else {
            let create = || {
                stream
                    .context()
                    .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            };
            (create()?, create()?)
        };
        let host = if bytes > 0 {
            self.report.count("copies", 1);
            "copy"
        } else if name.starts_with("cublas") {
            self.report.count("blas_calls", 1);
            "blas.enqueue"
        } else {
            self.report.count("kernel_launches", 1);
            "kernel.enqueue"
        };
        let sample = self.report.sample(name, op, bytes);
        pair.0.record(stream)?;
        Ok(Box::new(Interval {
            stream,
            profile: self,
            pending: Some((sample, pair)),
            _timer: self.report.host(host),
        }))
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        if let Err(e) = self.collect() {
            self.report.error(format!("collecting CUDA events: {e:#}"));
        }
    }
}

pub(super) struct Interval<'a> {
    stream: &'a CudaStream,
    profile: &'a Profile,
    pending: Option<(Sample, Pair)>,
    _timer: HostTimer<'a>,
}

impl Drop for Interval<'_> {
    fn drop(&mut self) {
        let (sample, pair) = self.pending.take().unwrap();
        match pair.1.record(self.stream) {
            Ok(()) => self
                .profile
                .events
                .borrow_mut()
                .pending
                .push((sample, pair)),
            Err(e) => self
                .profile
                .report
                .error(format!("recording CUDA event: {e}")),
        }
    }
}

impl Cuda {
    #[inline]
    pub(super) fn measure(
        &self,
        name: &'static str,
        op: Option<Op>,
        bytes: u64,
    ) -> Result<Option<Box<Interval<'_>>>> {
        self.profile
            .as_ref()
            .map(|p| p.begin(&self.stream, name, op, bytes))
            .transpose()
    }
}
