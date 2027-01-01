//! Opt-in diagnostics shared by the native backends. The clocks are independent:
//! stage wall time includes scheduling and waits, host timers may nest, and the
//! GPU values measure queue intervals. Never add the three totals together.
use crate::Op;
use anyhow::{Context, Result};
use serde_json::json;
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Stage {
    image: u64,
    name: &'static str,
}

/// Captured at submission, so batched query readback cannot relabel older work.
pub struct Sample {
    stage: Stage,
    name: &'static str,
    op: Option<Op>,
    transfer_bytes: u64,
}

#[derive(Default)]
struct Total {
    count: u64,
    ms: f64,
    transfer_bytes: u64,
}

#[derive(Default)]
struct Timings(BTreeMap<(Stage, &'static str, String), Total>);

impl Timings {
    fn add(&mut self, sample: Sample, ms: f64) {
        let op = sample.op.map(|op| format!("{op:?}")).unwrap_or_default();
        let total = self.0.entry((sample.stage, sample.name, op)).or_default();
        total.count += 1;
        total.ms += ms;
        total.transfer_bytes += sample.transfer_bytes;
    }

    fn rows(&self) -> Vec<serde_json::Value> {
        self.0
            .iter()
            .map(|((stage, name, op), t)| {
                json!({
                    "image": stage.image, "stage": stage.name, "name": name, "op": op,
                    "count": t.count, "ms": t.ms, "transfer_bytes": t.transfer_bytes
                })
            })
            .collect()
    }
}

pub struct Report {
    file: File,
    backend: &'static str,
    device: String,
    stage: Cell<Stage>,
    since: Cell<Instant>,
    gpu: RefCell<Timings>,
    cpu: RefCell<Timings>,
    wall: RefCell<Timings>,
    counts: RefCell<BTreeMap<&'static str, u64>>,
    errors: RefCell<Vec<String>>,
}

impl Report {
    pub fn open(
        backend: &'static str,
        device: impl FnOnce() -> Result<String>,
    ) -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("ANIMA_PROFILE") else {
            return Ok(None);
        };
        Ok(Some(Self::new(Path::new(&path), backend, device()?)?))
    }

    fn new(path: &Path, backend: &'static str, device: String) -> Result<Self> {
        let file = File::create_new(path)
            .with_context(|| format!("creating new ANIMA_PROFILE file {}", path.display()))?;
        Ok(Self {
            file,
            backend,
            device,
            stage: Cell::new(Stage {
                image: 0,
                name: "init",
            }),
            since: Cell::new(Instant::now()),
            gpu: Default::default(),
            cpu: Default::default(),
            wall: Default::default(),
            counts: Default::default(),
            errors: Default::default(),
        })
    }

    pub fn label(&self, name: &'static str) {
        let now = Instant::now();
        let mut stage = self.stage.get();
        if stage.name != "image.end" {
            self.wall.borrow_mut().add(
                self.sample("wall", None, 0),
                now.duration_since(self.since.get()).as_secs_f64() * 1e3,
            );
        }
        if name == "image.begin" {
            stage.image += 1;
        }
        stage.name = name;
        self.stage.set(stage);
        self.since.set(now);
    }

    pub fn sample(&self, name: &'static str, op: Option<Op>, transfer_bytes: u64) -> Sample {
        Sample {
            stage: self.stage.get(),
            name,
            op,
            transfer_bytes,
        }
    }

    pub fn gpu(&self, sample: Sample, ms: f64) {
        self.gpu.borrow_mut().add(sample, ms);
    }

    pub fn host(&self, name: &'static str) -> HostTimer<'_> {
        HostTimer {
            report: self,
            sample: self.sample(name, None, 0),
            start: Instant::now(),
        }
    }

    pub fn count(&self, name: &'static str, amount: u64) {
        *self.counts.borrow_mut().entry(name).or_default() += amount;
    }

    pub fn error(&self, message: String) {
        self.errors.borrow_mut().push(message);
    }

    fn save(&mut self) -> Result<()> {
        let mut file = BufWriter::new(&self.file);
        serde_json::to_writer(
            &mut file,
            &json!({
                "version": 1, "backend": self.backend, "device": self.device,
                "gpu": self.gpu.get_mut().rows(), "host": self.cpu.get_mut().rows(),
                "stage_wall": self.wall.get_mut().rows(), "counts": self.counts.get_mut(),
                "errors": self.errors.get_mut()
            }),
        )?;
        file.flush()?;
        Ok(())
    }
}

impl Drop for Report {
    fn drop(&mut self) {
        self.label("image.end");
        if let Err(e) = self.save() {
            eprintln!("failed writing ANIMA_PROFILE: {e:#}");
        }
    }
}

#[must_use]
pub struct HostTimer<'a> {
    report: &'a Report,
    sample: Sample,
    start: Instant,
}

impl Drop for HostTimer<'_> {
    fn drop(&mut self) {
        let ms = self.start.elapsed().as_secs_f64() * 1e3;
        self.report
            .cpu
            .borrow_mut()
            .add(Sample { ..self.sample }, ms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_queries_preserve_stage_and_never_replace_previous_reports() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "anima-profile-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        {
            let report = Report::new(&path, "test", "escaped \"device\"".into())?;
            report.label("image.begin");
            report.label("dit.self");
            let sample = report.sample("shader", Some(Op::Gelu), 0);
            report.label("dit.cross");
            report.gpu(sample, 1.5);
            for _ in 0..2 {
                report.gpu(report.sample("upload", None, 256), 0.5);
            }
            report.label("image.end");
            report.label("image.begin");
            report.gpu(report.sample("upload", None, 64), 0.25);
            report.count("commands", 4);
        }
        assert!(Report::new(&path, "test", "".into()).is_err());
        let data: serde_json::Value = serde_json::from_reader(File::open(&path)?)?;
        std::fs::remove_file(path)?;
        let rows = data["gpu"].as_array().unwrap();
        assert_eq!(data["counts"]["commands"], 4);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0]["transfer_bytes"], 512);
        assert_eq!(rows[0]["count"], 2);
        assert_eq!(rows[0]["ms"], 1.0);
        assert_eq!(rows[1]["stage"], "dit.self");
        assert_eq!(rows[1]["op"], "Gelu");
        assert_eq!(rows[2]["image"], 2);
        Ok(())
    }
}
