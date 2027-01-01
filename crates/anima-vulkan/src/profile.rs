//! Adjacent bottom-of-pipe timestamps measure command intervals, including
//! barriers. Vulkan 1.1 uses vkCmdWriteTimestamp, without requiring sync2.
use super::{memory::Device, queue::SETS};
use anima_tensor::profile::Sample;
use anyhow::{Result, ensure};
use ash::vk;
use std::rc::Rc;

const CAPACITY: u32 = SETS + 1;

pub(crate) struct Queries {
    device: Rc<Device>,
    pool: vk::QueryPool,
    bits: u32,
    samples: Vec<Sample>,
}

fn ticks(start: u64, end: u64, bits: u32) -> u64 {
    end.wrapping_sub(start) & (u64::MAX >> (64 - bits))
}

impl Queries {
    pub fn new(device: &Rc<Device>) -> Result<Option<Self>> {
        let Some(report) = &device.profile else {
            return Ok(None);
        };
        let bits = device.timestamp_bits();
        ensure!(
            (1..=64).contains(&bits) && device.limits.timestamp_period > 0.,
            "ANIMA_PROFILE requires Vulkan compute queue timestamps"
        );
        report.count("timestamp_valid_bits", bits.into());
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(CAPACITY);
        // SAFETY: timestamps are supported by this family. The owning queue
        // retains the pool and device until after its final fence/idle wait.
        let pool = unsafe { device.vk.create_query_pool(&info, None)? };
        Ok(Some(Self {
            device: device.clone(),
            pool,
            bits,
            samples: Vec::with_capacity(SETS as usize),
        }))
    }

    pub fn begin(&self, cmd: vk::CommandBuffer) {
        debug_assert!(self.samples.is_empty());
        // SAFETY: called once inside a fresh recording on the owning queue.
        // No pending submissions still use this pool. Index 0 is the origin.
        unsafe {
            self.device
                .vk
                .cmd_reset_query_pool(cmd, self.pool, 0, CAPACITY);
            self.device.vk.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                0,
            );
        }
    }

    pub fn end(&mut self, cmd: vk::CommandBuffer, sample: Sample) {
        assert!(self.samples.len() < SETS as usize);
        self.samples.push(sample);
        // SAFETY: one write per completed command into previously reset
        // indices 1..=SETS. The single recorder retains exclusive access.
        unsafe {
            self.device.vk.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                self.samples.len() as u32,
            );
        }
    }

    pub fn collect(&mut self) -> Result<()> {
        let count = self.samples.len() + 1;
        let mut times = [0u64; CAPACITY as usize];
        // SAFETY: the queue fence has signalled. All queried slots were
        // written this submission. The ash slice is aligned and holds one
        // complete u64 per query. No reset is recorded until readback ends.
        unsafe {
            self.device.vk.get_query_pool_results(
                self.pool,
                0,
                &mut times[..count],
                vk::QueryResultFlags::TYPE_64,
            )?;
        }
        let report = self.device.profile.as_ref().unwrap();
        let period_ms = f64::from(self.device.limits.timestamp_period) / 1e6;
        for (sample, pair) in self.samples.drain(..).zip(times[..count].windows(2)) {
            report.gpu(
                sample,
                ticks(pair[0], pair[1], self.bits) as f64 * period_ms,
            );
        }
        Ok(())
    }
}

impl Drop for Queries {
    fn drop(&mut self) {
        if !self.samples.is_empty() {
            self.device.profile.as_ref().unwrap().error(format!(
                "{} Vulkan intervals not collected",
                self.samples.len()
            ));
        }
        // SAFETY: the owner waits for device idle and destroys the command
        // pool before dropping us. Our Rc still owns the logical device.
        unsafe { self.device.vk.destroy_query_pool(self.pool, None) };
    }
}

#[test]
fn timestamp_wrap_and_unused_high_bits() {
    assert_eq!(ticks(u64::MAX - 3, 3, 64), 7);
    assert_eq!(ticks((1 << 36) - 5, 4, 36), 9);
    assert_eq!(ticks(15 | (5 << 40), 22 | (1 << 41), 36), 7);
}
