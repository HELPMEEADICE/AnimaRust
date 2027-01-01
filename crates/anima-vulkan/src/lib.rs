//! Vulkan compute backend. All model operations execute as SPIR-V kernels.
mod legacy;
mod memory;
mod ops;
mod profile;
mod queue;
mod text_reduction;
use anyhow::{Context, Result, ensure};
use gpu_allocator::MemoryLocation;
pub use legacy::LegacyAlignment;
pub use memory::{Buf, devices};
use memory::{Device, Kind, Pool};
use queue::Queue;
use std::{cell::RefCell, rc::Rc};

/// One Vulkan device with a single ordered compute and transfer queue.
pub struct Vulkan {
    device: Rc<Device>,
    legacy: LegacyAlignment,
    pool: Rc<Pool>,
    queue: RefCell<Queue>,
    large_rows: std::cell::Cell<Option<usize>>,
    large_dispatches: std::cell::Cell<anima_tensor::VulkanLargeEpilogues>,
}

impl Vulkan {
    /// Whether FP16 cooperative matrix kernels are active for complete GEMM tiles.
    pub fn cooperative_matrix(&self) -> bool {
        self.device.cooperative
    }

    /// Whether compensated attention is enabled by the normal device plan.
    /// Excludes shape-specific legacy experiments.
    pub fn compensated_attention(&self, dim: usize) -> bool {
        self.device.shuffle
            && match dim {
                64 => self.device.sdpa64,
                128 => {
                    self.device.aligned
                        && self.device.limits.max_compute_shared_memory_size >= 20 * 1024
                }
                _ => false,
            }
    }

    pub fn new(index: usize) -> Result<Self> {
        Self::with_precision(
            index,
            std::env::var_os("ANIMA_VULKAN_SDPA").is_some_and(|v| v == "1"),
        )
    }

    /// Select the DiT compensated attention and reference GEMM reductions.
    /// An explicit precision request fails on unsupported GPUs.
    pub fn with_precision(index: usize, precise: bool) -> Result<Self> {
        Self::open(index, Some(precise))
    }

    /// Replay a legacy fast trace with selected reference kernels. Never
    /// silently substitute a different experiment on an unsupported device.
    pub fn with_legacy_alignment(index: usize, plan: LegacyAlignment) -> Result<Self> {
        let mut gpu = Self::with_precision(index, false)?;
        let shared = gpu.device.limits.max_compute_shared_memory_size;
        ensure!(
            !(plan.text_gemm || plan.dit_gemm) || gpu.cooperative_matrix(),
            "legacy GEMM alignment requires cooperative matrices"
        );
        ensure!(
            !plan.qwen || (gpu.device.shuffle && shared >= 16 * 1024),
            "legacy Qwen alignment requires 32-lane shuffle and 16 KiB of shared memory"
        );
        ensure!(
            !(plan.adapter || plan.square || plan.rect) || gpu.compensated_attention(64),
            "legacy compensated attention requires enabled 16x8x8 matrix support and 32-lane shuffle"
        );
        ensure!(
            !(plan.square || plan.rect) || shared >= 20 * 1024,
            "legacy sdpa128 requires 20 KiB of shared memory"
        );
        gpu.legacy = plan;
        Ok(gpu)
    }

    /// Prefer compensated attention where hardware permits. Only feature
    /// availability selects the path. Driver and shader failures propagate.
    pub fn prefer_precision(index: usize) -> Result<Self> {
        Self::open(index, None)
    }

    fn open(index: usize, requested: Option<bool>) -> Result<Self> {
        let device = Device::open(index, requested)?;
        let queue = RefCell::new(Queue::new(device.clone())?);
        Ok(Self {
            device,
            legacy: LegacyAlignment::default(),
            queue,
            pool: Rc::default(),
            large_rows: Default::default(),
            large_dispatches: Default::default(),
        })
    }

    fn check(&self, buf: &Buf) -> Result<()> {
        ensure!(
            Rc::ptr_eq(&buf.0.pool, &self.pool),
            "buffer belongs to another Vulkan context"
        );
        Ok(())
    }

    fn stage(&self, data: &[u8], len: usize, kind: Kind) -> Result<Buf> {
        let buf = self.pool.get(&self.device, len, kind)?;
        let size = buf.0.data.size;
        let mut transfer = self.device.allocate(size, MemoryLocation::CpuToGpu)?;
        let mapped = transfer
            .alloc
            .as_mut()
            .unwrap()
            .mapped_slice_mut()
            .context("Vulkan upload memory is not mapped")?;
        mapped[..data.len()].copy_from_slice(data);
        mapped[data.len()..size as usize].fill(0);
        self.queue.borrow_mut().copy(
            &Rc::new(transfer),
            &buf.0.data,
            0,
            size,
            queue::CopyKind::Upload,
        )?;
        Ok(buf)
    }

    fn download(&self, buf: &Buf, len: usize) -> Result<Vec<f32>> {
        self.check(buf)?;
        ensure!(
            buf.0.kind == Kind::Float && len > 0 && len <= buf.0.len,
            "invalid Vulkan read range or type"
        );
        let size = len as u64 * 4;
        let transfer = Rc::new(self.device.allocate(size, MemoryLocation::GpuToCpu)?);
        let mut queue = self.queue.borrow_mut();
        queue.copy(&buf.0.data, &transfer, 0, size, queue::CopyKind::Download)?;
        queue.flush()?;
        let data = transfer
            .alloc
            .as_ref()
            .unwrap()
            .mapped_slice()
            .context("Vulkan readback memory is not mapped")?;
        Ok(bytemuck::try_cast_slice::<_, f32>(&data[..size as usize])
            .map_err(|_| anyhow::anyhow!("unaligned Vulkan readback memory"))?
            .to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs Vulkan GPU"]
    fn transfer_pool() -> Result<()> {
        let names = devices()?;
        ensure!(!names.is_empty());
        for (index, name) in names.iter().enumerate() {
            eprintln!("Vulkan {index} {name}");
            let vk = Vulkan::new(index)?;
            let mut last = None;
            for i in 0..600 {
                let a = [i as f32, -3.5, 42.0];
                last = Some(vk.stage(bytemuck::cast_slice(&a), a.len(), Kind::Float)?);
            }
            let buf = last.unwrap();
            assert_eq!(vk.download(&buf, 3)?, [599., -3.5, 42.]);
            assert!(vk.download(&buf, 4).is_err());
        }
        Ok(())
    }
}
