//! Serial command recorder. A fence guards command/descriptor-pool recycling.
//! Storage reuse is safe within a batch: every command is ordered after the
//! previous compute/transfer writes, including reads before a later overwrite.
use super::memory::{Device, Storage};
use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use std::{collections::HashMap, io::Cursor, rc::Rc};

pub(crate) const SETS: u32 = 256;
const SLOTS: u32 = 4;
pub(crate) const PUSH_WORDS: usize = 8;

pub(crate) enum CopyKind {
    Upload,
    Download,
    Concat,
}

pub(crate) struct Queue {
    device: Rc<Device>,
    handle: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    sets: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    pipelines: HashMap<&'static str, vk::Pipeline>,
    retained: Vec<Rc<Storage>>,
    commands: u32,
    staged: u64,
    outputs: u64,
    failed: bool,
    queries: Option<super::profile::Queries>,
}

impl Queue {
    pub fn new(device: Rc<Device>) -> Result<Self> {
        let mut queue = Self {
            device,
            handle: vk::Queue::null(),
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            sets: vk::DescriptorPool::null(),
            layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            cache: vk::PipelineCache::null(),
            pipelines: HashMap::new(),
            retained: Vec::new(),
            commands: 0,
            staged: 0,
            outputs: 0,
            failed: false,
            queries: None,
        };
        let dev = &queue.device.vk;
        let family = queue.device.family;
        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let stage = vk::ShaderStageFlags::COMPUTE;
        let bindings = (0..SLOTS)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(stage)
            })
            .collect::<Vec<_>>();
        let push = [vk::PushConstantRange::default()
            .stage_flags(stage)
            .size(PUSH_WORDS as u32 * 4)];
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(ty)
            .descriptor_count(SETS * SLOTS)];
        // SAFETY: a compute-capable queue was created at (family,0). The
        // descriptors and push range match the shared SPIR-V binding layout.
        // All handles are initialized to null for Drop on partial construction.
        unsafe {
            queue.handle = dev.get_device_queue(family, 0);
            queue.pool = dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )?;
            queue.cmd = dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(queue.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            queue.fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
            queue.sets = dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(SETS)
                    .pool_sizes(&pool_sizes),
                None,
            )?;
            queue.layout = dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            queue.pipeline_layout = dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[queue.layout])
                    .push_constant_ranges(&push),
                None,
            )?;
            queue.cache =
                dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)?;
        }
        queue.queries = super::profile::Queries::new(&queue.device)?;
        Ok(queue)
    }

    fn pipeline(&mut self, name: &'static str, spirv: &[u8]) -> Result<vk::Pipeline> {
        if let Some(&p) = self.pipelines.get(name) {
            return Ok(p);
        }
        let code = ash::util::read_spv(&mut Cursor::new(spirv))?;
        let _timer = self
            .device
            .profile
            .as_ref()
            .map(|p| p.host("pipeline.create"));
        let dev = &self.device.vk;
        // SAFETY: only the build-time SPIR-V with a matching pipeline layout
        // and "main" entry is supplied, and temporary modules outlive creation.
        unsafe {
            let module =
                dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .module(module)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.pipeline_layout);
            let result = dev.create_compute_pipelines(self.cache, &[info], None);
            dev.destroy_shader_module(module, None);
            match result {
                Ok(p) => {
                    self.pipelines.insert(name, p[0]);
                    Ok(p[0])
                }
                Err((pipelines, e)) => {
                    for pipeline in pipelines {
                        dev.destroy_pipeline(pipeline, None);
                    }
                    Err(e).with_context(|| format!("creating Vulkan pipeline {name}"))
                }
            }
        }
    }

    /// Called before each command. All host uploads use coherent memory and
    /// are visible at queue submit. Fence completion protects host readback.
    fn begin(&mut self) -> Result<()> {
        ensure!(
            !self.failed,
            "Vulkan queue unavailable after a submit/reset failure"
        );
        // Bound allocations retained by the active command buffer. At VAE
        // resolutions a single scratch tile can be hundreds of MiB.
        if self.commands >= SETS || self.staged >= 128 << 20 || self.outputs >= 768 << 20 {
            self.flush()?
        }
        let dev = &self.device.vk;
        // SAFETY: exactly one recorder and no pending submissions at this point.
        unsafe {
            if self.commands == 0 {
                dev.begin_command_buffer(
                    self.cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                if let Some(queries) = &self.queries {
                    queries.begin(self.cmd);
                }
            }
            let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
            let writes = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
            let reads = vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ;
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(writes)
                .dst_access_mask(reads | writes);
            dev.cmd_pipeline_barrier(
                self.cmd,
                stages,
                stages,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        self.commands += 1;
        Ok(())
    }

    pub fn copy(
        &mut self,
        src: &Rc<Storage>,
        dst: &Rc<Storage>,
        offset: u64,
        size: u64,
        kind: CopyKind,
    ) -> Result<()> {
        ensure!(
            size > 0
                && size <= src.size
                && offset.checked_add(size).is_some_and(|e| e <= dst.size)
                && src.buffer != dst.buffer,
            "invalid Vulkan copy"
        );
        self.begin()?;
        let host = !matches!(kind, CopyKind::Concat);
        let _timer = self.device.profile.as_ref().map(|p| p.host("copy.record"));
        if host {
            self.staged += size;
        }
        self.retained.extend([src.clone(), dst.clone()]);
        let copy = vk::BufferCopy::default().dst_offset(offset).size(size);
        // SAFETY: source and destination are disjoint allocations on this device.
        // Both are held alive until this command buffer's fence signals.
        unsafe {
            let dev = &self.device.vk;
            dev.cmd_copy_buffer(self.cmd, src.buffer, dst.buffer, &[copy]);
            if host {
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                dev.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
        }
        if let (Some(p), Some(q)) = (&self.device.profile, &mut self.queries) {
            let name = match kind {
                CopyKind::Upload => "upload",
                CopyKind::Download => "download",
                CopyKind::Concat => "concat",
            };
            p.count("barriers", 1 + u64::from(host));
            p.count("copies", 1);
            q.end(self.cmd, p.sample(name, None, size));
        }
        Ok(())
    }

    pub fn dispatch(
        &mut self,
        name: &'static str,
        code: &'static [u8],
        buffers: &[&Rc<Storage>],
        push: &[u32; PUSH_WORDS],
        grid: [u32; 3],
        op: Option<anima_tensor::Op>,
    ) -> Result<()> {
        let limits = self.device.limits.max_compute_work_group_count;
        ensure!(
            grid.iter().zip(limits).all(|(&n, l)| n > 0 && n <= l),
            "Vulkan grid {grid:?} exceeds {limits:?}"
        );
        ensure!(!buffers.is_empty() && buffers.len() <= SLOTS as usize);
        let pipeline = self.pipeline(name, code)?;
        self.begin()?;
        self.outputs += buffers[0].size;
        let _timer = self
            .device
            .profile
            .as_ref()
            .map(|p| p.host("dispatch.record"));
        let dev = &self.device.vk;
        // SAFETY: one unique descriptor set per dispatch. All buffers have
        // checked ranges and stay resident through fence completion. Unused
        // slots are bound to the output and never read by the chosen shader.
        unsafe {
            let set = dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.sets)
                    .set_layouts(&[self.layout]),
            )?[0];
            self.retained.extend(buffers.iter().map(|b| Rc::clone(b)));
            let descriptors: [_; SLOTS as usize] = std::array::from_fn(|i| {
                let b = buffers.get(i).unwrap_or(&buffers[0]);
                vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .range(b.size)
            });
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&descriptors);
            dev.update_descriptor_sets(&[write], &[]);
            dev.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            dev.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[set],
                &[],
            );
            dev.cmd_push_constants(
                self.cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::cast_slice(push),
            );
            dev.cmd_dispatch(self.cmd, grid[0], grid[1], grid[2]);
        }
        if let (Some(p), Some(q)) = (&self.device.profile, &mut self.queries) {
            p.count("dispatches", 1);
            p.count("barriers", 1);
            q.end(self.cmd, p.sample(name, op, 0));
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        if self.failed {
            bail!("Vulkan submission previously failed")
        }
        if self.commands == 0 {
            return Ok(());
        }
        let dev = &self.device.vk;
        self.failed = true;
        // SAFETY: one in-flight command buffer and fence, only reset after wait.
        // On failure the queue is poisoned and Drop waits before releasing it.
        unsafe {
            dev.end_command_buffer(self.cmd)?;
            let submit = self.device.profile.as_ref().map(|p| p.host("queue.submit"));
            dev.queue_submit(
                self.handle,
                &[vk::SubmitInfo::default().command_buffers(&[self.cmd])],
                self.fence,
            )?;
            drop(submit);
            let wait = self.device.profile.as_ref().map(|p| p.host("fence.wait"));
            dev.wait_for_fences(&[self.fence], true, u64::MAX)?;
            drop(wait);
            if let Some(q) = &mut self.queries {
                q.collect()?;
            }
            dev.reset_fences(&[self.fence])?;
            dev.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
            dev.reset_descriptor_pool(self.sets, vk::DescriptorPoolResetFlags::empty())?;
        }
        self.failed = false;
        self.commands = 0;
        self.staged = 0;
        self.outputs = 0;
        self.retained.clear();
        Ok(())
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        let dev = &self.device.vk;
        // SAFETY: wait for outstanding work before destroying the pool,
        // descriptors, and pipeline state. Recorded but unsubmitted work can
        // be discarded because no other queue consumes this backend's buffers.
        unsafe {
            let _ = dev.device_wait_idle();
            dev.destroy_command_pool(self.pool, None);
            dev.destroy_descriptor_pool(self.sets, None);
            for p in self.pipelines.values() {
                dev.destroy_pipeline(*p, None);
            }
            dev.destroy_pipeline_cache(self.cache, None);
            dev.destroy_pipeline_layout(self.pipeline_layout, None);
            dev.destroy_descriptor_set_layout(self.layout, None);
            dev.destroy_fence(self.fence, None);
        }
    }
}
