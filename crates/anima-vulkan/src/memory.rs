//! Buffer lifetime rules. No queue, allocation, or ash handle crosses threads.
//! A lease may return to the pool while the buffer is still recorded. All uses
//! run on one ordered queue, and a recording owns the storage until its fence.
//! Staging buffers never enter the reusable device pool.

use anyhow::{Context as _, Result, ensure};
use ash::{Entry, vk};
use gpu_allocator::{
    MemoryLocation,
    vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc},
};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    rc::Rc,
};

struct Instance {
    vk: ash::Instance,
    _entry: Entry,
}

impl Instance {
    fn supports_matrix(&self, gpu: vk::PhysicalDevice) -> Result<(bool, bool, bool)> {
        use vk::ComponentTypeKHR as Component;
        let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut half = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        let mut model = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut matrix)
            .push_next(&mut half)
            .push_next(&mut model);
        let mut stages = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut stages);
        // SAFETY: called only after extension enumeration on the current
        // instance. All extension feature/property destinations stay alive.
        let ext = ash::khr::cooperative_matrix::Instance::new(&self._entry, &self.vk);
        let shapes = unsafe {
            self.vk.get_physical_device_features2(gpu, &mut features);
            self.vk.get_physical_device_properties2(gpu, &mut props);
            ext.get_physical_device_cooperative_matrix_properties(gpu)?
        };
        if std::env::var_os("ANIMA_VULKAN_MATRIX_INFO").is_some_and(|x| x == "1") {
            for shape in &shapes {
                eprintln!(
                    "Vulkan cooperative matrix {:?} {}x{}x{} {:?} x {:?} + {:?} -> {:?} saturating={}",
                    shape.scope,
                    shape.m_size,
                    shape.n_size,
                    shape.k_size,
                    shape.a_type,
                    shape.b_type,
                    shape.c_type,
                    shape.result_type,
                    shape.saturating_accumulation
                );
            }
        }
        let enabled = matrix.cooperative_matrix == vk::TRUE
            && half.shader_float16 == vk::TRUE
            && model.vulkan_memory_model == vk::TRUE
            && stages
                .cooperative_matrix_supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE);
        let has = |dimensions, accumulator| {
            enabled
                && shapes.iter().any(|shape| {
                    shape.scope == vk::ScopeKHR::SUBGROUP
                        && (shape.m_size, shape.n_size, shape.k_size) == dimensions
                        && shape.a_type == Component::FLOAT16
                        && shape.b_type == Component::FLOAT16
                        && shape.c_type == accumulator
                        && shape.result_type == accumulator
                        && shape.saturating_accumulation == vk::FALSE
                })
        };
        Ok((
            has((16, 16, 16), Component::FLOAT32),
            has((16, 8, 8), Component::FLOAT32),
            has((16, 16, 16), Component::FLOAT16),
        ))
    }

    fn new() -> Result<Self> {
        let info = vk::ApplicationInfo::default()
            .application_name(c"AnimaRust")
            .api_version(vk::API_VERSION_1_1);
        // SAFETY: the loader remains live through instance and device destruction.
        unsafe {
            let entry = Entry::load().context("loading Vulkan 1.1 driver")?;
            let vk = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&info),
                None,
            )?;
            Ok(Self { vk, _entry: entry })
        }
    }

    fn gpus(&self) -> Result<Vec<(vk::PhysicalDevice, vk::PhysicalDeviceProperties, u32)>> {
        let mut result = Vec::new();
        // SAFETY: queries only use handles enumerated by this live instance.
        unsafe {
            for gpu in self.vk.enumerate_physical_devices()? {
                let props = self.vk.get_physical_device_properties(gpu);
                if props.device_type == vk::PhysicalDeviceType::CPU
                    || props.api_version < vk::API_VERSION_1_1
                {
                    continue;
                }
                if let Some(family) = self
                    .vk
                    .get_physical_device_queue_family_properties(gpu)
                    .iter()
                    .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                {
                    result.push((gpu, props, family as u32));
                }
            }
        }
        result.sort_by_key(|(_, p, _)| p.device_type != vk::PhysicalDeviceType::DISCRETE_GPU);
        Ok(result)
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: this is the last owner, after all child devices are gone.
        unsafe { self.vk.destroy_instance(None) }
    }
}

pub fn devices() -> Result<Vec<String>> {
    Instance::new()?
        .gpus()?
        .into_iter()
        .map(|(_, p, _)| Ok(p.device_name_as_c_str()?.to_string_lossy().into_owned()))
        .collect()
}

// Request-level hints cannot override vendor, compute path or the two
// kernel switches. gemm128 already excludes Precise and portable devices.
fn allow_large_epilogues(
    request: bool,
    pci: (u32, u32),
    gemm128: bool,
    round: bool,
    gelu: bool,
) -> bool {
    request && pci == (0x10de, 0x2702) && gemm128 && (round || gelu)
}

#[test]
fn large_epilogues_require_explicit_measured_device_and_kernel_support() {
    let target = (0x10de, 0x2702);
    assert!(!allow_large_epilogues(false, target, true, true, true));
    assert!(!allow_large_epilogues(true, target, false, true, true));
    assert!(!allow_large_epilogues(true, target, true, false, false));
    assert!(!allow_large_epilogues(
        true,
        (0x1002, 0x2702),
        true,
        true,
        true
    ));
    assert!(!allow_large_epilogues(
        true,
        (0x10de, 0x1e07),
        true,
        true,
        true
    ));
    assert!(allow_large_epilogues(true, target, true, true, true));
    assert!(allow_large_epilogues(true, target, true, true, false));
    assert!(allow_large_epilogues(true, target, true, false, true));
}

pub(crate) struct Device {
    pub profile: Option<Box<anima_tensor::profile::Report>>,
    pub vk: ash::Device,
    pub family: u32,
    pub limits: vk::PhysicalDeviceLimits,
    pub subgroup32: bool,
    pub wide_subgroup32: bool,
    pub cooperative: bool,
    pub gemm128: bool,
    pub mod2: bool,
    pub round_gemm: bool,
    pub fused_gelu: bool,
    pub large_epilogues: bool,
    pub shuffle: bool,
    pub stream_attention: bool,
    pub sdpa64: bool,
    pub text_sdpa: bool,
    pub aligned: bool,
    pub name: String,
    physical: vk::PhysicalDevice,
    memory_budget: bool,
    alloc: RefCell<Option<Allocator>>,
    pub current: Cell<u64>,
    pub peak: Cell<u64>,
    _instance: Instance,
}

impl Device {
    pub fn open(index: usize, requested: Option<bool>) -> Result<Rc<Self>> {
        let instance = Instance::new()?;
        let (gpu, props, family) = instance
            .gpus()?
            .get(index)
            .copied()
            .with_context(|| format!("no Vulkan compute GPU at index {index}"))?;
        ensure!(
            props.limits.max_compute_work_group_invocations >= 256
                && props.limits.max_compute_work_group_size[0] >= 256,
            "Vulkan GPU needs a 256-invocation compute workgroup"
        );
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        // SAFETY: extension and core-feature queries use a live device handle.
        let (extensions, supported) = unsafe {
            (
                instance.vk.enumerate_device_extension_properties(gpu)?,
                instance.vk.get_physical_device_features(gpu),
            )
        };
        let has = |name| {
            extensions
                .iter()
                .any(|ext| ext.extension_name_as_c_str().ok() == Some(name))
        };
        let memory_budget = has(ash::ext::memory_budget::NAME);
        let mut enabled = Vec::new();
        if memory_budget {
            enabled.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        let features = vk::PhysicalDeviceFeatures::default()
            .robust_buffer_access(supported.robust_buffer_access == vk::TRUE);
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
        // SAFETY: query is a Vulkan 1.1 core command and gpu is live.
        unsafe {
            instance
                .vk
                .get_physical_device_properties2(gpu, &mut properties);
        }
        let subgroup32 = subgroup.subgroup_size == 32
            && subgroup
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
            && subgroup
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::ARITHMETIC);
        let matrix_extensions = [
            ash::khr::cooperative_matrix::NAME,
            ash::khr::shader_float16_int8::NAME,
            ash::khr::vulkan_memory_model::NAME,
        ];
        let portable = std::env::var_os("ANIMA_VULKAN_PORTABLE").is_some_and(|v| v == "1");
        let (cooperative, matrix_8, half_store) = if !portable
            && (props.vendor_id == 0x10de || cfg!(feature = "cooperative-matrix"))
            && subgroup32
            && matrix_extensions.iter().all(|&name| has(name))
        {
            instance.supports_matrix(gpu)?
        } else {
            (false, false, false)
        };
        let shuffle = cooperative
            && subgroup
                .supported_operations
                .contains(vk::SubgroupFeatureFlags::SHUFFLE);
        let available =
            shuffle && matrix_8 && props.limits.max_compute_shared_memory_size >= 20 * 1024;
        let precise = requested.unwrap_or(available);
        // 256 threads are checked on entry. Cooperative implies a 32-lane
        // subgroup and 16x16x16 FP16/FP32 support. Each operand reserves
        // 128 rows of five padded uvec4 elements.
        let gemm128 = cooperative
            && !precise
            && props.limits.max_compute_shared_memory_size >= 2 * 128 * 5 * 16
            && props.vendor_id == 0x10de
            && std::env::var_os("ANIMA_VULKAN_GEMM128").is_none_or(|v| v != "0");
        // Use the existing NVIDIA mixed path gate. One 32-lane subgroup
        // needs 8,640 shared bytes and the same FP16 x FP16 -> FP32 MMA.
        // SM89 RTX 4080 SUPER is the only measured default. A request
        // cannot bypass cooperative capability checks or Precise mode.
        let request_mod2 = std::env::var_os("ANIMA_VK_MOD2");
        let mod2 = gemm128
            && request_mod2
                .as_ref()
                .map_or(props.device_id == 0x2702, |v| v == "1");
        if request_mod2.is_some_and(|v| v == "1") {
            eprintln!("Vulkan ANIMA_VK_MOD2=1: enabled={mod2}, gemm128={gemm128}");
        }
        // This variant rounds the accumulator in registers and stores
        // widened FP32 values. It needs no FP16 accumulator store support.
        // The measured default is specific to RTX 4080 SUPER. Other
        // supported NVIDIA devices retain a capability-checked opt-in.
        let request_round = std::env::var_os("ANIMA_VK_ROUND_GEMM");
        let round_gemm = gemm128
            && request_round
                .as_ref()
                .map_or(props.device_id == 0x2702, |v| v == "1");
        if request_round.is_some_and(|v| v == "1") {
            eprintln!("Vulkan ANIMA_VK_ROUND_GEMM=1: enabled={round_gemm}, gemm128={gemm128}");
        }
        // GELU converts the final FP32 fragment into a 16x16 FP16
        // accumulator for storage. The MMA instructions still use FP32.
        // Default only on the measured RTX 4080 SUPER. Other NVIDIA
        // devices can opt into the same capability-checked path.
        let request_gelu = std::env::var_os("ANIMA_VK_FUSED_GELU");
        let fused_gelu = gemm128
            && half_store
            && request_gelu
                .as_ref()
                .map_or(props.device_id == 0x2702, |v| v == "1");
        // The extension only admits complete DiT tiles from the tested GPU.
        // Retain the individual switches, including the FP16 store guard.
        let request_large = std::env::var_os("ANIMA_VK_LARGE_EPILOGUES").is_some_and(|v| v == "1");
        let large_epilogues = allow_large_epilogues(
            request_large,
            (props.vendor_id, props.device_id),
            gemm128,
            round_gemm,
            fused_gelu,
        );
        if request_large {
            eprintln!(
                "Vulkan ANIMA_VK_LARGE_EPILOGUES=1: M=2304/4096/4608/8192 round128={} gelu128={}",
                large_epilogues && round_gemm,
                large_epilogues && fused_gelu
            );
        }
        if request_gelu.is_some_and(|v| v == "1") {
            eprintln!(
                "Vulkan ANIMA_VK_FUSED_GELU=1: enabled={fused_gelu}, gemm128={gemm128}, FP16 fragment store={half_store}"
            );
        }
        ensure!(
            !precise || available,
            "precise Vulkan mode requires 32-lane subgroups with shuffle, 16x16x16 and 16x8x8 FP16 cooperative matrices with FP32 accumulators, and 20 KiB shared memory"
        );
        let mut matrix =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut half = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
        let mut model =
            vk::PhysicalDeviceVulkanMemoryModelFeatures::default().vulkan_memory_model(true);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_features(&features);
        if cooperative {
            enabled.extend(matrix_extensions.iter().map(|name| name.as_ptr()));
            info = info
                .push_next(&mut matrix)
                .push_next(&mut half)
                .push_next(&mut model);
        }
        info = info.enabled_extension_names(&enabled);
        // SAFETY: gpu and family belong to this instance, queue index zero exists.
        let vk = unsafe { instance.vk.create_device(gpu, &info, None)? };
        let mut dev = Self {
            profile: None,
            vk,
            family,
            limits: props.limits,
            subgroup32,
            // Intel UHD 770 (101.6129) returns incomplete 384-wide rows
            // with the unrolled arithmetic shader. Use workgroup sums there.
            wide_subgroup32: subgroup32 && props.vendor_id != 0x8086,
            cooperative,
            gemm128,
            mod2,
            round_gemm,
            fused_gelu,
            large_epilogues,
            // The zero-stride cooperative broadcast is validated on NVIDIA.
            // Other vendors retain the shared-memory implementation.
            stream_attention: shuffle
                && props.vendor_id == 0x10de
                && std::env::var_os("ANIMA_VULKAN_STREAM").is_none_or(|v| v != "0"),
            // Qwen uses 16x8x8 compensated products and 20,160 shared
            // bytes, including two independent PV scales per row.
            text_sdpa: available
                && std::env::var_os("ANIMA_VULKAN_TEXT_SDPA").is_none_or(|v| v != "0"),
            sdpa64: matrix_8
                && (precise || std::env::var_os("ANIMA_VULKAN_SDPA").is_none_or(|v| v != "0")),
            aligned: precise,
            name: props.device_name_as_c_str()?.to_string_lossy().into_owned(),
            shuffle,
            physical: gpu,
            memory_budget,
            alloc: RefCell::new(None),
            current: Cell::new(0),
            peak: Cell::new(0),
            _instance: instance,
        };
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: dev._instance.vk.clone(),
            device: dev.vk.clone(),
            physical_device: gpu,
            buffer_device_address: false,
            debug_settings: Default::default(),
            allocation_sizes: Default::default(),
        })?;
        dev.alloc.replace(Some(allocator));
        dev.profile = anima_tensor::profile::Report::open("vulkan", || {
            Ok(props.device_name_as_c_str()?.to_string_lossy().into_owned())
        })?
        .map(Box::new);
        Ok(Rc::new(dev))
    }

    pub fn timestamp_bits(&self) -> u32 {
        // SAFETY: the instance, physical device and selected queue family are
        // from the same enumeration and live for this device's full lifetime.
        let families = unsafe {
            self._instance
                .vk
                .get_physical_device_queue_family_properties(self.physical)
        };
        families[self.family as usize].timestamp_valid_bits
    }

    pub fn available(&self) -> Option<u64> {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default();
        if self.memory_budget {
            props = props.push_next(&mut budget);
        }
        // SAFETY: memory-budget queries are chained only if the extension
        // is advertised. Heap indices are taken from the same call.
        unsafe {
            self._instance
                .vk
                .get_physical_device_memory_properties2(self.physical, &mut props);
        }
        let memory = props.memory_properties;
        // Do not add BAR and ordinary device-local heaps: some GPUs report
        // two windows onto the same physical memory.
        let (i, heap) = memory.memory_heaps[..memory.memory_heap_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, h)| h.size)?;
        Some(if self.memory_budget && budget.heap_budget[i] != 0 {
            budget.heap_budget[i]
                .min(heap.size)
                .saturating_sub(budget.heap_usage[i])
        } else {
            heap.size.saturating_sub(self.current.get())
        })
    }

    pub fn allocate(self: &Rc<Self>, size: u64, location: MemoryLocation) -> Result<Storage> {
        let _timer = self.profile.as_ref().map(|p| p.host("buffer.allocate"));
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: vkBuffer and its conforming memory are on the same device.
        // Storage owns all acquired handles even on a partial initialization failure.
        unsafe {
            let buffer = self.vk.create_buffer(&info, None)?;
            let mut storage = Storage {
                dev: self.clone(),
                buffer,
                alloc: None,
                size,
                tracked: 0,
            };
            let requirements = self.vk.get_buffer_memory_requirements(buffer);
            let mut allocator = self.alloc.borrow_mut();
            let allocation = allocator
                .as_mut()
                .unwrap()
                .allocate(&AllocationCreateDesc {
                    name: "AnimaRust",
                    requirements,
                    location,
                    linear: true,
                    allocation_scheme: AllocationScheme::GpuAllocatorManaged,
                })
                .with_context(|| format!("allocating {size} bytes on Vulkan ({location:?})"))?;
            drop(allocator);
            storage.tracked = allocation.size();
            self.current.set(self.current.get() + storage.tracked);
            self.peak.set(self.current.get().max(self.peak.get()));
            let mem = allocation.memory();
            let offset = allocation.offset();
            storage.alloc = Some(allocation);
            self.vk.bind_buffer_memory(buffer, mem, offset)?;
            Ok(storage)
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        self.alloc.get_mut().take();
        // SAFETY: queue, pipeline and buffer owners hold strong references to this device.
        unsafe { self.vk.destroy_device(None) }
    }
}

pub(crate) struct Storage {
    dev: Rc<Device>,
    pub buffer: vk::Buffer,
    pub alloc: Option<Allocation>,
    pub size: u64,
    tracked: u64,
}

impl Drop for Storage {
    fn drop(&mut self) {
        let _timer = self.dev.profile.as_ref().map(|p| p.host("buffer.free"));
        // SAFETY: the queue keeps a strong reference to all recorded storage
        // until completion, and buffer destruction precedes memory reclamation.
        unsafe { self.dev.vk.destroy_buffer(self.buffer, None) }
        if let Some(allocation) = self.alloc.take() {
            let _ = self
                .dev
                .alloc
                .borrow_mut()
                .as_mut()
                .unwrap()
                .free(allocation);
            self.dev.current.set(self.dev.current.get() - self.tracked);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Float,
    Half,
}

#[derive(Clone)]
pub struct Buf(pub(crate) Rc<Lease>);

pub(crate) struct Lease {
    pub data: Rc<Storage>,
    pub len: usize,
    pub kind: Kind,
    pub pool: Rc<Pool>,
}

#[derive(Default)]
pub(crate) struct Pool {
    free: RefCell<HashMap<u64, Vec<Rc<Storage>>>>,
    cached: Cell<u64>,
}

impl Pool {
    pub fn trim(&self) {
        self.free.borrow_mut().clear();
        self.cached.set(0);
    }

    pub fn get(self: &Rc<Self>, dev: &Rc<Device>, len: usize, kind: Kind) -> Result<Buf> {
        self.get_padded(dev, len, kind, len)
    }

    /// A padded GEMM store can write capacity elements. Consumers and readback
    /// only see the logical length, and the pool always accounts for all bytes.
    pub fn get_padded(
        self: &Rc<Self>,
        dev: &Rc<Device>,
        len: usize,
        kind: Kind,
        capacity: usize,
    ) -> Result<Buf> {
        ensure!(capacity >= len && len > 0, "invalid logical Vulkan length");
        let width = match kind {
            Kind::Float => 4,
            Kind::Half => 2,
        };
        let size = (capacity as u64)
            .checked_mul(width)
            .context("buffer size overflow")?;
        ensure!(
            size > 0 && size <= (dev.limits.max_storage_buffer_range & !3) as u64,
            "Vulkan storage buffer size {size} outside supported range 1..={}",
            dev.limits.max_storage_buffer_range
        );
        let size = size.next_multiple_of(4);
        let cached = self.free.borrow_mut().get_mut(&size).and_then(Vec::pop);
        let data = if let Some(cached) = cached {
            if let Some(profile) = &dev.profile {
                profile.count("buffer.pool_hits", 1);
            }
            self.cached.set(self.cached.get() - size);
            cached
        } else {
            Rc::new(dev.allocate(size, MemoryLocation::GpuOnly)?)
        };
        Ok(Buf(Rc::new(Lease {
            data,
            len,
            kind,
            pool: self.clone(),
        })))
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let size = self.data.size;
        let retained = self.pool.cached.get() + size;
        if retained <= 512 << 20 {
            self.pool
                .free
                .borrow_mut()
                .entry(size)
                .or_default()
                .push(self.data.clone());
            self.pool.cached.set(retained);
        }
    }
}
