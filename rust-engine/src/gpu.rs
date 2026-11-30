// Minimal single-queue Vulkan compute wrapper for the engine bins.
// vk-bench keeps its own copy so the benchmark harness is untouched.
#![allow(dead_code)]
use anyhow::{anyhow, Result};
use ash::vk;
use std::ffi::CStr;
use std::sync::atomic::{AtomicU64, Ordering};
pub static ALLOCATED: AtomicU64 = AtomicU64::new(0);
pub static LIVE: AtomicU64 = AtomicU64::new(0);
pub static DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub static BARRIERS: AtomicU64 = AtomicU64::new(0);
pub static BARRIERS_SKIPPED: AtomicU64 = AtomicU64::new(0);
pub static COPIES: AtomicU64 = AtomicU64::new(0);
/// Host->device bytes pushed through upload()/upload_range(). Whole-tensor
/// uploads happen once at setup; a decode token that re-reads a weight from
/// host would show up here, so this is the residency probe.
pub static H2D_BYTES: AtomicU64 = AtomicU64::new(0);
pub static H2D_CALLS: AtomicU64 = AtomicU64::new(0);
/// Device->host bytes pulled through download()/download_range().
pub static D2H_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes copied by a recorded command from a HOST_VISIBLE buffer (PCIe read
/// by the GPU). Distinct from upload(): no CPU-side copy is involved.
pub static H2D_COPY_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes copied by a recorded command into a HOST_VISIBLE buffer.
pub static D2H_COPY_BYTES: AtomicU64 = AtomicU64::new(0);
/// Allocation by memory class. `create_buffer(.., host=false)` demands
/// DEVICE_LOCAL; `host=true` demands HOST_VISIBLE and prefers system RAM.
pub static DEVICE_LOCAL_BYTES: AtomicU64 = AtomicU64::new(0);
pub static HOST_VISIBLE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Dispatch + copy + fill counter. A barrier with no work enqueued since the
/// previous barrier protects nothing, so `barrier()` drops it.
pub static WORK: AtomicU64 = AtomicU64::new(0);
pub static LAST_WORK: AtomicU64 = AtomicU64::new(0);

pub fn h2d() -> (u64, u64) {
    (H2D_BYTES.load(Ordering::Relaxed), H2D_CALLS.load(Ordering::Relaxed))
}

pub fn d2h() -> u64 {
    D2H_BYTES.load(Ordering::Relaxed)
}

pub fn h2d_copy() -> u64 {
    H2D_COPY_BYTES.load(Ordering::Relaxed)
}

pub fn d2h_copy() -> u64 {
    D2H_COPY_BYTES.load(Ordering::Relaxed)
}

pub fn mem_class() -> (u64, u64) {
    (DEVICE_LOCAL_BYTES.load(Ordering::Relaxed), HOST_VISIBLE_BYTES.load(Ordering::Relaxed))
}

#[derive(Clone, Copy)]
pub struct Buf {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    /// True when this buffer lives in HOST_VISIBLE system RAM (the expert host
    /// store, the x0/logits mailboxes). A command-buffer copy out of one of
    /// these is a PCIe transfer even though no upload() call is involved.
    pub host: bool,
    /// Chosen Vulkan memory type and whether it carries DEVICE_LOCAL. Printed
    /// per MatGpu so a residency claim names the heap the bytes landed in.
    pub memtype: u32,
    pub device_local: bool,
}

#[derive(Clone)]
pub struct Pipe {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub set: vk::DescriptorSet,
    pub bindings: u32,
}

pub struct Gpu {
    _entry: ash::Entry,
    pub instance: ash::Instance,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub cmd: vk::CommandBuffer,
    pub qfam: u32,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    pub name: String,
    pub timestamp_period: f32,
    pub timestamps: bool,
    pub no_barrier: bool,
    pub barrier_lite: bool,
    query_pool: vk::QueryPool,
    staging: Option<Buf>,
    /// VK_EXT_subgroup_size_control granted a 32-wide compute subgroup.
    pub req_sg_ok: bool,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let entry = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default()
            .application_name(CStr::from_bytes_with_nul(b"inkling-layer-test\0")?)
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = unsafe {
            entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?
        };

        let pdevs = unsafe { instance.enumerate_physical_devices()? };
        let gpu_want = std::env::var("INKLING_GPU").ok();
        let mut selected = None;
        for p in pdevs {
            let props = unsafe { instance.get_physical_device_properties(p) };
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            println!("device: {name} type={:?} vendor={:#x}", props.device_type, props.vendor_id);
            if let Some(want) = &gpu_want {
                if selected.is_none() && name.contains(want.as_str()) {
                    selected = Some((p, name));
                }
            } else if selected.is_none() && props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                selected = Some((p, name));
            }
        }
        let (pdev, name) = selected.ok_or_else(|| anyhow!("no discrete GPU found"))?;
        let mem0 = unsafe { instance.get_physical_device_memory_properties(pdev) };
        for i in 0..mem0.memory_heap_count as usize {
            let h = mem0.memory_heaps[i];
            println!("heap {i}: {:.2} GB flags={:?}", h.size as f64 / 1e9, h.flags);
        }
        if std::env::var("INKLING_GPU_DEBUG").is_ok() {
            for i in 0..mem0.memory_type_count as usize {
                let t = mem0.memory_types[i];
                println!("memtype {i}: heap {} flags {:?}", t.heap_index, t.property_flags);
            }
        }

        let qprops = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let qfam = qprops
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| anyhow!("no compute queue"))? as u32;
        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfam)
            .queue_priorities(&prio)];
        let exts = unsafe { instance.enumerate_device_extension_properties(pdev)? };
        let mut want_exts: Vec<*const std::ffi::c_char> = Vec::new();
        let mut have_budget = false;
        let mut have_sgc = false;
        for e in &exts {
            let n = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }.to_string_lossy().into_owned();
            if n == "VK_EXT_memory_budget" { want_exts.push(e.extension_name.as_ptr()); have_budget = true; }
            if n == "VK_EXT_subgroup_size_control" { want_exts.push(e.extension_name.as_ptr()); have_sgc = true; }
        }
        // A pipeline may only ask for a subgroup width if the device advertises
        // it for the compute stage; otherwise the request is a creation error.
        let mut req_sg_ok = false;
        let mut sg_min = 0u32;
        let mut sg_max = 0u32;
        if have_sgc {
            let mut sgp = vk::PhysicalDeviceSubgroupSizeControlPropertiesEXT::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sgp);
            unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
            req_sg_ok = sgp.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE)
                && sgp.min_subgroup_size <= 32 && sgp.max_subgroup_size >= 32;
            sg_min = sgp.min_subgroup_size;
            sg_max = sgp.max_subgroup_size;
        }
        if std::env::var("INKLING_GPU_DEBUG").is_ok() {
            println!("subgroup size control: {have_sgc} required-ok {req_sg_ok} range {sg_min}..{sg_max}");
        }
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qinfo)
            .enabled_extension_names(&want_exts);
        let device = unsafe { instance.create_device(pdev, &dev_info, None)? };
        let queue = unsafe { device.get_device_queue(qfam, 0) };
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qfam)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { instance.get_physical_device_memory_properties2(pdev, &mut props2) };
        for i in 0..budget.heap_budget.len() {
            if budget.heap_budget[i] > 0 {
                println!("budget heap {i}: usage {:.2} GB budget {:.2} GB",
                    budget.heap_usage[i] as f64 / 1e9, budget.heap_budget[i] as f64 / 1e9);
            }
        }
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let timestamp_period = props.limits.timestamp_period;
        // The AMD Windows compute queue reports timestampValidBits=0; writing a
        // timestamp then waiting on it hangs forever. Detect it instead of hanging.
        let timestamps = qprops[qfam as usize].timestamp_valid_bits > 0;
        if !timestamps {
            println!("timestamps: unsupported on this compute queue (timestampValidBits=0); --profile disabled");
        }
        let query_pool = unsafe {
            device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(1024),
                None,
            )?
        };

        let mut s = Self { _entry: entry, instance, device, queue, cmd, qfam, mem_props, name, timestamp_period, timestamps, no_barrier: false, barrier_lite: false, query_pool, staging: None, req_sg_ok };
        let staging_mb = std::env::var("INKLING_STAGING_MB").ok()
            .and_then(|v| v.parse::<u64>().ok()).unwrap_or(256).max(1);
        s.staging = Some(s.create_buffer(staging_mb << 20, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST, true)?);
        Ok(s)
    }

    pub fn create_buffer(&self, size: u64, usage: vk::BufferUsageFlags, host: bool) -> Result<Buf> {
        let buffer = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size.max(4))
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )?
        };
        let req = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let flags = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let idx = if host {
            // Prefer system RAM. On this driver a DEVICE_LOCAL|HOST_VISIBLE type
            // exists and is enumerated first; using it puts the expert host
            // store in VRAM (3.7 GB at 500K), so the 500K bank cannot fit.
            // expert_gather reads this store over PCIe by design.
            (0..self.mem_props.memory_type_count)
                .find(|i| {
                    req.memory_type_bits & (1u32 << i) != 0
                        && self.mem_props.memory_types[*i as usize].property_flags.contains(flags)
                        && !self.mem_props.memory_types[*i as usize].property_flags
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .or_else(|| {
                    (0..self.mem_props.memory_type_count).find(|i| {
                        req.memory_type_bits & (1u32 << i) != 0
                            && self.mem_props.memory_types[*i as usize].property_flags.contains(flags)
                    })
                })
        } else {
            (0..self.mem_props.memory_type_count).find(|i| {
                req.memory_type_bits & (1u32 << i) != 0
                    && self.mem_props.memory_types[*i as usize].property_flags.contains(flags)
            })
        }
        .ok_or_else(|| anyhow!("no memory type for flags {flags:?}"))?;
        if std::env::var("INKLING_GPU_DEBUG").is_ok() && host && req.size >= (16 << 20) {
            eprintln!("  host buffer {:.2} MB -> memtype {idx} heap {}",
                req.size as f64 / 1e6, self.mem_props.memory_types[idx as usize].heap_index);
        }
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(idx),
                None,
            ).map_err(|e| anyhow!("allocate {} B ({} MiB) on type {} (in use {:.2} GB, {} live) failed: {e}",
                req.size, req.size / (1 << 20), idx,
                ALLOCATED.load(Ordering::Relaxed) as f64 / 1e9, LIVE.load(Ordering::Relaxed)))?
        };
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0)? };
        ALLOCATED.fetch_add(req.size, Ordering::Relaxed);
        LIVE.fetch_add(1, Ordering::Relaxed);
        if host {
            HOST_VISIBLE_BYTES.fetch_add(req.size, Ordering::Relaxed);
        } else {
            DEVICE_LOCAL_BYTES.fetch_add(req.size, Ordering::Relaxed);
        }
        let device_local = self.mem_props.memory_types[idx as usize]
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        Ok(Buf { buffer, memory, size, host, memtype: idx as u32, device_local })
    }

    pub fn destroy_buffer(&self, b: &Buf) {
        ALLOCATED.fetch_sub(b.size, Ordering::Relaxed);
        LIVE.fetch_sub(1, Ordering::Relaxed);
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    pub fn run_timed<F: FnOnce(vk::CommandBuffer)>(&self, f: F) -> Result<(f64, f64)> {
        let t_rec = std::time::Instant::now();
        unsafe {
            self.device.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            f(self.cmd);
            self.device.end_command_buffer(self.cmd)?;
        }
        let rec_ms = t_rec.elapsed().as_secs_f64() * 1e3;
        let t_gpu = std::time::Instant::now();
        unsafe {
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd));
            self.device.queue_submit(self.queue, &[submit], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
        }
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
        Ok((rec_ms, gpu_ms))
    }

    pub fn run<F: FnOnce(vk::CommandBuffer)>(&self, f: F) -> Result<()> {
        unsafe {
            self.device.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            f(self.cmd);
            self.device.end_command_buffer(self.cmd)?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd));
            self.device
                .queue_submit(self.queue, &[submit], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
        }
        Ok(())
    }

    fn copy_buffer(&self, src: &Buf, dst: &Buf, size: u64) -> Result<()> {
        self.run(|cmd| unsafe {
            self.device.cmd_copy_buffer(
                cmd,
                src.buffer,
                dst.buffer,
                &[vk::BufferCopy::default().size(size)],
            );
        })
    }

    pub fn upload(&self, dst: &Buf, data: &[u8]) -> Result<()> {
        assert!(data.len() as u64 <= dst.size);
        H2D_BYTES.fetch_add(data.len() as u64, Ordering::Relaxed);
        H2D_CALLS.fetch_add(1, Ordering::Relaxed);
        let reuse = data.len() as u64 <= self.staging.map_or(0, |b| b.size);
        let staging = if reuse {
            self.staging.unwrap()
        } else {
            self.create_buffer(data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, true)?
        };
        unsafe {
            let ptr = self.device.map_memory(
                staging.memory,
                0,
                data.len() as u64,
                vk::MemoryMapFlags::empty(),
            )?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
            self.device.unmap_memory(staging.memory);
        }
        self.copy_buffer(&staging, dst, data.len() as u64)?;
        if !reuse { self.destroy_buffer(&staging); }
        Ok(())
    }

    pub fn upload_range(&self, dst: &Buf, offset: u64, data: &[u8]) -> Result<()> {
        assert!(offset + data.len() as u64 <= dst.size);
        H2D_BYTES.fetch_add(data.len() as u64, Ordering::Relaxed);
        H2D_CALLS.fetch_add(1, Ordering::Relaxed);
        let reuse = data.len() as u64 <= self.staging.map_or(0, |b| b.size);
        let staging = if reuse {
            self.staging.unwrap()
        } else {
            self.create_buffer(data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, true)?
        };
        unsafe {
            let ptr = self.device.map_memory(staging.memory, 0, data.len() as u64, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
            self.device.unmap_memory(staging.memory);
        }
        self.run(|cmd| unsafe {
            self.device.cmd_copy_buffer(
                cmd,
                staging.buffer,
                dst.buffer,
                &[vk::BufferCopy::default().dst_offset(offset).size(data.len() as u64)],
            );
        })?;
        if !reuse { self.destroy_buffer(&staging); }
        Ok(())
    }

    pub fn download_range(&self, src: &Buf, offset: u64, size: u64) -> Result<Vec<u8>> {
        D2H_BYTES.fetch_add(size, Ordering::Relaxed);
        let reuse = size <= self.staging.map_or(0, |b| b.size);
        let staging = if reuse {
            self.staging.unwrap()
        } else {
            self.create_buffer(size, vk::BufferUsageFlags::TRANSFER_DST, true)?
        };
        self.run(|cmd| unsafe {
            self.device.cmd_copy_buffer(
                cmd,
                src.buffer,
                staging.buffer,
                &[vk::BufferCopy::default().src_offset(offset).size(size)],
            );
        })?;
        let mut out = vec![0u8; size as usize];
        unsafe {
            let ptr = self.device.map_memory(
                staging.memory,
                0,
                size,
                vk::MemoryMapFlags::empty(),
            )?;
            std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr(), size as usize);
            self.device.unmap_memory(staging.memory);
        }
        if !reuse { self.destroy_buffer(&staging); }
        Ok(out)
    }

    pub fn download(&self, src: &Buf, size: u64) -> Result<Vec<u8>> {
        D2H_BYTES.fetch_add(size, Ordering::Relaxed);
        let reuse = size <= self.staging.map_or(0, |b| b.size);
        let staging = if reuse {
            self.staging.unwrap()
        } else {
            self.create_buffer(size, vk::BufferUsageFlags::TRANSFER_DST, true)?
        };
        self.copy_buffer(src, &staging, size)?;
        let mut out = vec![0u8; size as usize];
        unsafe {
            let ptr = self.device.map_memory(
                staging.memory,
                0,
                size,
                vk::MemoryMapFlags::empty(),
            )?;
            std::ptr::copy_nonoverlapping(ptr as *const u8, out.as_mut_ptr(), size as usize);
            self.device.unmap_memory(staging.memory);
        }
        if !reuse { self.destroy_buffer(&staging); }
        Ok(out)
    }

    pub fn pipe(&self, spv: &[u8], bindings: u32, push_size: u32) -> Result<Pipe> {
        self.pipe_sg(spv, bindings, push_size, None)
    }

    /// `req_sg = Some(32)` forces a 32-wide subgroup for every invocation of the
    /// pipeline (VK_EXT_subgroup_size_control). A shader that reads
    /// `subgroupBallot(...).x` is only correct when this was granted; on this
    /// card the default compute subgroup is 64 wide.
    pub fn pipe_sg(&self, spv: &[u8], bindings: u32, push_size: u32, req_sg: Option<u32>) -> Result<Pipe> {
        let code = unsafe { std::slice::from_raw_parts(spv.as_ptr() as *const u32, spv.len() / 4) };
        let module = unsafe {
            self.device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)?
        };
        let set_bindings: Vec<_> = (0..bindings)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = unsafe {
            self.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set_bindings),
                None,
            )?
        };
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_size);
        let layout = unsafe {
            self.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[set_layout])
                    .push_constant_ranges(&[range]),
                None,
            )?
        };
        let stage0 = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(CStr::from_bytes_with_nul(b"main\0")?);
        let mut sgci = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfoEXT::default()
            .required_subgroup_size(req_sg.unwrap_or(0));
        let mut stage = stage0;
        if req_sg.is_some() { stage = stage.push_next(&mut sgci); }
        let infos = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let pipelines = unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &infos, None)
                .map_err(|(_, e)| anyhow!("create_compute_pipelines: {e:?}"))?
        };
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(bindings)];
        let pool = unsafe {
            self.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let set = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[set_layout]),
            )?[0]
        };
        unsafe { self.device.destroy_shader_module(module, None) };
        Ok(Pipe { pipeline: pipelines[0], layout, set, bindings })
    }

    pub fn bind(&self, pipe: &Pipe, bufs: &[&Buf]) {
        assert_eq!(bufs.len() as u32, pipe.bindings);
        let infos: Vec<vk::DescriptorBufferInfo> = bufs
            .iter()
            .map(|b| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(pipe.set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };
    }

    pub fn dispatch(
        &self,
        cmd: vk::CommandBuffer,
        pipe: &Pipe,
        push: &[u8],
        groups: (u32, u32, u32),
    ) {
        DISPATCHES.fetch_add(1, Ordering::Relaxed);
        WORK.fetch_add(1, Ordering::Relaxed);
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe.layout,
                0,
                &[pipe.set],
                &[],
            );
            self.device
                .cmd_push_constants(cmd, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            self.device.cmd_dispatch(cmd, groups.0, groups.1, groups.2);
        }
    }

    pub fn cmd_copy(&self, cmd: vk::CommandBuffer, src: &Buf, src_off: u64, dst: &Buf, dst_off: u64, size: u64) {
        COPIES.fetch_add(1, Ordering::Relaxed);
        WORK.fetch_add(1, Ordering::Relaxed);
        if src.host && !dst.host {
            H2D_COPY_BYTES.fetch_add(size, Ordering::Relaxed);
        }
        if dst.host && !src.host {
            D2H_COPY_BYTES.fetch_add(size, Ordering::Relaxed);
        }
        unsafe {
            self.device.cmd_copy_buffer(cmd, src.buffer, dst.buffer, &[vk::BufferCopy {
                src_offset: src_off,
                dst_offset: dst_off,
                size,
            }]);
        }
    }

    /// `cmd_fill_buffer` that participates in the barrier-elision work counter.
    pub fn cmd_fill(&self, cmd: vk::CommandBuffer, b: &Buf, off: u64, size: u64, val: u32) {
        WORK.fetch_add(1, Ordering::Relaxed);
        unsafe { self.device.cmd_fill_buffer(cmd, b.buffer, off, size, val); }
    }

    pub fn ts_reset(&self, cmd: vk::CommandBuffer) {
        if !self.timestamps { return; }
        unsafe { self.device.cmd_reset_query_pool(cmd, self.query_pool, 0, 1024); }
    }

    pub fn ts_write(&self, cmd: vk::CommandBuffer, idx: u32) {
        if !self.timestamps { return; }
        unsafe {
            self.device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                self.query_pool,
                idx,
            );
        }
    }

    pub fn ts_read(&self, count: u32) -> Result<Vec<u64>> {
        let mut v = vec![0u64; count as usize];
        if !self.timestamps { return Ok(v); }
        unsafe {
            self.device.get_query_pool_results(
                self.query_pool,
                0,
                &mut v,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
        }
        Ok(v)
    }

    pub fn ts_ms(&self, ticks: u64) -> f64 {
        ticks as f64 * self.timestamp_period as f64 / 1e6
    }

    pub fn barrier(&self, cmd: vk::CommandBuffer) {
        let w = WORK.load(Ordering::Relaxed);
        if w == LAST_WORK.load(Ordering::Relaxed) {
            BARRIERS_SKIPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        BARRIERS.fetch_add(1, Ordering::Relaxed);
        LAST_WORK.store(w, Ordering::Relaxed);
        if self.no_barrier { return; }
        if self.barrier_lite {
            // Compute -> compute only. Cheaper than dragging TRANSFER stages in;
            // copies on this engine's single queue are still ordered by submission.
            let mb = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            unsafe {
                self.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
            return;
        }
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::TRANSFER_READ,
            )
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }
    }
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}




