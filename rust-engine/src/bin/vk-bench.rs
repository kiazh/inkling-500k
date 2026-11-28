use anyhow::{anyhow, Result};
use ash::vk;
use std::ffi::CStr;
use std::time::Instant;

const Q4_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q4_gemv.spv");
const IQ1S_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq1s_gemv.spv");
const STREAM_SPV: &[u8] = include_bytes!("../../shaders/stream.spv");

struct Buf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
}

struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
}

struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    cmd: vk::CommandBuffer,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    name: String,
}

impl Gpu {
    fn new() -> Result<Self> {
        let entry = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default()
            .application_name(CStr::from_bytes_with_nul(b"inkling-rust\0")?)
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = unsafe {
            entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?
        };

        let pdevs = unsafe { instance.enumerate_physical_devices()? };
        let mut selected = None;
        for p in pdevs {
            let props = unsafe { instance.get_physical_device_properties(p) };
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            println!("device: {name} type={:?} vendor={:#x}", props.device_type, props.vendor_id);
            if selected.is_none() && props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                selected = Some((p, name));
            }
        }
        let (pdev, name) = selected.ok_or_else(|| anyhow!("no discrete GPU found"))?;

        let qprops = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let qfam = qprops
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or_else(|| anyhow!("no compute queue"))? as u32;
        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfam)
            .queue_priorities(&prio)];
        let device = unsafe {
            instance.create_device(
                pdev,
                &vk::DeviceCreateInfo::default().queue_create_infos(&qinfo),
                None,
            )?
        };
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

        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            cmd,
            mem_props,
            name,
        })
    }

    fn create_buffer(&self, size: u64, usage: vk::BufferUsageFlags, host: bool) -> Result<Buf> {
        let buffer = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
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
        let idx = (0..self.mem_props.memory_type_count)
            .find(|i| {
                req.memory_type_bits & (1u32 << i) != 0
                    && self.mem_props.memory_types[*i as usize]
                        .property_flags
                        .contains(flags)
            })
            .ok_or_else(|| anyhow!("no memory type for flags {flags:?}"))?;
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(idx),
                None,
            )?
        };
        unsafe { self.device.bind_buffer_memory(buffer, memory, 0)? };
        Ok(Buf { buffer, memory, size })
    }

    fn destroy_buffer(&self, b: &Buf) {
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    fn record<F: FnOnce(vk::CommandBuffer)>(&self, f: F) -> Result<()> {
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
        self.record(|cmd| unsafe {
            self.device.cmd_copy_buffer(
                cmd,
                src.buffer,
                dst.buffer,
                &[vk::BufferCopy::default().size(size)],
            );
        })
    }

    fn upload(&self, dst: &Buf, data: &[u8]) -> Result<()> {
        let staging = self.create_buffer(
            data.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            true,
        )?;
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
        self.destroy_buffer(&staging);
        Ok(())
    }

    fn download(&self, src: &Buf, size: u64) -> Result<Vec<u8>> {
        let staging = self.create_buffer(size, vk::BufferUsageFlags::TRANSFER_DST, true)?;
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
        self.destroy_buffer(&staging);
        Ok(out)
    }

    fn pipe(&self, spv: &[u8], bindings: u32, push_size: u32) -> Result<Pipe> {
        let code = unsafe {
            std::slice::from_raw_parts(spv.as_ptr() as *const u32, spv.len() / 4)
        };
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
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(CStr::from_bytes_with_nul(b"main\0")?);
        let infos = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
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
        Ok(Pipe { pipeline: pipelines[0], layout, set })
    }

    fn bind(&self, pipe: &Pipe, bufs: &[&Buf]) {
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

    fn copy_repeat(&self, src: &Buf, dst: &Buf, size: u64, repeats: u32) -> Result<f64> {
        unsafe {
            self.device.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            for _ in 0..repeats {
                self.device.cmd_copy_buffer(
                    self.cmd,
                    src.buffer,
                    dst.buffer,
                    &[vk::BufferCopy::default().size(size)],
                );
            }
            self.device.end_command_buffer(self.cmd)?;
            let submit =
                vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd));
            let start = Instant::now();
            self.device
                .queue_submit(self.queue, &[submit], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
            Ok(start.elapsed().as_secs_f64())
        }
    }

    fn dispatch_repeat(
        &self,
        pipe: &Pipe,
        push: &[u8],
        groups: (u32, u32, u32),
        repeats: u32,
    ) -> Result<f64> {
        unsafe {
            self.device.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            self.device
                .cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            self.device.cmd_bind_descriptor_sets(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe.layout,
                0,
                &[pipe.set],
                &[],
            );
            self.device.cmd_push_constants(
                self.cmd,
                pipe.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push,
            );
            for _ in 0..repeats {
                self.device
                    .cmd_dispatch(self.cmd, groups.0, groups.1, groups.2);
            }
            self.device.end_command_buffer(self.cmd)?;
            let submit =
                vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd));
            let start = Instant::now();
            self.device
                .queue_submit(self.queue, &[submit], vk::Fence::null())?;
            self.device.queue_wait_idle(self.queue)?;
            Ok(start.elapsed().as_secs_f64())
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemvPush {
    n_rows: u32,
    n_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StreamPush {
    n_words: u32,
    per_wg: u32,
}

fn bench_gemv(gpu: &Gpu) -> Result<f64> {
    const N_ROWS: u32 = 131_070;
    const N_BLOCKS: u32 = 72;
    const REPEATS: u32 = 20;

    let n_u32 = N_ROWS as usize * N_BLOCKS as usize * 5;
    let mut w = vec![0u32; n_u32];
    for r in 0..N_ROWS as usize {
        for b in 0..N_BLOCKS as usize {
            let base = (r * N_BLOCKS as usize + b) * 5;
            w[base] = 0x0000_3C00; // fp16 1.0 in the low half
            w[base + 1] = 0x1234_5678;
            w[base + 2] = 0x2345_6789;
            w[base + 3] = 0x3456_789A;
            w[base + 4] = 0x4567_89AB;
        }
    }
    let x = vec![1.0f32; (N_BLOCKS * 32) as usize];
    let y = vec![0.0f32; N_ROWS as usize];

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let bw = gpu.create_buffer((n_u32 * 4) as u64, usage, false)?;
    let bx = gpu.create_buffer((x.len() * 4) as u64, usage, false)?;
    let by = gpu.create_buffer((y.len() * 4) as u64, usage, false)?;
    gpu.upload(&bw, bytemuck::cast_slice(&w))?;
    gpu.upload(&bx, bytemuck::cast_slice(&x))?;
    gpu.upload(&by, bytemuck::cast_slice(&y))?;

    let pipe = gpu.pipe(Q4_GEMV_SPV, 3, 8)?;
    gpu.bind(&pipe, &[&bw, &bx, &by]);
    let push = GemvPush { n_rows: N_ROWS, n_blocks: N_BLOCKS };
    let groups = (65_535, (N_ROWS + 65_534) / 65_535, 1);
    gpu.dispatch_repeat(&pipe, bytemuck::bytes_of(&push), groups, 2)?;
    let secs = gpu.dispatch_repeat(&pipe, bytemuck::bytes_of(&push), groups, REPEATS)?;
    let bytes = REPEATS as f64 * n_u32 as f64 * 4.0;
    let gbs = bytes / secs / 1e9;
    let out = gpu.download(&by, 4)?;
    let val = f32::from_le_bytes(out[..4].try_into().unwrap());
    println!(
        "q4 GEMV: {:.1} MiB/dispatch, {} dispatches, {:.1} ms, {:.1} GB/s, y[0]={:.1}",
        (n_u32 * 4) as f64 / (1u64 << 20) as f64,
        REPEATS,
        secs * 1e3,
        gbs,
        val
    );
    let moe_ms = 1.2 / gbs * 1000.0;
    println!("  projected MoE read (1.2 GB/token): {moe_ms:.1} ms");
    Ok(gbs)
}

fn bench_iq1s(gpu: &Gpu) -> Result<f64> {
    const ROWS: u32 = 230_400;
    const BLOCKS: u32 = 9;
    const BLOCK_U32: u32 = 13;
    const REPEATS: u32 = 20;

    let n_u32 = ROWS as usize * BLOCKS as usize * BLOCK_U32 as usize;
    let mut w = vec![0u32; n_u32];
    let mut s: u32 = 0x1234_5678;
    for v in w.iter_mut() {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *v = s;
    }
    for r in 0..ROWS as usize {
        for b in 0..BLOCKS as usize {
            let base = (r * BLOCKS as usize + b) * BLOCK_U32 as usize;
            w[base] = 0x0000_3C00; // fp16 1.0
        }
    }
    let mut grid = vec![0u32; 2048 * 2];
    for v in grid.iter_mut() {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *v = s;
    }
    let x = vec![1.0f32; (BLOCKS * 256) as usize];
    let y = vec![0.0f32; ROWS as usize];

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let bw = gpu.create_buffer((n_u32 * 4) as u64, usage, false)?;
    let bg = gpu.create_buffer((grid.len() * 4) as u64, usage, false)?;
    let bx = gpu.create_buffer((x.len() * 4) as u64, usage, false)?;
    let by = gpu.create_buffer((y.len() * 4) as u64, usage, false)?;
    gpu.upload(&bw, bytemuck::cast_slice(&w))?;
    gpu.upload(&bg, bytemuck::cast_slice(&grid))?;
    gpu.upload(&bx, bytemuck::cast_slice(&x))?;
    gpu.upload(&by, bytemuck::cast_slice(&y))?;

    let pipe = gpu.pipe(IQ1S_GEMV_SPV, 4, 8)?;
    gpu.bind(&pipe, &[&bw, &bg, &bx, &by]);
    let push = GemvPush { n_rows: ROWS, n_blocks: BLOCKS };
    let groups = (65_535, (ROWS + 65_534) / 65_535, 1);
    gpu.dispatch_repeat(&pipe, bytemuck::bytes_of(&push), groups, 2)?;
    let secs = gpu.dispatch_repeat(&pipe, bytemuck::bytes_of(&push), groups, REPEATS)?;
    let bytes = REPEATS as f64 * n_u32 as f64 * 4.0;
    let gbs = bytes / secs / 1e9;
    let out = gpu.download(&by, 4)?;
    let val = f32::from_le_bytes(out[..4].try_into().unwrap());
    println!(
        "IQ1_S GEMV: {:.1} MiB/dispatch, {} dispatches, {:.1} ms, {:.1} GB/s, y[0]={:.1}",
        (n_u32 * 4) as f64 / (1u64 << 20) as f64,
        REPEATS,
        secs * 1e3,
        gbs,
        val
    );
    let hot_ms = 0.34 / gbs * 1000.0;
    println!("  projected hot-expert read (0.34 GB/token): {hot_ms:.1} ms");
    Ok(gbs)
}

fn bench_stream(gpu: &Gpu) -> Result<f64> {
    const N_WORDS: u32 = 67_108_864; // 256 MiB
    const PER_WG: u32 = 8192;
    const REPEATS: u32 = 16;

    let data = vec![0x9E37_79B9u32; N_WORDS as usize];
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let bd = gpu.create_buffer((N_WORDS * 4) as u64, usage, false)?;
    let groups = N_WORDS / PER_WG;
    let bo = gpu.create_buffer((groups * 4) as u64, usage, false)?;
    gpu.upload(&bd, bytemuck::cast_slice(&data))?;
    gpu.upload(&bo, &vec![0u8; (groups * 4) as usize])?;

    let pipe = gpu.pipe(STREAM_SPV, 2, 8)?;
    gpu.bind(&pipe, &[&bd, &bo]);
    let push = StreamPush { n_words: N_WORDS, per_wg: PER_WG };
    gpu.dispatch_repeat(&pipe, bytemuck::bytes_of(&push), (groups, 1, 1), 2)?;
    let secs = gpu.dispatch_repeat(&pipe, bytemuck::bytes_of(&push), (groups, 1, 1), REPEATS)?;
    let bytes = REPEATS as f64 * N_WORDS as f64 * 4.0;
    let gbs = bytes / secs / 1e9;
    println!(
        "stream: {} MiB x {}, {:.1} ms, {:.1} GB/s",
        (N_WORDS * 4) / (1 << 20),
        REPEATS,
        secs * 1e3,
        gbs
    );
    let kv_ms = 4.78 / gbs * 1000.0;
    println!("  projected 500K q4 KV read (4.78 GB/token): {kv_ms:.1} ms");
    Ok(gbs)
}

fn bench_upload(gpu: &Gpu) -> Result<f64> {
    const SIZE: u64 = 512 * 1024 * 1024;
    const REPEATS: u32 = 5;
    let host = gpu.create_buffer(SIZE, vk::BufferUsageFlags::TRANSFER_SRC, true)?;
    unsafe {
        let ptr = gpu.device.map_memory(
            host.memory,
            0,
            SIZE,
            vk::MemoryMapFlags::empty(),
        )?;
        std::ptr::write_bytes(ptr as *mut u8, 0xAB, SIZE as usize);
        gpu.device.unmap_memory(host.memory);
    }
    let dev = gpu.create_buffer(
        SIZE,
        vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
        false,
    )?;
    gpu.copy_repeat(&host, &dev, SIZE, 1)?;
    let secs = gpu.copy_repeat(&host, &dev, SIZE, REPEATS)?;
    let gbs = REPEATS as f64 * SIZE as f64 / secs / 1e9;
    println!(
        "pinned PCIe upload: {} MiB x {}, {:.1} ms, {:.1} GB/s",
        SIZE / (1 << 20),
        REPEATS,
        secs * 1e3,
        gbs
    );
    println!("  projected 0.5 GB cold-expert stream: {:.1} ms", 0.5 / gbs * 1000.0);
    Ok(gbs)
}

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    println!("GPU: {}\n", gpu.name);
    let moe_gbs = bench_gemv(&gpu)?;
    println!();
    let iq1s_gbs = bench_iq1s(&gpu)?;
    println!();
    let stream_gbs = bench_stream(&gpu)?;
    println!();
    let kv_ms = 4.78 / stream_gbs * 1000.0;
    let hot_ms = 0.34 / iq1s_gbs * 1000.0;
    let moe_ms = 1.2 / moe_gbs * 1000.0;
    println!("q4 reference: all-resident active experts 1.2 GB = {moe_ms:.1} ms");
    println!("projection at 500K, all 0.34 GB active experts device-resident:");
    println!("  serial:  {:.1} tok/s", 1000.0 / (hot_ms + kv_ms));
    println!("  overlap: {:.1} tok/s", 1000.0 / hot_ms.max(kv_ms));
    println!();
    let upload_gbs = bench_upload(&gpu)?;
    let cold_gb = 0.154;
    let cold_ms = cold_gb / upload_gbs * 1000.0;
    println!("500K with 3 GB hot cache:");
    println!("  hot IQ1_S {hot_ms:.1} ms + KV {kv_ms:.1} ms = {:.1} ms", hot_ms + kv_ms);
    println!("  cold {cold_gb:.3} GB = {cold_ms:.1} ms (PCIe 12.5 GB/s), CPU share adds");
    println!("  serial  {:.1} tok/s", 1000.0 / (hot_ms + kv_ms + cold_ms));
    println!("  overlap {:.1} tok/s", 1000.0 / (hot_ms + kv_ms).max(cold_ms));
    println!("  target 40 tok/s needs the hot+KV path under 25 ms with the cold in its shadow");
    Ok(())
}
