use anyhow::{anyhow, Result};
use ash::vk;
use std::ffi::CStr;
use std::time::Instant;

#[path = "iq2_tables.rs"]
mod iq2_tables;

const Q4_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q4_gemv.spv");
const IQ1S_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq1s_gemv.spv");
const Q2_0_GEMV_SPV: &[u8] = include_bytes!("../../shaders/q2_0_gemv.spv");
const IQ2XXS_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq2xxs_gemv.spv");
const IQ2XS_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq2xs_gemv.spv");
const IQ2S_GEMV_SPV: &[u8] = include_bytes!("../../shaders/iq2s_gemv.spv");
const STREAM_SPV: &[u8] = include_bytes!("../../shaders/stream.spv");
const ATTN_Q4_SPV: &[u8] = include_bytes!("../../shaders/attn_q4.spv");
const ATTN_COMBINE_SPV: &[u8] = include_bytes!("../../shaders/attn_combine.spv");
const KV_Q2_BUILD_SPV: &[u8] = include_bytes!("../../shaders/kv_q2_build.spv");
const ATTN_SEARCH_SPV: &[u8] = include_bytes!("../../shaders/attn_search.spv");
const ATTN_RERANK_SPV: &[u8] = include_bytes!("../../shaders/attn_rerank.spv");
const ATTN_SPARSE_SPV: &[u8] = include_bytes!("../../shaders/attn_sparse.spv");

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
    queue1: vk::Queue,
    cmd: vk::CommandBuffer,
    cmd1: vk::CommandBuffer,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    name: String,
    pep: Option<ash::khr::pipeline_executable_properties::Device>,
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
        let qcount = qprops[qfam as usize].queue_count;
        println!(
            "compute queue family {qfam}: {} queues, flags {:?}",
            qcount, qprops[qfam as usize].queue_flags
        );
        if qcount < 2 {
            return Err(anyhow!("compute family {qfam} has {qcount} queue(s), need 2 for overlap"));
        }
        let prio = [1.0f32, 1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfam)
            .queue_priorities(&prio)];
        let dev_exts = unsafe { instance.enumerate_device_extension_properties(pdev)? };
        let has_pep = dev_exts.iter().any(|e| unsafe {
            CStr::from_ptr(e.extension_name.as_ptr())
                == vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME
        });
        let mut pep_features =
            vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
                .pipeline_executable_info(true);
        let ext_names = [vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME.as_ptr()];
        let mut dev_info = vk::DeviceCreateInfo::default().queue_create_infos(&qinfo);
        if has_pep {
            dev_info = dev_info
                .enabled_extension_names(&ext_names)
                .push_next(&mut pep_features);
        }
        let device = unsafe { instance.create_device(pdev, &dev_info, None)? };
        let pep = has_pep.then(|| {
            ash::khr::pipeline_executable_properties::Device::new(&instance, &device)
        });
        let queue = unsafe { device.get_device_queue(qfam, 0) };
        let queue1 = unsafe { device.get_device_queue(qfam, 1) };
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qfam)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(2),
            )?
        };
        let cmd = cmds[0];
        let cmd1 = cmds[1];
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };

        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            queue1,
            cmd,
            cmd1,
            mem_props,
            name,
            pep,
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

    fn pipe_stats(&self, pipe: &Pipe) {
        let Some(pep) = &self.pep else {
            println!("  (pipeline stats: VK_KHR_pipeline_executable_properties unavailable)");
            return;
        };
        unsafe {
            let info = vk::PipelineInfoKHR::default().pipeline(pipe.pipeline);
            let props = match pep.get_pipeline_executable_properties(&info) {
                Ok(p) => p,
                Err(e) => {
                    println!("  pipeline stats failed: {e:?}");
                    return;
                }
            };
            for (i, p) in props.iter().enumerate() {
                let name = CStr::from_ptr(p.name.as_ptr()).to_string_lossy();
                println!("  exec {i} \"{name}\" subgroup_size={}", p.subgroup_size);
                let einfo = vk::PipelineExecutableInfoKHR::default()
                    .pipeline(pipe.pipeline)
                    .executable_index(i as u32);
                let stats = match pep.get_pipeline_executable_statistics(&einfo) {
                    Ok(s) => s,
                    Err(e) => {
                        println!("    stats failed: {e:?}");
                        continue;
                    }
                };
                for s in stats {
                    let n = CStr::from_ptr(s.name.as_ptr()).to_string_lossy();
                    let v = if s.format == vk::PipelineExecutableStatisticFormatKHR::BOOL32 {
                        format!("{}", s.value.b32 != 0)
                    } else if s.format == vk::PipelineExecutableStatisticFormatKHR::UINT64 {
                        format!("{}", s.value.u64)
                    } else if s.format == vk::PipelineExecutableStatisticFormatKHR::INT64 {
                        format!("{}", s.value.i64)
                    } else {
                        format!("{:.2}", s.value.f64)
                    };
                    println!("    {n}: {v}");
                }
            }
        }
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

    /// Time dispatches with a storage barrier after each one, so the GPU cannot
    /// overlap consecutive dispatches and inflate the apparent bandwidth.
    fn dispatch_barrier_repeat(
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
                let mb = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    );
                self.device.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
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

    /// Time a pair of kernels (e.g. attention + combine) once per repeat.
    fn dispatch_pair_repeat(
        &self,
        a: (&Pipe, &[u8], (u32, u32, u32)),
        b: (&Pipe, &[u8], (u32, u32, u32)),
        repeats: u32,
    ) -> Result<f64> {
        unsafe {
            self.device.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            for _ in 0..repeats {
                let (pa, pua, ga) = a;
                self.device
                    .cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pa.pipeline);
                self.device.cmd_bind_descriptor_sets(
                    self.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pa.layout,
                    0,
                    &[pa.set],
                    &[],
                );
                self.device.cmd_push_constants(
                    self.cmd,
                    pa.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    pua,
                );
                self.device.cmd_dispatch(self.cmd, ga.0, ga.1, ga.2);

                // Storage-buffer handoff: make the partials visible to the
                // combine dispatch (Vulkan does not order dispatches).
                let mb = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ);
                self.device.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );

                let (pb, pub_, gb) = b;
                self.device
                    .cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pb.pipeline);
                self.device.cmd_bind_descriptor_sets(
                    self.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pb.layout,
                    0,
                    &[pb.set],
                    &[],
                );
                self.device.cmd_push_constants(
                    self.cmd,
                    pb.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    pub_,
                );
                self.device.cmd_dispatch(self.cmd, gb.0, gb.1, gb.2);

                let mb2 = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ);
                self.device.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb2],
                    &[],
                    &[],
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

    /// Low-level recording helpers, used by the two-queue overlap benchmark.
    fn cmd_begin(&self, cmd: vk::CommandBuffer) -> Result<()> {
        unsafe {
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
        }
        Ok(())
    }

    fn cmd_end(&self, cmd: vk::CommandBuffer) -> Result<()> {
        unsafe { self.device.end_command_buffer(cmd)? };
        Ok(())
    }

    fn cmd_pipe(&self, cmd: vk::CommandBuffer, pipe: &Pipe, push: &[u8]) {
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
            self.device.cmd_push_constants(
                cmd,
                pipe.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push,
            );
        }
    }

    fn cmd_dispatch(&self, cmd: vk::CommandBuffer, groups: (u32, u32, u32)) {
        unsafe {
            self.device
                .cmd_dispatch(cmd, groups.0, groups.1, groups.2);
        }
    }

    fn cmd_barrier(&self, cmd: vk::CommandBuffer) {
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
    }

    fn submit_wait(&self, cmd: vk::CommandBuffer, fence: vk::Fence) -> Result<f64> {
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        unsafe {
            let start = Instant::now();
            self.device.queue_submit(self.queue, &[submit], fence)?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)?;
            Ok(start.elapsed().as_secs_f64())
        }
    }

    /// Submit one command buffer to each queue back-to-back and wait for both.
    fn submit_two(
        &self,
        cmd0: vk::CommandBuffer,
        cmd1: vk::CommandBuffer,
        fence0: vk::Fence,
        fence1: vk::Fence,
    ) -> Result<f64> {
        let submit0 = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd0));
        let submit1 = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd1));
        unsafe {
            let start = Instant::now();
            self.device.queue_submit(self.queue, &[submit0], fence0)?;
            self.device.queue_submit(self.queue1, &[submit1], fence1)?;
            self.device
                .wait_for_fences(&[fence0, fence1], true, u64::MAX)?;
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttnPush {
    n_keys: u32,
    stride: u32,
    chunk_keys: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CombinePush {
    n_chunks: u32,
    n_heads: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Q2BuildPush {
    n_keys: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SearchPush {
    n_keys: u32,
    block_keys: u32,
    n_blocks: u32,
    has_bias: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RerankPush {
    n_keys: u32,
    n_blocks: u32,
    n_sel: u32,
    has_bias: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SparsePush {
    n_keys: u32,
    n_sel: u32,
    has_bias: u32,
    scale: f32,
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
    let wg_rows = (ROWS + 6) / 7;
    let groups = (65_535, (wg_rows + 65_534) / 65_535, 1);
    gpu.dispatch_repeat(&pipe, bytemuck::bytes_of(&push), groups, 2)?;
    let secs_raw = gpu.dispatch_repeat(&pipe, bytemuck::bytes_of(&push), groups, REPEATS)?;
    let secs = gpu.dispatch_barrier_repeat(&pipe, bytemuck::bytes_of(&push), groups, REPEATS)?;
    let bytes = REPEATS as f64 * n_u32 as f64 * 4.0;
    let gbs_raw = bytes / secs_raw / 1e9;
    let gbs = bytes / secs / 1e9;
    let out = gpu.download(&by, 4)?;
    let val = f32::from_le_bytes(out[..4].try_into().unwrap());
    println!(
        "IQ1_S GEMV: {:.1} MiB/dispatch, {} dispatches, {:.1} ms, {:.1} GB/s barriered (unbarriered {:.1}), y[0]={:.1}",
        (n_u32 * 4) as f64 / (1u64 << 20) as f64,
        REPEATS,
        secs * 1e3,
        gbs,
        gbs_raw,
        val
    );
    // gate/up active bytes per token: 24 layers * 8 experts * 2304 rows * 9 blocks * 52 B padded.
    let gate_up_gb = 24.0 * 8.0 * 2304.0 * 9.0 * 52.0 / 1e9;
    let hot_ms = gate_up_gb / gbs * 1000.0;
    println!(
        "  gate/up {gate_up_gb:.3} GB padded -> {hot_ms:.1} ms (0.199 GB useful)"
    );
    Ok(gbs)
}

fn q2_row_ref(w: &[u32], row: u32, blocks: u32, x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..blocks {
        let base = ((row * blocks + b) * 5) as usize;
        let d = half_to_f32((w[base] & 0xFFFF) as u16);
        for bi in 0..16u32 {
            let word = if bi < 2 {
                w[base] >> 16
            } else if bi < 6 {
                w[base + 1]
            } else if bi < 10 {
                w[base + 2]
            } else if bi < 14 {
                w[base + 3]
            } else {
                w[base + 4]
            };
            let sh = if bi < 2 { bi * 8 } else { ((bi - 2) & 3) * 8 };
            let byte = (word >> sh) & 0xFF;
            for k in 0..4u32 {
                let q = ((byte >> (2 * k)) & 3) as i32 - 1;
                acc += (q as f32) * d * x[(b * 64 + bi * 4 + k) as usize];
            }
        }
    }
    acc
}

fn bench_q2(gpu: &Gpu) -> Result<f64> {
    // 24 layers * 8 active experts * 2304 rows; each row is 1152 vals = 18 q2_0 blocks.
    const ROWS: u32 = 442_368;
    const BLOCKS: u32 = 18;
    const BLOCK_U32: u32 = 5;
    const REPEATS: u32 = 20;

    let n_u32 = ROWS as usize * BLOCKS as usize * BLOCK_U32 as usize;
    let mut w = vec![0u32; n_u32];
    let mut s: u32 = 0x51ED_2701;
    for v in w.iter_mut() {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *v = s;
    }
    for r in 0..ROWS as usize {
        for b in 0..BLOCKS as usize {
            let base = (r * BLOCKS as usize + b) * BLOCK_U32 as usize;
            w[base] = (w[base] & 0xFFFF_0000) | 0x0000_3C00; // fp16 1.0 scale
        }
    }
    let x: Vec<f32> = (0..(BLOCKS * 64) as usize)
        .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.1)
        .collect();
    let y = vec![0.0f32; ROWS as usize];

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let bw = gpu.create_buffer((n_u32 * 4) as u64, usage, false)?;
    let bx = gpu.create_buffer((x.len() * 4) as u64, usage, false)?;
    let by = gpu.create_buffer((y.len() * 4) as u64, usage, false)?;
    gpu.upload(&bw, bytemuck::cast_slice(&w))?;
    gpu.upload(&bx, bytemuck::cast_slice(&x))?;
    gpu.upload(&by, bytemuck::cast_slice(&y))?;

    let pipe = gpu.pipe(Q2_0_GEMV_SPV, 3, 8)?;
    gpu.bind(&pipe, &[&bw, &bx, &by]);
    let push = GemvPush { n_rows: ROWS, n_blocks: BLOCKS };
    let wg_rows = (ROWS + 2) / 3;
    let groups = (65_535, (wg_rows + 65_534) / 65_535, 1);
    gpu.dispatch_barrier_repeat(&pipe, bytemuck::bytes_of(&push), groups, 1)?;
    let out = gpu.download(&by, 4)?;
    let got = f32::from_le_bytes(out[..4].try_into().unwrap());
    let want = q2_row_ref(&w, 0, BLOCKS, &x);
    println!("Q2_0 row-0 check: gpu={got:.6} cpu={want:.6} diff={:.2e}", (got - want).abs());
    if (got - want).abs() > 1e-3 {
        return Err(anyhow!("q2_0 correctness failed"));
    }

    gpu.dispatch_barrier_repeat(&pipe, bytemuck::bytes_of(&push), groups, 2)?;
    let secs_raw = gpu.dispatch_repeat(&pipe, bytemuck::bytes_of(&push), groups, REPEATS)?;
    let secs = gpu.dispatch_barrier_repeat(&pipe, bytemuck::bytes_of(&push), groups, REPEATS)?;
    let useful = REPEATS as f64 * ROWS as f64 * BLOCKS as f64 * 18.0;
    let padded = REPEATS as f64 * n_u32 as f64 * 4.0;
    let gbs_raw = useful / secs_raw / 1e9;
    let gbs = useful / secs / 1e9;
    println!(
        "Q2_0 GEMV: {:.1} MiB useful/dispatch, {} dispatches, {:.1} ms, {:.1} GB/s useful barriered (unbarriered {:.1}), padded {:.1} GB/s",
        ROWS as f64 * BLOCKS as f64 * 18.0 / (1u64 << 20) as f64,
        REPEATS,
        secs * 1e3,
        gbs,
        gbs_raw,
        padded / secs / 1e9
    );
    let down_gb = 24.0 * 8.0 * 2304.0 * 18.0 * 18.0 / 1e9;
    let down_ms = down_gb / gbs * 1000.0;
    println!("  down {down_gb:.3} GB useful -> {down_ms:.1} ms");
    Ok(gbs)
}

#[derive(Clone, Copy)]
struct Iq2Spec {
    name: &'static str,
    spv: &'static [u8],
    layers: u32,
    ggml_type: u32,
    block_bytes: u32,
    block_u32: u32,
    rows_per_wg: u32,
    grid: &'static [u64],
}

// Repacked blocks keep the GGUF field order and only pad the fp16 scale to 4 B:
//   IQ2_XXS [d:4][qs:64]                 68 B (66 useful)
//   IQ2_XS  [d:4][qs:64][scales:8]       76 B (74 useful)
//   IQ2_S   [d:4][qs:64][qh:8][scales:8] 84 B (82 useful)
fn iq2_specs() -> [Iq2Spec; 3] {
    [
        Iq2Spec {
            name: "IQ2_XXS",
            spv: IQ2XXS_GEMV_SPV,
            layers: 7,
            ggml_type: 16,
            block_bytes: 66,
            block_u32: 17,
            rows_per_wg: 14,
            grid: &iq2_tables::IQ2XXS_GRID,
        },
        Iq2Spec {
            name: "IQ2_XS",
            spv: IQ2XS_GEMV_SPV,
            layers: 6,
            ggml_type: 17,
            block_bytes: 74,
            block_u32: 19,
            rows_per_wg: 14,
            grid: &iq2_tables::IQ2XS_GRID,
        },
        Iq2Spec {
            name: "IQ2_S",
            spv: IQ2S_GEMV_SPV,
            layers: 5,
            ggml_type: 22,
            block_bytes: 82,
            block_u32: 21,
            rows_per_wg: 14,
            grid: &iq2_tables::IQ2S_GRID,
        },
    ]
}

fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn iq2xxs_row_ref(w: &[u8], row: u32, x: &[f32]) -> f32 {
    const STRIDE: usize = 68;
    let mut acc = 0.0f32;
    for b in 0..9u32 {
        let base = (row * 9 + b) as usize * STRIDE;
        let d = half_to_f32(rd_u16(w, base));
        let mut accb = 0.0f32;
        for ib in 0..8u32 {
            let q0 = rd_u32(w, base + 4 + 8 * ib as usize);
            let q1 = rd_u32(w, base + 8 + 8 * ib as usize);
            let db = d * (0.5 + (q1 >> 28) as f32) * 0.25;
            let mut a = 0.0f32;
            for l in 0..4u32 {
                let idx = ((q0 >> (8 * l)) & 0xFF) as usize;
                let signs = iq2_tables::KSIGNS_IQ2XS[((q1 >> (7 * l)) & 127) as usize];
                let gv = iq2_tables::IQ2XXS_GRID[idx];
                let mut v = 0.0f32;
                for j in 0..8u32 {
                    let g = ((gv >> (8 * j)) & 0xFF) as f32;
                    let s = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    v += g * s * x[(b * 256 + ib * 32 + l * 8 + j) as usize];
                }
                a += v;
            }
            accb += db * a;
        }
        acc += accb;
    }
    acc
}

fn iq2xs_row_ref(w: &[u8], row: u32, x: &[f32]) -> f32 {
    const STRIDE: usize = 76;
    let mut acc = 0.0f32;
    for b in 0..9u32 {
        let base = (row * 9 + b) as usize * STRIDE;
        let d = half_to_f32(rd_u16(w, base));
        let mut accb = 0.0f32;
        for ib in 0..8u32 {
            let sc = w[base + 68 + ib as usize];
            let db0 = d * (0.5 + (sc & 0xF) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            for l in 0..4u32 {
                let q = rd_u16(w, base + 4 + 8 * ib as usize + 2 * l as usize);
                let idx = (q & 511) as usize;
                let signs = iq2_tables::KSIGNS_IQ2XS[(q >> 9) as usize];
                let gv = iq2_tables::IQ2XS_GRID[idx];
                let mut v = 0.0f32;
                for j in 0..8u32 {
                    let g = ((gv >> (8 * j)) & 0xFF) as f32;
                    let s = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    v += g * s * x[(b * 256 + ib * 32 + l * 8 + j) as usize];
                }
                if l < 2 {
                    a0 += v;
                } else {
                    a1 += v;
                }
            }
            accb += db0 * a0 + db1 * a1;
        }
        acc += accb;
    }
    acc
}

fn iq2s_row_ref(w: &[u8], row: u32, x: &[f32]) -> f32 {
    const STRIDE: usize = 84;
    let mut acc = 0.0f32;
    for b in 0..9u32 {
        let base = (row * 9 + b) as usize * STRIDE;
        let d = half_to_f32(rd_u16(w, base));
        let mut accb = 0.0f32;
        for ib in 0..8u32 {
            let sc = w[base + 76 + ib as usize];
            let db0 = d * (0.5 + (sc & 0xF) as f32) * 0.25;
            let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
            let qh = w[base + 68 + ib as usize] as u32;
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            for l in 0..4u32 {
                let idx = (w[base + 4 + 4 * ib as usize + l as usize] as u32
                    | ((qh << (8 - 2 * l)) & 0x300)) as usize;
                let signs = w[base + 36 + 4 * ib as usize + l as usize];
                let gv = iq2_tables::IQ2S_GRID[idx];
                let mut v = 0.0f32;
                for j in 0..8u32 {
                    let g = ((gv >> (8 * j)) & 0xFF) as f32;
                    let s = if signs & (1 << j) != 0 { -1.0 } else { 1.0 };
                    v += g * s * x[(b * 256 + ib * 32 + l * 8 + j) as usize];
                }
                if l < 2 {
                    a0 += v;
                } else {
                    a1 += v;
                }
            }
            accb += db0 * a0 + db1 * a1;
        }
        acc += accb;
    }
    acc
}

fn iq2_row_ref(spec: &Iq2Spec, w: &[u8], row: u32, x: &[f32]) -> f32 {
    match spec.block_bytes {
        66 => iq2xxs_row_ref(w, row, x),
        74 => iq2xs_row_ref(w, row, x),
        _ => iq2s_row_ref(w, row, x),
    }
}

fn iq2_x() -> Vec<f32> {
    (0..(9 * 256) as usize)
        .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.1)
        .collect()
}

fn iq2_weights(spec: &Iq2Spec, rows: u32) -> Vec<u8> {
    let stride = (spec.block_u32 * 4) as usize;
    let mut w = vec![0u8; rows as usize * 9 * stride];
    let mut s: u32 = 0x9E37_79B9u32.wrapping_add(spec.layers.wrapping_mul(0x0101_0101));
    for v in w.chunks_exact_mut(4) {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        v.copy_from_slice(&s.to_le_bytes());
    }
    for r in 0..rows as usize {
        for b in 0..9usize {
            let off = (r * 9 + b) * stride;
            w[off] = 0x00;
            w[off + 1] = 0x3C; // fp16 1.0, high half of the 4-byte scale slot is zero
            w[off + 2] = 0;
            w[off + 3] = 0;
        }
    }
    w
}

fn bench_iq2_one(gpu: &Gpu, spec: &Iq2Spec) -> Result<(f64, f64, f64)> {
    // 24 layers x 8 active experts x 2304 gate/up rows. The buffer stays above
    // Infinity Cache so the timing is a DRAM read, not an L2 repeat.
    const FULL_ROWS: u32 = 442_368;
    const BLOCKS: u32 = 9;
    const REPEATS: u32 = 20;
    const ACTIVE_REPEATS: u32 = 10;

    let stride = spec.block_u32 as usize * 4;
    let active_rows = spec.layers * 8 * 2304;
    let active_bytes = active_rows as f64 * BLOCKS as f64 * spec.block_bytes as f64;
    let active_padded = active_rows as f64 * BLOCKS as f64 * stride as f64;

    println!(
        "{}: {} layers, {} B useful / {} B stride, active {} rows = {:.2} MB useful ({:.2} MB padded)",
        spec.name,
        spec.layers,
        spec.block_bytes,
        stride,
        active_rows,
        active_bytes / 1e6,
        active_padded / 1e6
    );

    let w = iq2_weights(spec, FULL_ROWS);
    let x = iq2_x();
    let y = vec![0.0f32; FULL_ROWS as usize];

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let bw = gpu.create_buffer(w.len() as u64, usage, false)?;
    let grid_bytes: Vec<u8> = spec.grid.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bg = gpu.create_buffer(grid_bytes.len() as u64, usage, false)?;
    let bs = gpu.create_buffer(128, usage, false)?;
    let bx = gpu.create_buffer((x.len() * 4) as u64, usage, false)?;
    let by = gpu.create_buffer((y.len() * 4) as u64, usage, false)?;
    gpu.upload(&bw, &w)?;
    gpu.upload(&bg, &grid_bytes)?;
    gpu.upload(&bs, &iq2_tables::KSIGNS_IQ2XS)?;
    gpu.upload(&bx, bytemuck::cast_slice(&x))?;
    gpu.upload(&by, bytemuck::cast_slice(&y))?;

    let pipe = gpu.pipe(spec.spv, 5, 8)?;
    gpu.bind(&pipe, &[&bw, &bg, &bs, &bx, &by]);

    // Correctness: one workgroup covers rows 0..6, checked against a CPU dequant.
    let push_full = GemvPush { n_rows: FULL_ROWS, n_blocks: BLOCKS };
    gpu.dispatch_barrier_repeat(&pipe, bytemuck::bytes_of(&push_full), (1, 1, 1), 1)?;
    let out = gpu.download(&by, 7 * 4)?;
    let got: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let want: Vec<f32> = (0..7).map(|r| iq2_row_ref(spec, &w, r, &x)).collect();
    let max_err = got
        .iter()
        .zip(want.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let finite = got.iter().all(|v| v.is_finite());
    println!(
        "  row-0 check: gpu={:.6} cpu={:.6} diff={:.2e}; rows 0..6 max={:.2e} finite={finite}",
        got[0],
        want[0],
        (got[0] - want[0]).abs(),
        max_err
    );
    if !finite || max_err > 1e-3 {
        return Err(anyhow!(
            "{} correctness failed: max_err={max_err:.3e} finite={finite}",
            spec.name
        ));
    }

    let rpw = spec.rows_per_wg;
    let wg_rows = (FULL_ROWS + rpw - 1) / rpw;
    let groups = (wg_rows, 1, 1);
    gpu.dispatch_barrier_repeat(&pipe, bytemuck::bytes_of(&push_full), groups, 2)?;
    let secs_raw = gpu.dispatch_repeat(&pipe, bytemuck::bytes_of(&push_full), groups, REPEATS)?;
    let secs =
        gpu.dispatch_barrier_repeat(&pipe, bytemuck::bytes_of(&push_full), groups, REPEATS)?;
    let useful = REPEATS as f64 * FULL_ROWS as f64 * BLOCKS as f64 * spec.block_bytes as f64;
    let padded = REPEATS as f64 * w.len() as f64;
    let gbs_raw = useful / secs_raw / 1e9;
    let gbs = useful / secs / 1e9;
    let padded_gbs = padded / secs / 1e9;
    let ms_active = active_bytes / gbs / 1e9 * 1000.0;
    println!(
        "{} GEMV: {:.1} MiB useful/dispatch x {}, {:.1} ms, {:.1} GB/s useful barriered (unbarriered {:.1}), padded {:.1} GB/s",
        spec.name,
        FULL_ROWS as f64 * BLOCKS as f64 * spec.block_bytes as f64 / (1u64 << 20) as f64,
        REPEATS,
        secs * 1e3,
        gbs,
        gbs_raw,
        padded_gbs
    );
    println!("  active set {active_rows} rows = {:.3} GB useful -> {ms_active:.2} ms", active_bytes / 1e9);

    // Exact active-size dispatch, for comparison with the DRAM-resident number.
    let push_active = GemvPush { n_rows: active_rows, n_blocks: BLOCKS };
    let groups_active = ((active_rows + rpw - 1) / rpw, 1, 1);
    gpu.dispatch_barrier_repeat(&pipe, bytemuck::bytes_of(&push_active), groups_active, 2)?;
    let secs_a = gpu.dispatch_barrier_repeat(
        &pipe,
        bytemuck::bytes_of(&push_active),
        groups_active,
        ACTIVE_REPEATS,
    )?;
    let gbs_a = active_bytes * ACTIVE_REPEATS as f64 / secs_a / 1e9;
    println!(
        "  exact active-size dispatch: {:.1} GB/s, {:.2} ms (small set may sit in cache; not used for the projection)",
        gbs_a,
        secs_a * 1e3 / ACTIVE_REPEATS as f64
    );

    Ok((gbs, padded_gbs, ms_active))
}

fn bench_iq2(gpu: &Gpu) -> Result<f64> {
    let specs = iq2_specs();
    let mut active_gb = 0.0;
    let mut padded_gb = 0.0;
    let mut total_ms = 0.0;
    for spec in &specs {
        let (_, _, ms) = bench_iq2_one(gpu, spec)?;
        let active_rows = spec.layers * 8 * 2304;
        active_gb += active_rows as f64 * 9.0 * spec.block_bytes as f64 / 1e9;
        padded_gb += active_rows as f64 * 9.0 * (spec.block_u32 * 4) as f64 / 1e9;
        total_ms += ms;
        println!();
    }
    let gbs = active_gb / total_ms * 1000.0;
    println!(
        "IQ2 three-type total: {active_gb:.3} GB useful ({padded_gb:.3} GB padded), {total_ms:.2} ms -> {gbs:.1} GB/s useful"
    );
    Ok(gbs)
}

/// Dequantize a real GGUF row-0 (9 raw blocks, one 2304-value gate/up row) with
/// the CPU reference. The file is extracted at the tensor offset; see
/// results/raw/rust-vk-bench/gguf-row0-*.bin.
fn iq2_gguf_ref(dir: &str) -> Result<()> {
    let x = iq2_x();
    for spec in &iq2_specs() {
        let path = format!("{dir}/gguf-row0-{}.bin", spec.ggml_type);
        let raw = std::fs::read(&path)?;
        let stride = (spec.block_u32 * 4) as usize;
        let bb = spec.block_bytes as usize;
        let mut w = vec![0u8; 9 * stride];
        for b in 0..9usize {
            let src = &raw[b * bb..(b + 1) * bb];
            let dst = &mut w[b * stride..(b + 1) * stride];
            dst[..2].copy_from_slice(&src[..2]);
            dst[4..4 + bb - 2].copy_from_slice(&src[2..]);
        }
        let dot = iq2_row_ref(spec, &w, 0, &x);
        println!("{} GGUF row-0 dot = {dot:.9}", spec.name);
    }
    Ok(())
}

fn bench_stream(gpu: &Gpu) -> Result<f64> {    const N_WORDS: u32 = 67_108_864; // 256 MiB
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

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            let mut e = 127 - 15 + 1i32;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn dequant_q4(block: &[u8], out: &mut [f32; 32]) {
    let d = half_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for (j, y) in out.iter_mut().enumerate() {
        let q = block[2 + j / 2];
        let nib = (q >> (4 * (j % 2))) & 0xF;
        *y = d * (nib as f32 - 8.0);
    }
}

/// CPU reference: plain softmax attention over the same q4_0 bytes.
fn cpu_attn(k: &[u8], v: &[u8], q: &[f32], n_keys: usize, stride: usize, n_heads: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_heads * 128];
    let mut blk = [0.0f32; 32];
    for h in 0..n_heads {
        let mut scores = vec![0.0f32; n_keys];
        let mut m = f32::NEG_INFINITY;
        for kk in 0..n_keys {
            let kb = (h * stride + kk) * 72;
            let mut s = 0.0f32;
            for b in 0..4 {
                dequant_q4(&k[kb + b * 18..], &mut blk);
                for j in 0..32 {
                    s += blk[j] * q[h * 128 + b * 32 + j];
                }
            }
            scores[kk] = s;
            m = m.max(s);
        }
        let mut l = 0.0f32;
        let mut acc = vec![0.0f32; 128];
        for kk in 0..n_keys {
            let w = (scores[kk] - m).exp();
            l += w;
            let vb = (h * stride + kk) * 72;
            for b in 0..4 {
                dequant_q4(&v[vb + b * 18..], &mut blk);
                for j in 0..32 {
                    acc[b * 32 + j] += w * blk[j];
                }
            }
        }
        for j in 0..128 {
            out[h * 128 + j] = acc[j] / l;
        }
    }
    out
}

fn bench_attn(gpu: &Gpu) -> Result<f64> {
    const N_KEYS: u32 = 500_000;
    const N_HEADS: u32 = 8;
    const CHUNK: u32 = 4096;
    const KEY_BYTES: usize = 72;
    const REPEATS: u32 = 10;
    const CHECK_KEYS: u32 = 1024;

    let per_head = N_KEYS as usize * KEY_BYTES;
    let total = per_head * N_HEADS as usize;
    let mut kdata = vec![0u8; total];
    let mut vdata = vec![0u8; total];
    let mut s: u32 = 0x9E37_79B9;
    for buf in [&mut kdata, &mut vdata] {
        for w in buf.chunks_mut(4) {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            w.copy_from_slice(&s.to_le_bytes());
        }
        for h in 0..N_HEADS as usize {
            for kk in 0..N_KEYS as usize {
                let base = (h * N_KEYS as usize + kk) * KEY_BYTES;
                for b in 0..4 {
                    let off = base + b * 18;
                    buf[off..off + 2].copy_from_slice(&0x2C00u16.to_le_bytes()); // fp16 0.0625
                }
            }
        }
    }
    let q: Vec<f32> = (0..N_HEADS as usize * 128)
        .map(|i| (((i * 37 + 11) % 401) as f32 - 200.0) / 100.0)
        .collect();

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let bk = gpu.create_buffer(total as u64, usage, false)?;
    let bv = gpu.create_buffer(total as u64, usage, false)?;
    let bq = gpu.create_buffer((q.len() * 4) as u64, usage, false)?;
    let n_chunks = (N_KEYS + CHUNK - 1) / CHUNK;
    let bpa = gpu.create_buffer(
        (n_chunks as usize * N_HEADS as usize * 128 * 4) as u64,
        usage,
        false,
    )?;
    let bml = gpu.create_buffer(
        (n_chunks as usize * N_HEADS as usize * 2 * 4) as u64,
        usage,
        false,
    )?;
    let by = gpu.create_buffer((N_HEADS as usize * 128 * 4) as u64, usage, false)?;
    gpu.upload(&bk, &kdata)?;
    gpu.upload(&bv, &vdata)?;
    gpu.upload(&bq, bytemuck::cast_slice(&q))?;

    let pa = gpu.pipe(ATTN_Q4_SPV, 5, 12)?;
    let pc = gpu.pipe(ATTN_COMBINE_SPV, 3, 8)?;
    if std::env::var("VK_STATS").is_ok() {
        gpu.pipe_stats(&pa);
    }
    gpu.bind(&pa, &[&bk, &bv, &bq, &bpa, &bml]);
    gpu.bind(&pc, &[&bpa, &bml, &by]);

    // Correctness on the first CHECK_KEYS keys of each head.
    let check_push = AttnPush { n_keys: CHECK_KEYS, stride: N_KEYS, chunk_keys: CHUNK };
    let check_combine = CombinePush { n_chunks: 1, n_heads: N_HEADS };
    gpu.dispatch_pair_repeat(
        (&pa, bytemuck::bytes_of(&check_push), (1, N_HEADS, 1)),
        (&pc, bytemuck::bytes_of(&check_combine), (N_HEADS, 1, 1)),
        1,
    )?;
    let out = gpu.download(&by, (N_HEADS as usize * 128 * 4) as u64)?;
    let gpu_y: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let ref_y = cpu_attn(
        &kdata,
        &vdata,
        &q,
        CHECK_KEYS as usize,
        N_KEYS as usize,
        N_HEADS as usize,
    );
    let max_err = gpu_y
        .iter()
        .zip(ref_y.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_ref = ref_y.iter().fold(0.0f32, |a, x| a.max(x.abs()));
    let finite = gpu_y.iter().all(|x| x.is_finite());
    println!("gpu_y[0..8] = {:?}", &gpu_y[..8]);
    println!(
        "attn check ({CHECK_KEYS} keys x {N_HEADS} heads): max |gpu-cpu| = {max_err:.3e}, max|y| = {max_ref:.4}, finite = {finite}",
    );
    if !finite || max_err > 1e-4 {
        return Err(anyhow!(
            "attention correctness failed: max_err={max_err:.3e} finite={finite}"
        ));
    }

    let push = AttnPush { n_keys: N_KEYS, stride: N_KEYS, chunk_keys: CHUNK };
    let push_c = CombinePush { n_chunks, n_heads: N_HEADS };
    let groups_a = (n_chunks, N_HEADS, 1);
    let groups_c = (N_HEADS, 1, 1);
    gpu.dispatch_pair_repeat(
        (&pa, bytemuck::bytes_of(&push), groups_a),
        (&pc, bytemuck::bytes_of(&push_c), groups_c),
        1,
    )?;
    let secs = gpu.dispatch_pair_repeat(
        (&pa, bytemuck::bytes_of(&push), groups_a),
        (&pc, bytemuck::bytes_of(&push_c), groups_c),
        REPEATS,
    )?;
    let out = gpu.download(&by, (N_HEADS as usize * 128 * 4) as u64)?;
    let gpu_y: Vec<f32> = out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let finite = gpu_y.iter().all(|x| x.is_finite());
    let max_abs = gpu_y.iter().fold(0.0f32, |a, x| a.max(x.abs()));
    // Optional full-context check: exercises all chunks and the combine path.
    if std::env::var("ATTN_FULL_CHECK").is_ok() {
        let ref0 = cpu_attn(
            &kdata,
            &vdata,
            &q,
            N_KEYS as usize,
            N_KEYS as usize,
            1,
        );
        let err0 = gpu_y[..128]
            .iter()
            .zip(ref0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  full 500K head-0 check: max |gpu-cpu| = {err0:.3e}");
    }

    let bytes = N_KEYS as f64 * N_HEADS as f64 * 144.0;
    let gbs = bytes * REPEATS as f64 / secs / 1e9;
    let layer_ms = secs * 1e3 / REPEATS as f64;
    let secs_aa = gpu.dispatch_pair_repeat(
        (&pa, bytemuck::bytes_of(&push), groups_a),
        (&pa, bytemuck::bytes_of(&push), groups_a),
        REPEATS,
    )?;
    let scan_ms = secs_aa * 1e3 / (2.0 * REPEATS as f64);
    println!(
        "  KV scan {:.2} ms ({:.1} GB/s); serial with combine {:.2} ms ({:.1} GB/s)",
        scan_ms,
        bytes / scan_ms / 1e6,
        layer_ms,
        gbs
    );

    let layers_ms = layer_ms * 8.0;
    let kv_ms = 4.78 / gbs * 1000.0;
    println!(
        "q4 KV attention: {:.1} MiB K+V x {}, {:.2} ms/layer, {:.1} GB/s, max|y|={max_abs:.3} finite={finite}",
        bytes / (1u64 << 20) as f64,
        REPEATS,
        layer_ms,
        gbs,
    );
    println!(
        "  per-layer {:.3} GB; 8 full-attn layers = {:.3} GB -> {:.1} ms",
        bytes / 1e9,
        8.0 * bytes / 1e9,
        layers_ms
    );
    let pass = if kv_ms < 19.0 { "PASS" } else { "FAIL" };
    println!("  projected 500K q4 KV (4.78 GB): {kv_ms:.1} ms (target <19 ms: {pass})");
    Ok(layers_ms)
}

// ---------------------------------------------------------------------------
// Two-queue attention + expert overlap (2026-11-27)
//
// `inkling2_loop` builds every physical layer twice (n_passes=2), so the
// per-token expert read is 2 x the 0.453 GB active set and the dense read is
// ~1.7 GB. The expert command buffer below runs the five measured kernels
// twice; the one-pass numbers are kept only as a labeled upper bound.
// ---------------------------------------------------------------------------

const ATTN_KEYS: u32 = 500_000;
const ATTN_HEADS: u32 = 8;
const ATTN_CHUNK: u32 = 4096;
const ATTN_KEY_BYTES: usize = 72;
/// Full-attention visits per token (4 physical layers, 2 loop passes).
const ATTN_LAYERS: u32 = 8;
/// Expert kernels per pass.
const EXPERT_KERNELS: usize = 5;

#[allow(dead_code)]
struct AttnCtx {
    bk: Buf,
    bv: Buf,
    bq: Buf,
    bpa: Buf,
    bml: Buf,
    by: Buf,
    pa: Pipe,
    pc: Pipe,
    push: AttnPush,
    push_c: CombinePush,
    groups_a: (u32, u32, u32),
    groups_c: (u32, u32, u32),
}

/// Mirrors bench_attn's setup; kept separate so the committed attention
/// benchmark is untouched.
fn attn_setup(gpu: &Gpu) -> Result<AttnCtx> {
    let per_head = ATTN_KEYS as usize * ATTN_KEY_BYTES;
    let total = per_head * ATTN_HEADS as usize;
    let mut kdata = vec![0u8; total];
    let mut vdata = vec![0u8; total];
    let mut s: u32 = 0x9E37_79B9;
    for buf in [&mut kdata, &mut vdata] {
        for w in buf.chunks_mut(4) {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            w.copy_from_slice(&s.to_le_bytes());
        }
        for h in 0..ATTN_HEADS as usize {
            for kk in 0..ATTN_KEYS as usize {
                let base = (h * ATTN_KEYS as usize + kk) * ATTN_KEY_BYTES;
                for b in 0..4 {
                    let off = base + b * 18;
                    buf[off..off + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
                }
            }
        }
    }
    let q: Vec<f32> = (0..ATTN_HEADS as usize * 128)
        .map(|i| (((i * 37 + 11) % 401) as f32 - 200.0) / 100.0)
        .collect();

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let bk = gpu.create_buffer(total as u64, usage, false)?;
    let bv = gpu.create_buffer(total as u64, usage, false)?;
    let bq = gpu.create_buffer((q.len() * 4) as u64, usage, false)?;
    let n_chunks = (ATTN_KEYS + ATTN_CHUNK - 1) / ATTN_CHUNK;
    let bpa = gpu.create_buffer(
        (n_chunks as usize * ATTN_HEADS as usize * 128 * 4) as u64,
        usage,
        false,
    )?;
    let bml = gpu.create_buffer(
        (n_chunks as usize * ATTN_HEADS as usize * 2 * 4) as u64,
        usage,
        false,
    )?;
    let by = gpu.create_buffer((ATTN_HEADS as usize * 128 * 4) as u64, usage, false)?;
    gpu.upload(&bk, &kdata)?;
    gpu.upload(&bv, &vdata)?;
    gpu.upload(&bq, bytemuck::cast_slice(&q))?;

    let pa = gpu.pipe(ATTN_Q4_SPV, 5, 12)?;
    let pc = gpu.pipe(ATTN_COMBINE_SPV, 3, 8)?;
    gpu.bind(&pa, &[&bk, &bv, &bq, &bpa, &bml]);
    gpu.bind(&pc, &[&bpa, &bml, &by]);

    Ok(AttnCtx {
        bk,
        bv,
        bq,
        bpa,
        bml,
        by,
        pa,
        pc,
        push: AttnPush { n_keys: ATTN_KEYS, stride: ATTN_KEYS, chunk_keys: ATTN_CHUNK },
        push_c: CombinePush { n_chunks, n_heads: ATTN_HEADS },
        groups_a: (n_chunks, ATTN_HEADS, 1),
        groups_c: (ATTN_HEADS, 1, 1),
    })
}

struct ExpertCtx {
    pipes: Vec<Pipe>,
    bufs: Vec<Buf>,
    out_idx: Vec<usize>,
    pushes: Vec<GemvPush>,
    groups: Vec<(u32, u32, u32)>,
    names: Vec<&'static str>,
    rows: Vec<u32>,
    useful: Vec<f64>,
    padded: Vec<f64>,
}

fn wg_groups(rows: u32, rows_per_wg: u32) -> (u32, u32, u32) {
    let wg_rows = (rows + rows_per_wg - 1) / rows_per_wg;
    (wg_rows.min(65_535), (wg_rows + 65_534) / 65_535, 1)
}

/// Five measured expert kernels at the real per-type active row counts:
/// layers_of_type x 8 active experts x 2304 rows.
fn expert_setup(gpu: &Gpu) -> Result<ExpertCtx> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let mut ctx = ExpertCtx {
        pipes: Vec::new(),
        bufs: Vec::new(),
        out_idx: Vec::new(),
        pushes: Vec::new(),
        groups: Vec::new(),
        names: Vec::new(),
        rows: Vec::new(),
        useful: Vec::new(),
        padded: Vec::new(),
    };

    // IQ1_S gate/up: 6 layers, 52 B padded / 50 B useful per block.
    {
        const ROWS: u32 = 6 * 8 * 2304;
        const BLOCKS: u32 = 9;
        let n_u32 = ROWS as usize * BLOCKS as usize * 13;
        let mut w = vec![0u32; n_u32];
        let mut s: u32 = 0x1234_5678;
        for v in w.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = s;
        }
        for r in 0..ROWS as usize {
            for b in 0..BLOCKS as usize {
                w[(r * BLOCKS as usize + b) * 13] = 0x0000_3C00;
            }
        }
        let mut grid = vec![0u32; 2048 * 2];
        for v in grid.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = s;
        }
        let x = vec![1.0f32; BLOCKS as usize * 256];
        let y = vec![0.0f32; ROWS as usize];
        let bw = gpu.create_buffer((w.len() * 4) as u64, usage, false)?;
        let bg = gpu.create_buffer((grid.len() * 4) as u64, usage, false)?;
        let bx = gpu.create_buffer((x.len() * 4) as u64, usage, false)?;
        let by = gpu.create_buffer((y.len() * 4) as u64, usage, false)?;
        gpu.upload(&bw, bytemuck::cast_slice(&w))?;
        gpu.upload(&bg, bytemuck::cast_slice(&grid))?;
        gpu.upload(&bx, bytemuck::cast_slice(&x))?;
        gpu.upload(&by, bytemuck::cast_slice(&y))?;
        let pipe = gpu.pipe(IQ1S_GEMV_SPV, 4, 8)?;
        gpu.bind(&pipe, &[&bw, &bg, &bx, &by]);
        ctx.bufs.push(bw);
        ctx.bufs.push(bg);
        ctx.bufs.push(bx);
        ctx.bufs.push(by);
        ctx.out_idx.push(ctx.bufs.len() - 1);
        ctx.pipes.push(pipe);
        ctx.pushes.push(GemvPush { n_rows: ROWS, n_blocks: BLOCKS });
        ctx.groups.push(wg_groups(ROWS, 7));
        ctx.names.push("IQ1_S");
        ctx.rows.push(ROWS);
        ctx.useful.push(ROWS as f64 * 9.0 * 50.0);
        ctx.padded.push(ROWS as f64 * 9.0 * 52.0);
    }

    // Q2_0 down: 17 layers, 18 blocks of 64 values, 20 B padded / 18 B useful.
    {
        const ROWS: u32 = 17 * 8 * 2304;
        const BLOCKS: u32 = 18;
        let n_u32 = ROWS as usize * BLOCKS as usize * 5;
        let mut w = vec![0u32; n_u32];
        let mut s: u32 = 0x51ED_2701;
        for v in w.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = s;
        }
        for r in 0..ROWS as usize {
            for b in 0..BLOCKS as usize {
                let base = (r * BLOCKS as usize + b) * 5;
                w[base] = (w[base] & 0xFFFF_0000) | 0x0000_3C00;
            }
        }
        let x: Vec<f32> = (0..(BLOCKS * 64) as usize)
            .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let y = vec![0.0f32; ROWS as usize];
        let bw = gpu.create_buffer((w.len() * 4) as u64, usage, false)?;
        let bx = gpu.create_buffer((x.len() * 4) as u64, usage, false)?;
        let by = gpu.create_buffer((y.len() * 4) as u64, usage, false)?;
        gpu.upload(&bw, bytemuck::cast_slice(&w))?;
        gpu.upload(&bx, bytemuck::cast_slice(&x))?;
        gpu.upload(&by, bytemuck::cast_slice(&y))?;
        let pipe = gpu.pipe(Q2_0_GEMV_SPV, 3, 8)?;
        gpu.bind(&pipe, &[&bw, &bx, &by]);
        ctx.bufs.push(bw);
        ctx.bufs.push(bx);
        ctx.bufs.push(by);
        ctx.out_idx.push(ctx.bufs.len() - 1);
        ctx.pipes.push(pipe);
        ctx.pushes.push(GemvPush { n_rows: ROWS, n_blocks: BLOCKS });
        ctx.groups.push(wg_groups(ROWS, 3));
        ctx.names.push("Q2_0");
        ctx.rows.push(ROWS);
        ctx.useful.push(ROWS as f64 * 18.0 * 18.0);
        ctx.padded.push(ROWS as f64 * 18.0 * 20.0);
    }

    // IQ2_XXS / IQ2_XS / IQ2_S gate/up, real layer counts.
    for spec in &iq2_specs() {
        const BLOCKS: u32 = 9;
        let rows = spec.layers * 8 * 2304;
        let w = iq2_weights(spec, rows);
        let x = iq2_x();
        let y = vec![0.0f32; rows as usize];
        let grid_bytes: Vec<u8> = spec.grid.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bw = gpu.create_buffer(w.len() as u64, usage, false)?;
        let bg = gpu.create_buffer(grid_bytes.len() as u64, usage, false)?;
        let bs = gpu.create_buffer(128, usage, false)?;
        let bx = gpu.create_buffer((x.len() * 4) as u64, usage, false)?;
        let by = gpu.create_buffer((y.len() * 4) as u64, usage, false)?;
        gpu.upload(&bw, &w)?;
        gpu.upload(&bg, &grid_bytes)?;
        gpu.upload(&bs, &iq2_tables::KSIGNS_IQ2XS)?;
        gpu.upload(&bx, bytemuck::cast_slice(&x))?;
        gpu.upload(&by, bytemuck::cast_slice(&y))?;
        let pipe = gpu.pipe(spec.spv, 5, 8)?;
        gpu.bind(&pipe, &[&bw, &bg, &bs, &bx, &by]);
        ctx.bufs.push(bw);
        ctx.bufs.push(bg);
        ctx.bufs.push(bs);
        ctx.bufs.push(bx);
        ctx.bufs.push(by);
        ctx.out_idx.push(ctx.bufs.len() - 1);
        ctx.pipes.push(pipe);
        ctx.pushes.push(GemvPush { n_rows: rows, n_blocks: BLOCKS });
        ctx.groups.push(wg_groups(rows, 14));
        ctx.names.push(spec.name);
        ctx.rows.push(rows);
        ctx.useful.push(rows as f64 * 9.0 * spec.block_bytes as f64);
        ctx.padded.push(rows as f64 * 9.0 * (spec.block_u32 * 4) as f64);
    }

    Ok(ctx)
}

fn rec_attn(gpu: &Gpu, cmd: vk::CommandBuffer, ctx: &AttnCtx) {
    // Eight full-attention visits per token: 8 x 576 MB = 4.608 GB of KV.
    for _ in 0..ATTN_LAYERS {
        gpu.cmd_pipe(cmd, &ctx.pa, bytemuck::bytes_of(&ctx.push));
        gpu.cmd_dispatch(cmd, ctx.groups_a);
        gpu.cmd_barrier(cmd);
        gpu.cmd_pipe(cmd, &ctx.pc, bytemuck::bytes_of(&ctx.push_c));
        gpu.cmd_dispatch(cmd, ctx.groups_c);
        gpu.cmd_barrier(cmd);
    }
}

fn rec_experts(
    gpu: &Gpu,
    cmd: vk::CommandBuffer,
    ctx: &ExpertCtx,
    passes: u32,
    barriered: bool,
) {
    for _ in 0..passes {
        for i in 0..ctx.pipes.len() {
            gpu.cmd_pipe(cmd, &ctx.pipes[i], bytemuck::bytes_of(&ctx.pushes[i]));
            gpu.cmd_dispatch(cmd, ctx.groups[i]);
            if barriered {
                gpu.cmd_barrier(cmd);
            }
        }
    }
}

fn rec_one_expert(gpu: &Gpu, cmd: vk::CommandBuffer, ctx: &ExpertCtx, i: usize) {
    gpu.cmd_pipe(cmd, &ctx.pipes[i], bytemuck::bytes_of(&ctx.pushes[i]));
    gpu.cmd_dispatch(cmd, ctx.groups[i]);
    gpu.cmd_barrier(cmd);
}

fn download_f32(gpu: &Gpu, b: &Buf, n: usize) -> Result<Vec<f32>> {
    let out = gpu.download(b, (n * 4) as u64)?;
    Ok(out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn stats_ms(v: &[f64]) -> (f64, f64, f64) {
    let mean = v.iter().sum::<f64>() / v.len() as f64 * 1e3;
    let min = v.iter().cloned().fold(f64::MAX, f64::min) * 1e3;
    let max = v.iter().cloned().fold(f64::MIN, f64::max) * 1e3;
    (mean, min, max)
}

/// 0 attention alone, 1 experts 1 pass, 2 experts 2 passes, 3 concurrent 1
/// pass, 4 concurrent 2 passes, 5 serial 2 passes in one buffer, 6 interleaved
/// 2 passes in one buffer (attention scan, experts, barrier, combine).
fn overlap_run(
    gpu: &Gpu,
    attn: &AttnCtx,
    exp: &ExpertCtx,
    cfg: u8,
    fence0: vk::Fence,
    fence1: vk::Fence,
) -> Result<f64> {
    let c0 = gpu.cmd;
    let c1 = gpu.cmd1;
    match cfg {
        0 => {
            gpu.cmd_begin(c0)?;
            rec_attn(gpu, c0, attn);
            gpu.cmd_end(c0)?;
            unsafe { gpu.device.reset_fences(&[fence0])? };
            gpu.submit_wait(c0, fence0)
        }
        1 | 2 => {
            let passes = if cfg == 1 { 1 } else { 2 };
            gpu.cmd_begin(c0)?;
            rec_experts(gpu, c0, exp, passes, true);
            gpu.cmd_end(c0)?;
            unsafe { gpu.device.reset_fences(&[fence0])? };
            gpu.submit_wait(c0, fence0)
        }
        3 | 4 => {
            let passes = if cfg == 3 { 1 } else { 2 };
            gpu.cmd_begin(c0)?;
            rec_attn(gpu, c0, attn);
            gpu.cmd_end(c0)?;
            gpu.cmd_begin(c1)?;
            rec_experts(gpu, c1, exp, passes, true);
            gpu.cmd_end(c1)?;
            unsafe { gpu.device.reset_fences(&[fence0, fence1])? };
            gpu.submit_two(c0, c1, fence0, fence1)
        }
        5 => {
            gpu.cmd_begin(c0)?;
            rec_attn(gpu, c0, attn);
            gpu.cmd_barrier(c0);
            rec_experts(gpu, c0, exp, 2, true);
            gpu.cmd_end(c0)?;
            unsafe { gpu.device.reset_fences(&[fence0])? };
            gpu.submit_wait(c0, fence0)
        }
        6 => {
            gpu.cmd_begin(c0)?;
            // One queue, no barriers between independent work: each layer's
            // scan is followed by a slice of the 10 expert dispatches, then a
            // barrier and the combine. If the GPU co-runs dispatches, the
            // expert bytes fill the scan's spare bandwidth.
            let mut e = 0usize;
            for l in 0..ATTN_LAYERS {
                gpu.cmd_pipe(c0, &attn.pa, bytemuck::bytes_of(&attn.push));
                gpu.cmd_dispatch(c0, attn.groups_a);
                let upto = ((l as usize + 1) * EXPERT_KERNELS * 2) / ATTN_LAYERS as usize;
                while e < upto && e < EXPERT_KERNELS * 2 {
                    let i = e % EXPERT_KERNELS;
                    gpu.cmd_pipe(c0, &exp.pipes[i], bytemuck::bytes_of(&exp.pushes[i]));
                    gpu.cmd_dispatch(c0, exp.groups[i]);
                    e += 1;
                }
                gpu.cmd_barrier(c0);
                gpu.cmd_pipe(c0, &attn.pc, bytemuck::bytes_of(&attn.push_c));
                gpu.cmd_dispatch(c0, attn.groups_c);
                gpu.cmd_barrier(c0);
            }
            while e < EXPERT_KERNELS * 2 {
                let i = e % EXPERT_KERNELS;
                gpu.cmd_pipe(c0, &exp.pipes[i], bytemuck::bytes_of(&exp.pushes[i]));
                gpu.cmd_dispatch(c0, exp.groups[i]);
                e += 1;
            }
            gpu.cmd_end(c0)?;
            unsafe { gpu.device.reset_fences(&[fence0])? };
            gpu.submit_wait(c0, fence0)
        }
        7 => {
            // Two small independent expert kernels, disjoint buffers: q0 runs
            // IQ1_S, q1 runs Q2_0. If this serializes too, the queue pair is
            // the limit, not attention monopolizing the CUs.
            gpu.cmd_begin(c0)?;
            rec_one_expert(gpu, c0, exp, 0);
            gpu.cmd_end(c0)?;
            gpu.cmd_begin(c1)?;
            rec_one_expert(gpu, c1, exp, 1);
            gpu.cmd_end(c1)?;
            unsafe { gpu.device.reset_fences(&[fence0, fence1])? };
            gpu.submit_two(c0, c1, fence0, fence1)
        }
        8 => {
            // Serial control for cfg 7.
            gpu.cmd_begin(c0)?;
            rec_one_expert(gpu, c0, exp, 0);
            rec_one_expert(gpu, c0, exp, 1);
            gpu.cmd_end(c0)?;
            unsafe { gpu.device.reset_fences(&[fence0])? };
            gpu.submit_wait(c0, fence0)
        }
        _ => unreachable!(),
    }
}

fn bench_overlap(gpu: &Gpu) -> Result<()> {
    const N: usize = 7;
    let attn = attn_setup(gpu)?;
    let exp = expert_setup(gpu)?;
    let useful: f64 = exp.useful.iter().sum();
    let padded: f64 = exp.padded.iter().sum();

    println!("expert path (real per-type active rows, one pass):");
    for i in 0..exp.pipes.len() {
        println!(
            "  {:<8} {:>7} rows  {:7.1} MB useful / {:7.1} MB read  grid {:?}",
            exp.names[i],
            exp.rows[i],
            exp.useful[i] / 1e6,
            exp.padded[i] / 1e6,
            exp.groups[i]
        );
    }
    println!(
        "  one pass {:.1} MB useful / {:.1} MB read; NVFP4 (no kernel) +{:.1} MB useful per pass",
        useful / 1e6,
        padded / 1e6,
        83.61
    );
    println!(
        "  two passes {:.1} MB useful / {:.1} MB read; with NVFP4 ~0.906 GB active",
        2.0 * useful / 1e6,
        2.0 * padded / 1e6
    );

    let fence0 = unsafe { gpu.device.create_fence(&vk::FenceCreateInfo::default(), None)? };
    let fence1 = unsafe { gpu.device.create_fence(&vk::FenceCreateInfo::default(), None)? };

    // Warm every configuration once.
    for cfg in 0..9u8 {
        let _ = overlap_run(gpu, &attn, &exp, cfg, fence0, fence1)?;
    }

    let mut a = Vec::new();
    let mut e1 = Vec::new();
    let mut e2 = Vec::new();
    let mut c1 = Vec::new();
    let mut c2 = Vec::new();
    let mut ser = Vec::new();
    let mut inter = Vec::new();
    let mut pair_c = Vec::new();
    let mut pair_s = Vec::new();
    for _ in 0..N {
        a.push(overlap_run(gpu, &attn, &exp, 0, fence0, fence1)?);
        e1.push(overlap_run(gpu, &attn, &exp, 1, fence0, fence1)?);
        e2.push(overlap_run(gpu, &attn, &exp, 2, fence0, fence1)?);
        c1.push(overlap_run(gpu, &attn, &exp, 3, fence0, fence1)?);
        c2.push(overlap_run(gpu, &attn, &exp, 4, fence0, fence1)?);
        ser.push(overlap_run(gpu, &attn, &exp, 5, fence0, fence1)?);
        inter.push(overlap_run(gpu, &attn, &exp, 6, fence0, fence1)?);
        pair_c.push(overlap_run(gpu, &attn, &exp, 7, fence0, fence1)?);
        pair_s.push(overlap_run(gpu, &attn, &exp, 8, fence0, fence1)?);
    }

    let (a_m, a_lo, a_hi) = stats_ms(&a);
    let (e1_m, e1_lo, e1_hi) = stats_ms(&e1);
    let (e2_m, e2_lo, e2_hi) = stats_ms(&e2);
    let (c1_m, c1_lo, c1_hi) = stats_ms(&c1);
    let (c2_m, c2_lo, c2_hi) = stats_ms(&c2);
    let (ser_m, ser_lo, ser_hi) = stats_ms(&ser);
    let (int_m, int_lo, int_hi) = stats_ms(&inter);
    let (pc_m, pc_lo, pc_hi) = stats_ms(&pair_c);
    let (ps_m, ps_lo, ps_hi) = stats_ms(&pair_s);

    println!();
    println!("timings ({N} runs each, mean [min..max] ms):");
    println!("  attention alone                       {a_m:6.2}  [{a_lo:6.2}..{a_hi:6.2}]");
    println!("  experts 1 pass, barriered             {e1_m:6.2}  [{e1_lo:6.2}..{e1_hi:6.2}]");
    println!("  experts 2 passes, barriered           {e2_m:6.2}  [{e2_lo:6.2}..{e2_hi:6.2}]");
    println!("  concurrent 1 pass (q0/q1)             {c1_m:6.2}  [{c1_lo:6.2}..{c1_hi:6.2}]");
    println!("  concurrent 2 passes (q0/q1)           {c2_m:6.2}  [{c2_lo:6.2}..{c2_hi:6.2}]");
    println!("  serial 2 passes, one cmd + barrier    {ser_m:6.2}  [{ser_lo:6.2}..{ser_hi:6.2}]");
    println!("  interleaved 2 passes, one queue       {int_m:6.2}  [{int_lo:6.2}..{int_hi:6.2}]");
    println!(
        "  expert 2-pass rate {:.1} GB/s read (padded, 2 x {:.1} MB)",
        2.0 * padded / (e2_m / 1e3) / 1e9,
        padded / 1e6
    );
    println!(
        "  queue-pair diagnostic (IQ1_S on q0, Q2_0 on q1, disjoint buffers): concurrent {pc_m:.2} [{pc_lo:.2}..{pc_hi:.2}] vs serial {ps_m:.2} [{ps_lo:.2}..{ps_hi:.2}] -> {:.0}% of serial",
        pc_m / ps_m * 100.0
    );

    let eff2 = (a_m + e2_m - c2_m) / e2_m * 100.0;
    let eff1 = (a_m + e1_m - c1_m) / e1_m * 100.0;
    println!();
    println!("overlap efficiency (attn + experts - concurrent) / experts:");
    println!("  two passes (corrected): {eff2:5.1}%   (serial {ser_m:.2} ms, concurrent {c2_m:.2} ms)");
    println!("  one pass (upper bound): {eff1:5.1}%   (serial {:.2} ms, concurrent {c1_m:.2} ms)",
             a_m + e1_m);
    println!(
        "  aggregate bandwidth: attention {:.1} GB/s, experts {:.1} GB/s, concurrent {:.1} GB/s",
        4.608 / (a_m / 1e3),
        2.0 * padded / 1e9 / (e2_m / 1e3),
        (4.608 + 2.0 * padded / 1e9) / (c2_m / 1e3)
    );

    // Verify that co-running did not corrupt either output.
    unsafe {
        gpu.device.queue_wait_idle(gpu.queue)?;
        gpu.device.queue_wait_idle(gpu.queue1)?;
    }
    let _ = overlap_run(gpu, &attn, &exp, 0, fence0, fence1)?;
    let ya_serial = download_f32(gpu, &attn.by, ATTN_HEADS as usize * 128)?;
    let _ = overlap_run(gpu, &attn, &exp, 2, fence0, fence1)?;
    let mut ye_serial = Vec::new();
    for i in 0..exp.pipes.len() {
        ye_serial.push(download_f32(
            gpu,
            &exp.bufs[exp.out_idx[i]],
            exp.rows[i] as usize,
        )?);
    }
    let _ = overlap_run(gpu, &attn, &exp, 4, fence0, fence1)?;
    let ya_conc = download_f32(gpu, &attn.by, ATTN_HEADS as usize * 128)?;
    let mut ye_conc = Vec::new();
    for i in 0..exp.pipes.len() {
        ye_conc.push(download_f32(
            gpu,
            &exp.bufs[exp.out_idx[i]],
            exp.rows[i] as usize,
        )?);
    }
    let _ = overlap_run(gpu, &attn, &exp, 6, fence0, fence1)?;
    let ya_int = download_f32(gpu, &attn.by, ATTN_HEADS as usize * 128)?;
    let mut ye_int = Vec::new();
    for i in 0..exp.pipes.len() {
        ye_int.push(download_f32(
            gpu,
            &exp.bufs[exp.out_idx[i]],
            exp.rows[i] as usize,
        )?);
    }

    println!();
    println!("output checks (serial vs concurrent / serial vs interleaved):");
    println!(
        "  attention   max|diff| {:.2e} / {:.2e}   finite={}",
        max_abs_diff(&ya_serial, &ya_conc),
        max_abs_diff(&ya_serial, &ya_int),
        ya_conc.iter().chain(ya_int.iter()).all(|v| v.is_finite())
    );
    let mut checks_ok = true;
    for i in 0..exp.pipes.len() {
        let d1 = max_abs_diff(&ye_serial[i], &ye_conc[i]);
        let d2 = max_abs_diff(&ye_serial[i], &ye_int[i]);
        let finite = ye_conc[i]
            .iter()
            .chain(ye_int[i].iter())
            .all(|v| v.is_finite());
        checks_ok &= finite;
        println!(
            "  {:<8}    max|diff| {:.2e} / {:.2e}   finite={finite}",
            exp.names[i], d1, d2
        );
    }
    if !checks_ok {
        return Err(anyhow!("concurrent expert output is not finite"));
    }

    // Projection. The loop builds every layer twice: 2 x 0.453 GB experts and
    // ~1.7 GB dense per token. NVFP4 has no kernel; use its 2-pass estimate.
    let nvfp4_2p_ms = 2.0 * 83.61e6 / 120.0 / 1e9 * 1000.0;
    let dense_gb = 1.7;
    let dense_ms = dense_gb / 300.0 * 1000.0;
    let cold_ms = 0.19 / 12.5 * 1000.0;
    let gpu_ms = c2_m + nvfp4_2p_ms + dense_ms;
    let serial_all_ms = a_m + e2_m + nvfp4_2p_ms + dense_ms;
    let byte_gb = 4.608 + 0.906 + dense_gb;
    let byte_ms = byte_gb / 255.0 * 1000.0;

    println!();
    println!("projection (n_passes=2, per token):");
    println!("  NVFP4 (no kernel): 2 x 0.0836 GB at ~120 GB/s = {nvfp4_2p_ms:.2} ms (estimate)");
    println!("  dense: {dense_gb:.2} GB at ~300 GB/s = {dense_ms:.2} ms (estimate)");
    println!(
        "  serial: attention {a_m:.2} + experts {e2_m:.2} + NVFP4 {nvfp4_2p_ms:.2} + dense {dense_ms:.2} = {serial_all_ms:.2} ms -> {:.2} tok/s",
        1000.0 / serial_all_ms
    );
    println!(
        "  measured concurrent 5 kernels {c2_m:.2} + NVFP4 {nvfp4_2p_ms:.2} + dense {dense_ms:.2} = {gpu_ms:.2} ms -> {:.2} tok/s",
        1000.0 / gpu_ms
    );
    println!(
        "  same without NVFP4: {c:.2} ms -> {t:.2} tok/s",
        c = c2_m + dense_ms,
        t = 1000.0 / (c2_m + dense_ms)
    );
    println!(
        "  best interleaved: {int_m:.2} + NVFP4 {nvfp4_2p_ms:.2} + dense {dense_ms:.2} = {:.2} ms -> {:.2} tok/s",
        int_m + nvfp4_2p_ms + dense_ms,
        1000.0 / (int_m + nvfp4_2p_ms + dense_ms)
    );
    println!(
        "  cold {cold_ms:.1} ms hidden under the GPU path: {:.2} tok/s",
        1000.0 / gpu_ms.max(cold_ms)
    );
    println!(
        "  byte budget {byte_gb:.2} GB @ 255 GB/s = {byte_ms:.2} ms -> {:.2} tok/s (perfect-overlap bound, not achieved)",
        1000.0 / byte_ms
    );
    println!(
        "  one-pass upper bound: concurrent {c1_m:.2} + dense {dense_ms:.2} = {:.2} ms -> {:.2} tok/s (invalid for n_passes=2)",
        c1_m + dense_ms,
        1000.0 / (c1_m + dense_ms)
    );
    println!();
    if eff2.abs() < 10.0 {
        println!(
            "VERDICT: no meaningful overlap. Two queues measure {c2_m:.2} ms vs {ser_m:.2} ms serial ({eff2:+.1}%); the interleaved single queue is {int_m:.2} ms; the small-kernel pair is {:.0}% of its serial control. The two queue submissions are effectively serialized (driver/hardware); expert GEMV work is not hidden under attention.",
            pc_m / ps_m * 100.0
        );
    } else {
        println!("VERDICT: partial overlap, efficiency {eff2:.1}%.");
    }

    unsafe {
        gpu.device.destroy_fence(fence0, None);
        gpu.device.destroy_fence(fence1, None);
    }
    Ok(())
}

fn cpu_dot_q4(key: &[u8], q: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for b in 0..4 {
        let mut blk = [0.0f32; 32];
        dequant_q4(&key[b * 18..], &mut blk);
        for j in 0..32 {
            s += blk[j] * q[b * 32 + j];
        }
    }
    s
}

fn cpu_q2_score(key: &[u8], q: &[f32]) -> f32 {
    let mut vals = [0.0f32; 128];
    for b in 0..4 {
        let mut blk = [0.0f32; 32];
        dequant_q4(&key[b * 18..], &mut blk);
        vals[b * 32..(b + 1) * 32].copy_from_slice(&blk);
    }
    let mut amax = 0.0f32;
    for v in vals.iter() { amax = amax.max(v.abs()); }
    let step = if amax > 0.0 { amax / 1.5 } else { 1.0 };
    let mut s = 0.0f32;
    for i in 0..128 {
        let qv = ((vals[i] / step + 1.5).round()).clamp(0.0, 3.0);
        s += (qv - 1.5) * step * q[i];
    }
    s
}

/// Dense CPU reference over the same q4 bytes: k/v are [kv][key][72].
fn cpu_attn_bias(
    k: &[u8],
    v: &[u8],
    q: &[f32],
    btab: &[f32],
    idxrow: &[i32],
    n_keys: usize,
) -> Vec<f32> {
    let nh = 24usize;
        let mut out = vec![0.0f32; nh * 128];
    for h in 0..nh {
        let kv = h / 3;
        let mut scores = vec![0.0f32; n_keys];
        let mut m = f32::NEG_INFINITY;
        for j in 0..n_keys {
            let kb = (kv * n_keys + j) * 72;
            let mut s = cpu_dot_q4(&k[kb..kb + 72], &q[h * 128..h * 128 + 128]);
            if !btab.is_empty() {
                s += btab[h * 1025 + idxrow[j] as usize];
            }
            scores[j] = s;
            m = m.max(s);
        }
        let mut l = 0.0f32;
        let mut acc = vec![0.0f32; 128];
        let mut blk = [0.0f32; 32];
        for j in 0..n_keys {
            let w = (scores[j] - m).exp();
            l += w;
            let vb = (kv * n_keys + j) * 72;
            for b in 0..4 {
                dequant_q4(&v[vb + b * 18..], &mut blk);
                for d in 0..32 {
                    acc[b * 32 + d] += w * blk[d];
                }
            }
        }
        for d in 0..128 {
            out[h * 128 + d] = acc[d] / l;
        }
    }
    out
}

fn timed_chain(
    gpu: &Gpu,
    stages: &[(&Pipe, &[u8], (u32, u32, u32))],
    repeats: u32,
) -> Result<f64> {
    unsafe {
        gpu.device.begin_command_buffer(
            gpu.cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        for _ in 0..repeats {
            for (i, (p, push, groups)) in stages.iter().enumerate() {
                gpu.device
                    .cmd_bind_pipeline(gpu.cmd, vk::PipelineBindPoint::COMPUTE, p.pipeline);
                gpu.device.cmd_bind_descriptor_sets(
                    gpu.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    p.layout,
                    0,
                    &[p.set],
                    &[],
                );
                gpu.device.cmd_push_constants(
                    gpu.cmd,
                    p.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
                gpu.device.cmd_dispatch(gpu.cmd, groups.0, groups.1, groups.2);
                if i + 1 < stages.len() {
                    let mb = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_READ);
                    gpu.device.cmd_pipeline_barrier(
                        gpu.cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[mb],
                        &[],
                        &[],
                    );
                }
            }
        }
        gpu.device.end_command_buffer(gpu.cmd)?;
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&gpu.cmd));
        let start = Instant::now();
        gpu.device.queue_submit(gpu.queue, &[submit], vk::Fence::null())?;
        gpu.device.queue_wait_idle(gpu.queue)?;
        Ok(start.elapsed().as_secs_f64())
    }
}

fn bench_sparse_real(gpu: &Gpu, dir: &str) -> Result<()> {
    const NKV: u32 = 8;
    const NH: u32 = 24;
    const NBLOCKS: u32 = 64;
    const NSEL: u32 = 256;

    let qf = read_f32_bin(&format!("{dir}/q.bin"))?;
    let bf = read_f32_bin(&format!("{dir}/bias.bin"))?;
    let ib = read_i32_bin(&format!("{dir}/index.bin"))?;
    let mb = read_f16_bin(&format!("{dir}/mask.bin"))?;
    let meta = std::fs::read_to_string(format!("{dir}/meta.txt"))?;
    let mut scale = 0.0f32;
    for line in meta.lines() {
        if let Some(v) = line.strip_prefix("kq_scale=") {
            scale = v.parse()?;
        }
    }
    let nt = qf.len() / (128 * 24);
    let nkv_t = ib.len() / nt;
    let t = nt - 1;
    let mut n_valid = 0usize;
    for j in 0..nkv_t {
        if mb[j + t * nkv_t].is_finite() {
            n_valid += 1;
        }
    }
    let n_keys = n_valid as u32;

    let kb = std::fs::read(format!("{dir}/k.bin"))?;
    let vb = std::fs::read(format!("{dir}/v.bin"))?;
    let mut k_t = vec![0u8; n_valid * NKV as usize * 72];
    let mut v_t = vec![0u8; n_valid * NKV as usize * 72];
    for key in 0..n_valid {
        for kv in 0..NKV as usize {
            let src = (key * NKV as usize + kv) * 72;
            let dst = (kv * n_valid + key) * 72;
            k_t[dst..dst + 72].copy_from_slice(&kb[src..src + 72]);
            v_t[dst..dst + 72].copy_from_slice(&vb[src..src + 72]);
        }
    }

    // last query's q, bias row and index row
    let mut q = vec![0.0f32; 24 * 128];
    for h in 0..24 {
        for d in 0..128 {
            q[h * 128 + d] = qf[d + 128 * h + 128 * 24 * t];
        }
    }
    let mut btab_host = vec![0.0f32; 24 * 1025];
    for h in 0..24 {
        for e in 0..1025 {
            btab_host[h * 1025 + e] = bf[e + 1025 * h + 1025 * 24 * t];
        }
    }
    let idxrow: Vec<i32> = (0..n_valid).map(|j| ib[j + nkv_t * t]).collect();

    println!("real dump: il from meta, nt={nt}, n_kv_tensor={nkv_t}, valid={n_valid}, scale={scale:.8}");

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let bk = gpu.create_buffer((n_valid * NKV as usize * 72) as u64, usage, false)?;
    let bv = gpu.create_buffer((n_valid * NKV as usize * 72) as u64, usage, false)?;
    let bq = gpu.create_buffer((q.len() * 4) as u64, usage, false)?;
    let bidx = gpu.create_buffer((idxrow.len() * 4) as u64, usage, false)?;
    let btab = gpu.create_buffer((btab_host.len() * 4) as u64, usage, false)?;
    let bq2 = gpu.create_buffer((n_valid * NKV as usize * 32) as u64, usage, false)?;
    let bsc = gpu.create_buffer((n_valid * NKV as usize * 4) as u64, usage, false)?;
    let bcand = (NH * NBLOCKS * 32) as u64;
    let bcs = gpu.create_buffer(bcand * 4, usage, false)?;
    let bci = gpu.create_buffer(bcand * 4, usage, false)?;
    let bsel = gpu.create_buffer((NH * NSEL) as u64 * 4, usage, false)?;
    let by = gpu.create_buffer((NH * 128) as u64 * 4, usage, false)?;
    gpu.upload(&bk, &k_t)?;
    gpu.upload(&bv, &v_t)?;
    gpu.upload(&bq, bytemuck::cast_slice(&q))?;
    gpu.upload(&bidx, bytemuck::cast_slice(&idxrow))?;
    gpu.upload(&btab, bytemuck::cast_slice(&btab_host))?;

    let p_build = gpu.pipe(KV_Q2_BUILD_SPV, 3, 4)?;
    let p_search = gpu.pipe(ATTN_SEARCH_SPV, 7, 20)?;
    let p_rerank = gpu.pipe(ATTN_RERANK_SPV, 7, 20)?;
    let p_sparse = gpu.pipe(ATTN_SPARSE_SPV, 7, 16)?;
    gpu.bind(&p_build, &[&bk, &bq2, &bsc]);
    gpu.bind(&p_search, &[&bq2, &bsc, &bq, &bidx, &btab, &bcs, &bci]);
    gpu.bind(&p_rerank, &[&bcs, &bci, &bk, &bq, &bidx, &btab, &bsel]);
    gpu.bind(&p_sparse, &[&bk, &bv, &bq, &bsel, &bidx, &btab, &by]);

    let block_keys = (n_keys + NBLOCKS - 1) / NBLOCKS;
    let push_build = Q2BuildPush { n_keys };
    let push_search = SearchPush { n_keys, block_keys, n_blocks: NBLOCKS, has_bias: 1, scale };
    let push_rerank = RerankPush { n_keys, n_blocks: NBLOCKS, n_sel: NSEL, has_bias: 1, scale };
    let push_sparse = SparsePush { n_keys, n_sel: NSEL, has_bias: 1, scale };

    let t_build = gpu.dispatch_barrier_repeat(&p_build, bytemuck::bytes_of(&push_build),
        ((n_keys + 255) / 256, NKV, 1), 3)? / 3.0;
    let t_search = gpu.dispatch_barrier_repeat(&p_search, bytemuck::bytes_of(&push_search),
        (NBLOCKS, NKV, 1), 10)? / 10.0;
    let t_rerank = gpu.dispatch_barrier_repeat(&p_rerank, bytemuck::bytes_of(&push_rerank),
        (NH, 1, 1), 10)? / 10.0;
    let t_sparse = gpu.dispatch_barrier_repeat(&p_sparse, bytemuck::bytes_of(&push_sparse),
        (NH, 1, 1), 10)? / 10.0;
    let t_chain = timed_chain(gpu, &[
        (&p_search, bytemuck::bytes_of(&push_search), (NBLOCKS, NKV, 1)),
        (&p_rerank, bytemuck::bytes_of(&push_rerank), (NH, 1, 1)),
        (&p_sparse, bytemuck::bytes_of(&push_sparse), (NH, 1, 1)),
    ], 10)? / 10.0;

    // run once and check against the dense CPU reference
    timed_chain(gpu, &[
        (&p_search, bytemuck::bytes_of(&push_search), (NBLOCKS, NKV, 1)),
        (&p_rerank, bytemuck::bytes_of(&push_rerank), (NH, 1, 1)),
        (&p_sparse, bytemuck::bytes_of(&push_sparse), (NH, 1, 1)),
    ], 1)?;
    let yb = gpu.download(&by, (NH * 128) as u64 * 4)?;
    let y: Vec<f32> = yb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let selb = gpu.download(&bsel, (NH * NSEL) as u64 * 4)?;
    let sel: Vec<u32> = selb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();

    println!("timings (1 visit, {n_keys} keys): build {:.3} ms, search {:.3} ms ({:.1} GB/s), rerank {:.3} ms, sparse {:.3} ms, chain {:.3} ms",
        t_build * 1e3, t_search * 1e3,
        (n_keys as f64 * 8.0 * 36.0) / t_search / 1e9,
        t_rerank * 1e3, t_sparse * 1e3, t_chain * 1e3);
    println!("  q2 bytes/visit {:.1} MB, 8 visits chain = {:.2} ms", n_keys as f64 * 8.0 * 36.0 / 1e6, t_chain * 1e3 * 8.0);
    println!("  selected {NSEL}/{n_keys} keys per head (fraction {:.5})", NSEL as f64 / n_keys as f64);

    // CPU reference: dense over all keys with bias
    println!("cpu dense reference over {n_keys} keys...");
    let t0 = Instant::now();
    let refy = cpu_attn_bias(&k_t, &v_t, &q, &btab_host, &idxrow, n_valid);
    println!("  cpu {:.1} s", t0.elapsed().as_secs_f64());
    let max_err = y.iter().zip(refy.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (a, b) in y.iter().zip(refy.iter()) {
        num += ((a - b) as f64).powi(2);
        den += (*b as f64).powi(2);
    }
    println!("gpu sparse vs cpu dense: max|diff|={max_err:.3e} rel_l2={:.3e}", (num / den).sqrt());

    // exact top-256 recall of the GPU selection
    let mut scores = vec![0.0f32; n_valid];
    // recompute from the same bytes for head 0 only to keep the check cheap
    let mut exact = vec![(0.0f32, 0u32); n_valid];
    let mut checked = 0.0f64;
    for h in 0..NH as usize {
        let kv = h / 3;
        for j in 0..n_valid {
            let mut s = cpu_dot_q4(&k_t[(kv * n_valid + j) * 72..][..72], &q[h * 128..h * 128 + 128]) * scale;
            s += btab_host[h * 1025 + idxrow[j] as usize];
            exact[j] = (s, j as u32);
        }
        exact.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let top: std::collections::HashSet<u32> = exact.iter().take(NSEL as usize).map(|x| x.1).collect();
        let hit = sel[h * NSEL as usize..(h + 1) * NSEL as usize].iter().filter(|k| top.contains(k)).count();
        checked += hit as f64 / NSEL as f64;
        if h == 0 {
            let rank: std::collections::HashMap<u32, usize> =
                exact.iter().enumerate().map(|(i, x)| (x.1, i)).collect();
            let ranks: Vec<usize> = sel[0..8].iter().map(|k| *rank.get(k).unwrap_or(&999999)).collect();
            let j0 = exact[0].1 as usize;
            let q2top = cpu_q2_score(&k_t[(kv * n_valid + j0) * 72..][..72], &q[0..128]) * scale
                + btab_host[idxrow[j0] as usize];
            println!("  head0 exact top key {j0} score {:.4} q2score {q2top:.4}", exact[0].0);
            for (i, &k) in sel[0..8].iter().enumerate() {
                let j = k as usize;
                let q2s = cpu_q2_score(&k_t[(kv * n_valid + j) * 72..][..72], &q[0..128]) * scale
                    + btab_host[idxrow[j] as usize];
                let exs = exact[rank.get(&k).copied().unwrap_or(0)].0;
                println!("   sel{i} key {j} rank {} exact {exs:.4} q2score {q2s:.4}", ranks[i]);
            }
        }
    }
    println!("  selection recall vs exact top-{NSEL}: {:.4}", checked / NH as f64);
    let _ = scores;
    Ok(())
}

fn read_f32_bin(path: &str) -> Result<Vec<f32>> {
    let b = std::fs::read(path)?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}
fn read_i32_bin(path: &str) -> Result<Vec<i32>> {
    let b = std::fs::read(path)?;
    Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}
fn read_f16_bin(path: &str) -> Result<Vec<f32>> {
    let b = std::fs::read(path)?;
    Ok(b.chunks_exact(2).map(|c| half_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
}

fn bench_sparse(gpu: &Gpu) -> Result<()> {
    const NKV: u32 = 8;
    const NH: u32 = 24;
    const NBLOCKS: u32 = 64;
    const NSEL: u32 = 256;
    const KEY_BYTES: usize = 72;

    let n_keys: u32 = std::env::var("SPARSE_KEYS").ok().and_then(|s| s.parse().ok()).unwrap_or(500_000);
    let nsel_override: Option<u32> = std::env::var("SPARSE_NSEL").ok().and_then(|s| s.parse().ok());
    let per_head = n_keys as usize * KEY_BYTES;
    let total = per_head * NKV as usize;
    let mut kdata = vec![0u8; total];
    let mut vdata = vec![0u8; total];
    let mut s: u32 = 0x9E37_79B9;
    for buf in [&mut kdata, &mut vdata] {
        for w in buf.chunks_mut(4) {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            w.copy_from_slice(&s.to_le_bytes());
        }
        for h in 0..NKV as usize {
            for kk in 0..n_keys as usize {
                let base = (h * n_keys as usize + kk) * KEY_BYTES;
                for b in 0..4 {
                    let off = base + b * 18;
                    buf[off..off + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
                }
            }
        }
    }
    let q: Vec<f32> = (0..NH as usize * 128)
        .map(|i| (((i * 37 + 11) % 401) as f32 - 200.0) / 100.0)
        .collect();

    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let bk = gpu.create_buffer(total as u64, usage, false)?;
    let bv = gpu.create_buffer(total as u64, usage, false)?;
    let bq = gpu.create_buffer((q.len() * 4) as u64, usage, false)?;
    let bdummy = gpu.create_buffer(4, usage, false)?;
    let bq2 = gpu.create_buffer((n_keys as usize * NKV as usize * 32) as u64, usage, false)?;
    let bsc = gpu.create_buffer((n_keys as usize * NKV as usize * 4) as u64, usage, false)?;
    let bcand = (NH * NBLOCKS * 32) as u64;
    let bcs = gpu.create_buffer(bcand * 4, usage, false)?;
    let bci = gpu.create_buffer(bcand * 4, usage, false)?;
    let bsel = gpu.create_buffer((NH * nsel_override.unwrap_or(NSEL)) as u64 * 4, usage, false)?;
    let by = gpu.create_buffer((NH * 128) as u64 * 4, usage, false)?;
    gpu.upload(&bk, &kdata)?;
    gpu.upload(&bv, &vdata)?;
    gpu.upload(&bq, bytemuck::cast_slice(&q))?;

    let p_build = gpu.pipe(KV_Q2_BUILD_SPV, 3, 4)?;
    let p_search = gpu.pipe(ATTN_SEARCH_SPV, 7, 20)?;
    let p_rerank = gpu.pipe(ATTN_RERANK_SPV, 7, 20)?;
    let p_sparse = gpu.pipe(ATTN_SPARSE_SPV, 7, 16)?;
    gpu.bind(&p_build, &[&bk, &bq2, &bsc]);
    gpu.bind(&p_search, &[&bq2, &bsc, &bq, &bdummy, &bdummy, &bcs, &bci]);
    gpu.bind(&p_rerank, &[&bcs, &bci, &bk, &bq, &bdummy, &bdummy, &bsel]);
    gpu.bind(&p_sparse, &[&bk, &bv, &bq, &bsel, &bdummy, &bdummy, &by]);

    if let Some(nsel) = nsel_override {
        let spread = std::env::var("SPARSE_NSEL_STRIDE").ok().as_deref() != Some("0");
        let mut selhost = vec![0u32; NH as usize * nsel as usize];
        for h in 0..NH as usize {
            for c in 0..nsel as usize {
                let base = c as u64 * n_keys as u64 / nsel as u64;
                let key = if spread {
                    (base + (h as u64 * 17) % (n_keys as u64 / nsel as u64).max(1)) % n_keys as u64
                } else {
                    base
                };
                selhost[h * nsel as usize + c] = key as u32;
            }
        }
        gpu.upload(&bsel, bytemuck::cast_slice(&selhost))?;
        let push = SparsePush { n_keys, n_sel: nsel, has_bias: 0, scale: 1.0 };
        let t = gpu.dispatch_barrier_repeat(&p_sparse, bytemuck::bytes_of(&push), (NH, 1, 1), 5)? / 5.0;
        let bytes = NH as f64 * nsel as f64 * 144.0;
        println!("selected-budget timing: {nsel} keys/head (fraction {:.4}), spread={spread}", nsel as f64 / n_keys as f64);
        println!("  sparse attention {:.3} ms/layer, {:.1} MB/layer, {:.1} GB/s", t * 1e3, bytes / 1e6, bytes / t / 1e9);
        println!("  8 visits {:.2} ms", t * 8.0 * 1e3);
        return Ok(());
    }

    let block_keys = (n_keys + NBLOCKS - 1) / NBLOCKS;
    let push_build = Q2BuildPush { n_keys };
    let push_search = SearchPush { n_keys, block_keys, n_blocks: NBLOCKS, has_bias: 0, scale: 1.0 };
    let push_rerank = RerankPush { n_keys, n_blocks: NBLOCKS, n_sel: NSEL, has_bias: 0, scale: 1.0 };
    let push_sparse = SparsePush { n_keys, n_sel: NSEL, has_bias: 0, scale: 1.0 };

    let t_build = gpu.dispatch_barrier_repeat(&p_build, bytemuck::bytes_of(&push_build),
        ((n_keys + 255) / 256, NKV, 1), 3)? / 3.0;
    let t_search = gpu.dispatch_barrier_repeat(&p_search, bytemuck::bytes_of(&push_search),
        (NBLOCKS, NKV, 1), 10)? / 10.0;
    let t_rerank = gpu.dispatch_barrier_repeat(&p_rerank, bytemuck::bytes_of(&push_rerank),
        (NH, 1, 1), 10)? / 10.0;
    let t_sparse = gpu.dispatch_barrier_repeat(&p_sparse, bytemuck::bytes_of(&push_sparse),
        (NH, 1, 1), 10)? / 10.0;
    let t_chain = timed_chain(gpu, &[
        (&p_search, bytemuck::bytes_of(&push_search), (NBLOCKS, NKV, 1)),
        (&p_rerank, bytemuck::bytes_of(&push_rerank), (NH, 1, 1)),
        (&p_sparse, bytemuck::bytes_of(&push_sparse), (NH, 1, 1)),
    ], 10)? / 10.0;

    timed_chain(gpu, &[
        (&p_search, bytemuck::bytes_of(&push_search), (NBLOCKS, NKV, 1)),
        (&p_rerank, bytemuck::bytes_of(&push_rerank), (NH, 1, 1)),
        (&p_sparse, bytemuck::bytes_of(&push_sparse), (NH, 1, 1)),
    ], 1)?;
    let yb = gpu.download(&by, (NH * 128) as u64 * 4)?;
    let y: Vec<f32> = yb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let selb = gpu.download(&bsel, (NH * NSEL) as u64 * 4)?;
    let sel: Vec<u32> = selb.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let finite = y.iter().all(|x| x.is_finite());
    let cib = gpu.download(&bci, bcand * 4)?;
    let cidx: Vec<u32> = cib.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let csb = gpu.download(&bcs, bcand * 4)?;
    let csc: Vec<f32> = csb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    println!("  cands head0 block0 {:?}", &cidx[0..8]);
    println!("  cands head0 block1 {:?}", &cidx[32..40]);
    println!("  cands head0 block63 {:?}", &cidx[63*32..63*32+8]);
    println!("  cand scores b0 {:?}", &csc[0..4]);
    println!("  cand scores b1 {:?}", &csc[32..36]);

    let q2_bytes = n_keys as f64 * 8.0 * 36.0;
    println!("sparse attention, {n_keys} keys/layer, {NBLOCKS} blocks x 32 -> {NSEL} selected/head");
    println!("  q2 build (prefill-only) {:.3} ms, {:.1} MB", t_build * 1e3, q2_bytes / 1e6);
    println!("  search {:.3} ms, {:.1} MB, {:.1} GB/s", t_search * 1e3, q2_bytes / 1e6, q2_bytes / t_search / 1e9);
    println!("  rerank {:.3} ms, sparse {:.3} ms, chain {:.3} ms", t_rerank * 1e3, t_sparse * 1e3, t_chain * 1e3);
    println!("  8 visits: {:.2} ms (chain), dense reference 576 B/key = {:.2} GB",
        t_chain * 1e3 * 8.0, 8.0 * n_keys as f64 * 8.0 * 576.0 / 1e9);
    println!("  selected fraction {:.5} per head, finite={finite}, y[0..4]={:?}", NSEL as f64 / n_keys as f64, &y[..4]);

    // correctness: exact attention over the selected keys (CPU) vs GPU
    let mut refy = vec![0.0f32; NH as usize * 128];
    for h in 0..NH as usize {
        let kv = h / 3;
        let mut m = f32::NEG_INFINITY;
        let mut sc = vec![0.0f32; NSEL as usize];
        for c in 0..NSEL as usize {
            let key = sel[h * NSEL as usize + c] as usize;
            sc[c] = cpu_dot_q4(&kdata[(kv * n_keys as usize + key) * 72..][..72], &q[h * 128..h * 128 + 128]);
            m = m.max(sc[c]);
        }
        let mut l = 0.0f32;
        let mut acc = vec![0.0f32; 128];
        let mut blk = [0.0f32; 32];
        for c in 0..NSEL as usize {
            let key = sel[h * NSEL as usize + c] as usize;
            let w = (sc[c] - m).exp();
            l += w;
            let vb = (kv * n_keys as usize + key) * 72;
            for b in 0..4 {
                dequant_q4(&vdata[vb + b * 18..], &mut blk);
                for d in 0..32 {
                    acc[b * 32 + d] += w * blk[d];
                }
            }
        }
        for d in 0..128 {
            refy[h * 128 + d] = acc[d] / l;
        }
    }
    let max_err = y.iter().zip(refy.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("  cpu selected-key check: max|gpu-cpu|={max_err:.3e}");

    // selection recall vs exact top-k (small contexts only)
    if n_keys <= 8192 {
        let mut recall = 0.0f64;
        for h in 0..NH as usize {
            let kv = h / 3;
            let mut all = vec![(0.0f32, 0u32); n_keys as usize];
            for j in 0..n_keys as usize {
                all[j] = (cpu_dot_q4(&kdata[(kv * n_keys as usize + j) * 72..][..72], &q[h * 128..h * 128 + 128]), j as u32);
            }
            all.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            let top: std::collections::HashSet<u32> = all.iter().take(NSEL as usize).map(|x| x.1).collect();
            let hit = sel[h * NSEL as usize..(h + 1) * NSEL as usize].iter().filter(|k| top.contains(k)).count();
            recall += hit as f64 / NSEL as f64;
            if h == 0 {
                let rank: std::collections::HashMap<u32, usize> =
                    all.iter().enumerate().map(|(i, x)| (x.1, i)).collect();
                let ranks: Vec<usize> = sel[0..8.min(NSEL as usize)]
                    .iter().map(|k| *rank.get(k).unwrap_or(&999999)).collect();
                let s0 = all[0].0;
                let s255 = all[(NSEL as usize - 1).min(all.len() - 1)].0;
                let sel_s: Vec<f32> = sel[0..8.min(NSEL as usize)]
                    .iter().map(|k| all[*rank.get(k).unwrap_or(&0)].0).collect();
                println!("  head0 selected ranks {:?}", ranks);
                println!("  head0 score top={s0:.4} rank255={s255:.4} selected_scores={:?}", sel_s);
            }
        }
        println!("  selection recall vs exact top-{NSEL}: {:.4}", recall / NH as f64);
    }
    Ok(())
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
    if std::env::args().nth(1).as_deref() == Some("attn") {
        bench_attn(&gpu)?;
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("sparse") {
        bench_sparse(&gpu)?;
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("sparse-real") {
        let dir = std::env::args().nth(2).unwrap_or_else(|| {
            "..\\results\\raw\\sparse-128k-dump\\dump".to_string()
        });
        bench_sparse_real(&gpu, &dir)?;
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("overlap") {
        bench_overlap(&gpu)?;
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("iq1s") {
        bench_iq1s(&gpu)?;
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("q2") {
        bench_q2(&gpu)?;
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("iq2") {
        bench_iq2(&gpu)?;
        return Ok(());
    }
    if std::env::args().nth(1).as_deref() == Some("iq2ref") {
        let dir = std::env::args()
            .nth(2)
            .unwrap_or_else(|| "..\\results\\raw\\rust-vk-bench".to_string());
        iq2_gguf_ref(&dir)?;
        return Ok(());
    }
    let moe_gbs = bench_gemv(&gpu)?;
    println!();
    let iq1s_gbs = bench_iq1s(&gpu)?;
    println!();
    let q2_gbs = bench_q2(&gpu)?;
    println!();
    let iq2_gbs = bench_iq2(&gpu)?;
    println!();
    let stream_gbs = bench_stream(&gpu)?;
    println!();
    let kv_ms = bench_attn(&gpu)?;
    println!("  (stream reference: {:.1} ms)", 4.608 / stream_gbs * 1000.0);
    println!();

    // Real active expert bytes from the GGUF tensor offsets (see MASTER-HANDOFF 0b):
    // gate/up IQ1_S 6 layers 49.77 MB, Q2_0 down 17 layers 101.52 MB,
    // IQ2_XXS/XS/S 0.218 GB, NVFP4 down 0.0836 GB.
    let iq1_active_gb = 49.766e6 * (52.0 / 50.0) / 1e9;
    let q2_active_gb = 101.524e6 / 1e9;
    let iq2_active_gb = (76.64 + 73.65 + 68.01) * 1e6 / 1e9;
    let nvfp4_active_gb = 83.61e6 / 1e9;
    let iq1_ms = iq1_active_gb / iq1s_gbs * 1000.0;
    let q2_ms = q2_active_gb / q2_gbs * 1000.0;
    let iq2_ms = iq2_active_gb / iq2_gbs * 1000.0;
    let nvfp4_ms = nvfp4_active_gb / 120.0 * 1000.0;
    let expert_ms = iq1_ms + q2_ms + iq2_ms + nvfp4_ms;
    let dense_gb = 1.05;
    let dense_ms = dense_gb / 300.0 * 1000.0;
    let moe_ms = 1.2 / moe_gbs * 1000.0;
    println!("q4 reference: all-resident active experts 1.2 GB = {moe_ms:.1} ms");
    println!("hot experts per token (real mixed types, 0.453 GB active):");
    println!("  IQ1_S gate/up {iq1_active_gb:.3} GB @ {iq1s_gbs:.1} GB/s = {iq1_ms:.1} ms (measured)");
    println!("  Q2_0  down    {q2_active_gb:.3} GB @ {q2_gbs:.1} GB/s = {q2_ms:.1} ms (measured)");
    println!("  IQ2_XXS/XS/S  {iq2_active_gb:.3} GB @ {iq2_gbs:.1} GB/s = {iq2_ms:.1} ms (measured)");
    println!("  NVFP4         {nvfp4_active_gb:.3} GB -> {nvfp4_ms:.1} ms (estimate, no kernel)");
    println!("  experts total ~{expert_ms:.1} ms");
    println!();
    println!("500K, actual 8-attention-visit KV:");
    println!("  KV {kv_ms:.1} ms + experts ~{expert_ms:.1} ms + dense ~{dense_ms:.1} ms");
    println!("  serial {:.1} ms -> {:.1} tok/s",
             kv_ms + expert_ms + dense_ms,
             1000.0 / (kv_ms + expert_ms + dense_ms));
    let overlap_gb = 4.608 + 0.453 + dense_gb;
    println!("  byte-overlap budget {overlap_gb:.2} GB @ 255 GB/s = {:.1} ms -> {:.1} tok/s",
             overlap_gb / 255.0 * 1000.0,
             255.0 / overlap_gb);
    println!();
    let upload_gbs = bench_upload(&gpu)?;
    let cold_gb = 0.19;
    let cold_ms = cold_gb / upload_gbs * 1000.0;
    println!("500K with a 4.2 GB hot cache:");
    println!("  cold {cold_gb:.3} GB = {cold_ms:.1} ms over PCIe");
    println!("  serial (GPU then cold)  {:.1} tok/s",
             1000.0 / (kv_ms + expert_ms + dense_ms + cold_ms));
    println!("  cold hidden under GPU   {:.1} tok/s",
             1000.0 / (kv_ms + expert_ms + dense_ms).max(cold_ms));
    println!("  fit: 4.608 KV + 1.05 dense + 4.2 cache + 0.5 ws = 10.36 GB");
    if kv_ms + expert_ms + dense_ms < 25.0 {
        println!("  serial GPU path under 25 ms");
    } else {
        println!("  serial GPU path over 25 ms: 40 needs the expert bytes to co-run with attention");
    }
    Ok(())
}

