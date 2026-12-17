use ash::{vk, Device, Instance};
use std::ffi::CString;
use std::time::Instant;

/// Hard research cap on sampled Vulkan device allocations (2 GiB).
pub const MAX_VRAM_BYTES: u64 = 2_000_000_000;

pub fn would_exceed_vram_budget(current: u64, request: u64) -> bool {
    current
        .checked_add(request)
        .is_none_or(|end| end > MAX_VRAM_BYTES)
}

#[derive(Clone, Debug)]
pub struct GpuDeviceInfo {
    pub device_name: String,
    pub device_type: String,
    pub vram_budget_bytes: u64,
    pub allocated_bytes: u64,
    pub timestamp_period_ns: f64,
    /// Total size of DEVICE_LOCAL Vulkan heaps (dedicated VRAM capacity).
    pub dedicated_heap_bytes: u64,
    /// Total size of non-device-local heaps (host-visible/shared pools).
    pub host_heap_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct GpuRunInfo {
    pub device_name: String,
    pub host_ms: f64,
    pub gpu_ms: Option<f64>,
    pub peak_allocated_bytes: u64,
    pub vram_budget_bytes: u64,
}

struct GpuBuffer {
    _reservation: crate::memory::Reservation,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    allocation_size: u64,
}

pub struct GpuInt4 {
    _entry: ash::Entry,
    instance: Instance,
    device: Device,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    command_pool: vk::CommandPool,
    query_pool: vk::QueryPool,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    timestamp_period_ns: f64,
    device_name: String,
    device_type: String,
    vram_allocated: u64,
    dedicated_heap_bytes: u64,
    host_heap_bytes: u64,
}

const SPIRV_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/int4_matvec.spv"));

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    input_width: u32,
    output_width: u32,
    groups: u32,
    group_size: u32,
}

impl GpuInt4 {
    pub fn new() -> Result<Self, String> {
        let entry =
            unsafe { ash::Entry::load() }.map_err(|e| format!("loading Vulkan loader: {e}"))?;
        let app_name = CString::new("qwen-hybrid").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .api_version(vk::make_api_version(0, 1, 0, 0));
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(|e| format!("creating Vulkan instance: {e}"))?;

        let fail = |instance: &Instance, msg: String| -> String {
            unsafe { instance.destroy_instance(None) };
            msg
        };

        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| fail(&instance, format!("enumerating Vulkan devices: {e}")))?;
        if physical_devices.is_empty() {
            return Err(fail(
                &instance,
                "no Vulkan physical devices found".to_string(),
            ));
        }
        let mut chosen: Option<(bool, vk::PhysicalDevice, String, String, f64)> = None;
        for candidate in physical_devices {
            let props = unsafe { instance.get_physical_device_properties(candidate) };
            let name = cstr_to_string(&props.device_name);
            let type_name = format!("{:?}", props.device_type);
            let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            let better = match &chosen {
                None => true,
                Some((chosen_discrete, ..)) => discrete && !chosen_discrete,
            };
            if better {
                chosen = Some((
                    discrete,
                    candidate,
                    name,
                    type_name,
                    props.limits.timestamp_period as f64,
                ));
            }
        }
        let (_, physical_device, device_name, device_type, timestamp_period_ns) =
            chosen.expect("at least one physical device");

        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let queue_family = queue_families
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .or_else(|| {
                queue_families
                    .iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            })
            .ok_or_else(|| {
                fail(
                    &instance,
                    format!("device {device_name} has no compute or graphics queue family"),
                )
            })? as u32;

        let queue_priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&queue_priorities);
        let queue_infos = [queue_info];
        let device_info = vk::DeviceCreateInfo::default().queue_create_infos(&queue_infos);
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .map_err(|e| fail(&instance, format!("creating Vulkan device: {e}")))?;

        let cleanup = |device: &Device, instance: &Instance, msg: String| -> String {
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            msg
        };

        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let command_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(queue_family),
                None,
            )
        }
        .map_err(|e| cleanup(&device, &instance, format!("creating command pool: {e}")))?;
        let query_pool = unsafe {
            device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(19),
                None,
            )
        }
        .map_err(|e| cleanup(&device, &instance, format!("creating query pool: {e}")))?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let descriptor_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| {
            cleanup(
                &device,
                &instance,
                format!("creating descriptor set layout: {e}"),
            )
        })?;

        let descriptor_pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(8),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(2),
        ];
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(2)
                    .pool_sizes(&descriptor_pool_sizes)
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET),
                None,
            )
        }
        .map_err(|e| cleanup(&device, &instance, format!("creating descriptor pool: {e}")))?;

        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[descriptor_set_layout]),
                None,
            )
        }
        .map_err(|e| cleanup(&device, &instance, format!("creating pipeline layout: {e}")))?;

        let spirv_words = SPIRV_BYTES
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect::<Vec<u32>>();
        let shader_module = unsafe {
            device.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(&spirv_words),
                None,
            )
        }
        .map_err(|e| cleanup(&device, &instance, format!("creating shader module: {e}")))?;
        let entry_name = CString::new("main").unwrap();
        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(&entry_name);
        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(pipeline_layout);
        let pipelines = match unsafe {
            device.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        } {
            Ok(pipelines) => pipelines,
            Err((_, e)) => {
                return Err(cleanup(
                    &device,
                    &instance,
                    format!("creating compute pipeline: {e}"),
                ))
            }
        };
        unsafe {
            device.destroy_shader_module(shader_module, None);
        }

        let (dedicated_heap_bytes, host_heap_bytes) = {
            let mut dedicated = 0u64;
            let mut host = 0u64;
            for heap in memory_properties
                .memory_heaps
                .iter()
                .take(memory_properties.memory_heap_count as usize)
            {
                if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    dedicated += heap.size;
                } else {
                    host += heap.size;
                }
            }
            (dedicated, host)
        };

        Ok(Self {
            _entry: entry,
            instance,
            device,
            physical_device,
            queue,
            command_pool,
            query_pool,
            pipeline: pipelines[0],
            pipeline_layout,
            descriptor_set_layout,
            descriptor_pool,
            memory_properties,
            timestamp_period_ns,
            device_name,
            device_type,
            vram_allocated: 0,
            dedicated_heap_bytes,
            host_heap_bytes,
        })
    }

    pub fn device_info(&self) -> GpuDeviceInfo {
        GpuDeviceInfo {
            device_name: self.device_name.clone(),
            device_type: self.device_type.clone(),
            vram_budget_bytes: MAX_VRAM_BYTES,
            allocated_bytes: self.vram_allocated,
            timestamp_period_ns: self.timestamp_period_ns,
            dedicated_heap_bytes: self.dedicated_heap_bytes,
            host_heap_bytes: self.host_heap_bytes,
        }
    }

    pub fn vram_allocated_bytes(&self) -> u64 {
        self.vram_allocated
    }

    pub fn run_int4_matvec(
        &mut self,
        input: &[f32],
        packed: &[u8],
        scales: &[f32],
        output_width: usize,
        group_size: usize,
    ) -> Result<Vec<f32>, String> {
        Ok(self
            .run_int4_matvec_timed(input, packed, scales, output_width, group_size)?
            .0)
    }

    pub fn run_int4_matvec_timed(
        &mut self,
        input: &[f32],
        packed: &[u8],
        scales: &[f32],
        output_width: usize,
        group_size: usize,
    ) -> Result<(Vec<f32>, GpuRunInfo), String> {
        let host_start = Instant::now();
        let prepared = validate_and_prepare(input, packed, scales, output_width, group_size)?;
        let (packed_words, scales_vec, input_vec) =
            (prepared.packed_words, prepared.scales, prepared.input);
        let groups = input.len() / group_size;

        let input_bytes = (input_vec.len() * 4) as u64;
        let packed_bytes = (packed_words.len() * 4) as u64;
        let scales_bytes = (scales_vec.len() * 4) as u64;
        let output_bytes = (output_width * 4) as u64;
        let staging_in_bytes = input_bytes + packed_bytes + scales_bytes;

        let specs: [(u64, vk::BufferUsageFlags, vk::MemoryPropertyFlags); 7] = [
            (
                input_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                packed_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                scales_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                output_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                staging_in_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ),
            (
                output_bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ),
            (
                std::mem::size_of::<Params>() as u64,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ),
        ];
        let mut bufs: Vec<GpuBuffer> = Vec::new();
        for (size, usage, props) in specs {
            match self.alloc_buffer(size, usage, props) {
                Ok(buffer) => bufs.push(buffer),
                Err(e) => {
                    for b in bufs {
                        self.free_buffer(b);
                    }
                    return Err(e);
                }
            }
        }
        // Indices: 0 input, 1 packed, 2 scales, 3 output, 4 staging_in,
        // 5 staging_out, 6 params.
        let peak_allocated = self.vram_allocated;

        let run_result = self.execute(
            &mut bufs,
            &input_vec,
            &packed_words,
            &scales_vec,
            output_width,
            group_size,
            groups,
        );
        let output = match run_result {
            Ok(out) => out,
            Err(e) => {
                for b in bufs {
                    self.free_buffer(b);
                }
                return Err(e);
            }
        };
        for b in bufs {
            self.free_buffer(b);
        }
        let host_ms = host_start.elapsed().as_secs_f64() * 1e3;
        let (output, gpu_ms) = output;
        Ok((
            output,
            GpuRunInfo {
                device_name: self.device_name.clone(),
                host_ms,
                gpu_ms,
                peak_allocated_bytes: peak_allocated,
                vram_budget_bytes: MAX_VRAM_BYTES,
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        &mut self,
        bufs: &mut [GpuBuffer],
        input: &[f32],
        packed_words: &[u32],
        scales: &[f32],
        output_width: usize,
        group_size: usize,
        groups: usize,
    ) -> Result<(Vec<f32>, Option<f64>), String> {
        // Upload staging copies (host-visible, coherent).
        {
            let staging = &bufs[4];
            let ptr = self.map_buffer(staging)?;
            let dst =
                unsafe { std::slice::from_raw_parts_mut(ptr, staging.allocation_size as usize) };
            let mut offset = 0usize;
            for value in input {
                dst[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                offset += 4;
            }
            for value in packed_words {
                dst[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                offset += 4;
            }
            for value in scales {
                dst[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                offset += 4;
            }
            self.unmap_buffer(staging);
        }
        {
            let params_buf = &bufs[6];
            let ptr = self.map_buffer(params_buf)?;
            let params = Params {
                input_width: input.len() as u32,
                output_width: output_width as u32,
                groups: groups as u32,
                group_size: group_size as u32,
            };
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    &params as *const Params as *const u8,
                    std::mem::size_of::<Params>(),
                )
            };
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, std::mem::size_of::<Params>());
            }
            self.unmap_buffer(params_buf);
        }

        let descriptor_set = unsafe {
            self.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&[self.descriptor_set_layout]),
            )
        }
        .map_err(|e| format!("allocating descriptor set: {e}"))?
        .into_iter()
        .next()
        .ok_or_else(|| "descriptor allocation returned no set".to_string())?;

        let buffer_info = |b: &GpuBuffer| {
            vk::DescriptorBufferInfo::default()
                .buffer(b.buffer)
                .offset(0)
                .range(b.allocation_size)
        };
        let infos = [
            buffer_info(&bufs[0]),
            buffer_info(&bufs[1]),
            buffer_info(&bufs[2]),
            buffer_info(&bufs[3]),
            buffer_info(&bufs[6]),
        ];
        let types = [
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
        ];
        let writes = infos
            .iter()
            .zip(types.iter())
            .enumerate()
            .map(|(i, (info, ty))| {
                vk::WriteDescriptorSet::default()
                    .dst_set(descriptor_set)
                    .dst_binding(i as u32)
                    .descriptor_type(*ty)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect::<Vec<_>>();
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
        }

        let command_buffer = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("allocating command buffer: {e}"))?[0];

        let result = (|| -> Result<Option<f64>, String> {
            unsafe {
                self.device
                    .begin_command_buffer(command_buffer, &vk::CommandBufferBeginInfo::default())
            }
            .map_err(|e| format!("beginning command buffer: {e}"))?;

            let staging_size = bufs[4].allocation_size;
            let input_bytes = (input.len() * 4) as u64;
            let packed_bytes = (packed_words.len() * 4) as u64;
            let scales_bytes = (scales.len() * 4) as u64;
            let _ = staging_size;
            let copies = [
                (0u64, 0u64, bufs[0].buffer, input_bytes), // staging->input
                (input_bytes, 0u64, bufs[1].buffer, packed_bytes),
                (
                    input_bytes + packed_bytes,
                    0u64,
                    bufs[2].buffer,
                    scales_bytes,
                ),
            ];
            for (src_off, dst_off, dst_buf, size) in copies {
                let copy = vk::BufferCopy::default()
                    .src_offset(src_off)
                    .dst_offset(dst_off)
                    .size(size);
                unsafe {
                    self.device
                        .cmd_copy_buffer(command_buffer, bufs[4].buffer, dst_buf, &[copy]);
                }
            }

            let barrier = |buf: vk::Buffer,
                           size: u64,
                           src_access: vk::AccessFlags,
                           dst_access: vk::AccessFlags| {
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(src_access)
                    .dst_access_mask(dst_access)
                    .buffer(buf)
                    .offset(0)
                    .size(size)
            };
            let upload_barriers = [
                barrier(
                    bufs[0].buffer,
                    input_bytes,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                ),
                barrier(
                    bufs[1].buffer,
                    packed_bytes,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                ),
                barrier(
                    bufs[2].buffer,
                    scales_bytes,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                ),
            ];
            unsafe {
                self.device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &upload_barriers,
                    &[],
                );
                self.device
                    .cmd_reset_query_pool(command_buffer, self.query_pool, 0, 2);
                self.device.cmd_write_timestamp(
                    command_buffer,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    self.query_pool,
                    0,
                );
                self.device.cmd_bind_pipeline(
                    command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline,
                );
                self.device.cmd_bind_descriptor_sets(
                    command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[descriptor_set],
                    &[],
                );
                let groups_x = output_width as u32; // one workgroup per output row
                self.device.cmd_dispatch(command_buffer, groups_x, 1, 1);
                self.device.cmd_write_timestamp(
                    command_buffer,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.query_pool,
                    1,
                );
                let output_barrier = [barrier(
                    bufs[3].buffer,
                    (output_width * 4) as u64,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                )];
                self.device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &output_barrier,
                    &[],
                );
                let copy_out = vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(0)
                    .size((output_width * 4) as u64);
                self.device.cmd_copy_buffer(
                    command_buffer,
                    bufs[3].buffer,
                    bufs[5].buffer,
                    &[copy_out],
                );
                self.device.end_command_buffer(command_buffer)
            }
            .map_err(|e| format!("recording/executing command buffer: {e}"))?;

            let fence = unsafe {
                self.device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            }
            .map_err(|e| format!("creating fence: {e}"))?;
            let command_buffers = [command_buffer];
            let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
            let submit_result = unsafe { self.device.queue_submit(self.queue, &[submit], fence) }
                .map_err(|e| format!("submitting GPU work: {e}"));
            let mut gpu_ms = None;
            if submit_result.is_ok() {
                let wait = unsafe { self.device.wait_for_fences(&[fence], true, u64::MAX) };
                if wait.is_ok() {
                    // Read raw u64 timestamps and convert with the device
                    // timestampPeriod.
                    let mut stamps = [0u64; 2];
                    let queried = unsafe {
                        self.device.get_query_pool_results(
                            self.query_pool,
                            0,
                            &mut stamps,
                            vk::QueryResultFlags::TYPE_64,
                        )
                    };
                    if queried.is_ok() && stamps[1] >= stamps[0] {
                        gpu_ms =
                            Some((stamps[1] - stamps[0]) as f64 * self.timestamp_period_ns / 1e6);
                    }
                }
            }
            unsafe {
                self.device.destroy_fence(fence, None);
            }
            submit_result?;
            if gpu_ms.is_none() {
                return Err("GPU timestamp query returned no result".to_string());
            }
            Ok(gpu_ms)
        })();

        unsafe {
            self.device
                .free_command_buffers(self.command_pool, &[command_buffer]);
            let _ = self
                .device
                .free_descriptor_sets(self.descriptor_pool, &[descriptor_set]);
        }

        let gpu_ms = result?;
        let mut output = vec![0.0f32; output_width];
        {
            let staging = &bufs[5];
            let ptr = self.map_buffer(staging)?;
            let bytes = unsafe { std::slice::from_raw_parts(ptr, output_width * 4) };
            for (i, value) in output.iter_mut().enumerate() {
                *value = f32::from_le_bytes([
                    bytes[i * 4],
                    bytes[i * 4 + 1],
                    bytes[i * 4 + 2],
                    bytes[i * 4 + 3],
                ]);
            }
            self.unmap_buffer(staging);
        }
        Ok((output, gpu_ms))
    }

    fn find_memory_type(&self, type_bits: u32, required: vk::MemoryPropertyFlags) -> Option<u32> {
        for (i, ty) in self.memory_properties.memory_types.iter().enumerate() {
            if (type_bits & (1u32 << i)) != 0 && ty.property_flags.contains(required) {
                let _ = self.physical_device;
                return Some(i as u32);
            }
        }
        None
    }

    fn alloc_buffer(
        &mut self,
        size: u64,
        usage: vk::BufferUsageFlags,
        required_props: vk::MemoryPropertyFlags,
    ) -> Result<GpuBuffer, String> {
        let create_info = vk::BufferCreateInfo::default()
            .size(size.max(1))
            .usage(usage);
        let buffer = unsafe { self.device.create_buffer(&create_info, None) }
            .map_err(|e| format!("creating GPU buffer of {size} bytes: {e}"))?;
        let requirements = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        let allocation_size = requirements.size.max(1);
        if would_exceed_vram_budget(self.vram_allocated, allocation_size) {
            unsafe {
                self.device.destroy_buffer(buffer, None);
            }
            return Err(format!(
                "GPU allocation of {allocation_size} bytes would exceed the {} byte VRAM budget (already allocated {})",
                MAX_VRAM_BYTES, self.vram_allocated
            ));
        }
        let type_index = match self.find_memory_type(requirements.memory_type_bits, required_props)
        {
            Some(index) => index,
            None => {
                unsafe {
                    self.device.destroy_buffer(buffer, None);
                }
                return Err("no suitable GPU memory type for buffer".to_string());
            }
        };
        let Some(reservation) = crate::memory::GPU.reserve(allocation_size) else {
            unsafe {
                self.device.destroy_buffer(buffer, None);
            }
            return Err("process-wide Vulkan budget exhausted".into());
        };
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(allocation_size)
                    .memory_type_index(type_index),
                None,
            )
        };
        let memory = match memory {
            Ok(memory) => memory,
            Err(e) => {
                unsafe {
                    self.device.destroy_buffer(buffer, None);
                }
                return Err(format!("allocating GPU memory: {e}"));
            }
        };
        if let Err(e) = unsafe { self.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.device.destroy_buffer(buffer, None);
                self.device.free_memory(memory, None);
            }
            return Err(format!("binding GPU buffer memory: {e}"));
        }
        self.vram_allocated += allocation_size;
        Ok(GpuBuffer {
            _reservation: reservation,
            buffer,
            memory,
            allocation_size,
        })
    }

    fn free_buffer(&mut self, gpu_buffer: GpuBuffer) {
        unsafe {
            self.device.destroy_buffer(gpu_buffer.buffer, None);
            self.device.free_memory(gpu_buffer.memory, None);
        }
        self.vram_allocated = self
            .vram_allocated
            .saturating_sub(gpu_buffer.allocation_size);
    }

    fn map_buffer(&self, gpu_buffer: &GpuBuffer) -> Result<*mut u8, String> {
        let ptr = unsafe {
            self.device.map_memory(
                gpu_buffer.memory,
                0,
                gpu_buffer.allocation_size,
                vk::MemoryMapFlags::empty(),
            )
        }
        .map_err(|e| format!("mapping GPU buffer: {e}"))?;
        Ok(ptr as *mut u8)
    }

    fn unmap_buffer(&self, gpu_buffer: &GpuBuffer) {
        unsafe {
            self.device.unmap_memory(gpu_buffer.memory);
        }
    }
}

impl Drop for GpuInt4 {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device.destroy_query_pool(self.query_pool, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn cstr_to_string(chars: &[std::ffi::c_char]) -> String {
    let bytes = chars
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect::<Vec<u8>>();
    String::from_utf8_lossy(&bytes).into_owned()
}

struct PreparedInt4 {
    packed_words: Vec<u32>,
    scales: Vec<f32>,
    input: Vec<f32>,
}

fn validate_and_prepare(
    input: &[f32],
    packed: &[u8],
    scales: &[f32],
    output_width: usize,
    group_size: usize,
) -> Result<PreparedInt4, String> {
    if input.is_empty()
        || output_width == 0
        || group_size == 0
        || !input.len().is_multiple_of(group_size)
    {
        return Err("invalid INT4 matrix dimensions or group size".to_string());
    }
    let groups = input.len() / group_size;
    if !input.len().is_multiple_of(2) {
        return Err("INT4 matrix size overflows or has an odd input width".to_string());
    }
    if !input.len().is_multiple_of(8) {
        return Err("GPU INT4 kernel requires input width divisible by 8".to_string());
    }
    let expected_weights = output_width
        .checked_mul(input.len() / 2)
        .ok_or_else(|| "INT4 matrix size overflows".to_string())?;
    let expected_scales = output_width
        .checked_mul(groups)
        .ok_or_else(|| "INT4 scale count overflows".to_string())?;
    if packed.len() != expected_weights || scales.len() != expected_scales {
        return Err("INT4 matrix or scale length does not match its dimensions".to_string());
    }
    let mut packed_words = vec![0u32; packed.len().div_ceil(4)];
    for (word, chunk) in packed_words.iter_mut().zip(packed.chunks(4)) {
        let mut bytes = [0u8; 4];
        bytes[..chunk.len()].copy_from_slice(chunk);
        *word = u32::from_le_bytes(bytes);
    }
    Ok(PreparedInt4 {
        packed_words,
        scales: scales.to_vec(),
        input: input.to_vec(),
    })
}

// Persistent Vulkan expert-FFN executor. Included textually at the end of
// gpu.rs so it can reuse GpuInt4's device, queues, pools and allocation
// accounting. All buffers, pipelines, descriptor sets and the command
// buffer are allocated once at construction; per-batch work only refills
// staging memory, records commands into the reused command buffer, submits
// once per MoE layer batch, and waits on a persistent fence.

const SILU_SPV_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/silu_mul.spv"));
const EXPERT_REDUCE_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/expert_reduce.spv"));

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CachePolicy {
    #[default]
    Lru,
    /// Admit an expert only on its second access (or while the cache is
    /// filling); evict lowest access-count, then least-recently-used.
    /// Non-admitted misses use temporary slots beyond the admitted cache.
    Lfu,
    /// Like Lfu, but the cache is partitioned evenly by layer so early
    /// layers cannot be evicted by later layers within a token sweep.
    PerLayerLfu,
    Demand,
    Adaptive,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CopyOrder {
    /// All miss copies are recorded before any compute in the submission.
    #[default]
    Upfront,
    /// Each miss copy is recorded immediately before its compute segment,
    /// allowing DMA/compute overlap across independent cache slots.
    Interleaved,
}

pub struct GpuExpertConfig {
    pub hidden: usize,
    pub expert_width: usize,
    pub group_size: usize,
    pub max_experts: usize,
    pub cache_slots: usize,
    pub cache_policy: CachePolicy,
    pub copy_order: CopyOrder,
    pub layers: usize,
}

#[derive(Clone, Copy, Debug)]
struct CacheEntry {
    slot: usize,
    last_used: u64,
}

#[derive(Default)]
struct History {
    last: u64,
    frequency: f64,
    consecutive: u32,
    visits: u32,
    request: u64,
}

impl History {
    fn observe(&mut self, turn: u64, request: u64) {
        let gap = turn.saturating_sub(self.last);
        if self.request != request {
            self.frequency *= 0.5;
        }
        if self.last > 0 && gap == 1 && self.request == request {
            self.consecutive += 1;
        }
        self.visits += 1;
        self.frequency = (self.frequency * 0.8f64.powf(gap as f64) + 0.2).min(1.);
        self.request = request;
        self.last = turn;
    }
    fn reuse(&self, now: u64, request: u64) -> f64 {
        let recent = self.frequency * 0.8f64.powf(now.saturating_sub(self.last) as f64);
        let overlap = self.consecutive as f64 / self.visits.max(1) as f64;
        (0.75 * recent + 0.25 * overlap) * if self.request == request { 1. } else { 0.5 }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExpertBatchTiming {
    pub host_ms: f64,
    pub staging_ms: f64,
    pub gpu_ms: Option<f64>,
    pub bytes_h2d: u64,
    pub bytes_d2h: u64,
    pub dispatches: u64,
    pub experts: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuExpertStats {
    pub timed_batches: u64,
    pub queue_gap_ms: f64,
    pub compute_span_ms: f64,
    pub upload_ms: f64,
    pub fence_ms: f64,
    pub lookup_ms: f64,
    pub batches: u64,
    pub experts: u64,
    pub dispatches: u64,
    pub host_ms: f64,
    pub staging_ms: f64,
    pub gpu_ms: f64,
    pub bytes_h2d: u64,
    pub bytes_d2h: u64,
    pub resident_expert_bytes: u64,
    pub cache_slots: usize,
    pub cache_resident_bytes: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub allocated_bytes: u64,
    pub vram_budget_bytes: u64,
}

const B_ACT: usize = 0;
const B_PACKED: usize = 1;
const B_SCALES: usize = 2;
const B_GATE: usize = 3;
const B_UP: usize = 4;
const B_SILU: usize = 5;
const B_OUT: usize = 6;
const B_STAGE_IN: usize = 7;
const B_STAGE_OUT: usize = 8;
const B_PARAMS: usize = 9;
const B_REDUCE: usize = 10;

pub struct GpuExpertExecutor {
    previous_end: Option<u64>,
    detailed_trace: bool,
    history: std::collections::HashMap<(u16, u16), History>,
    turns: std::collections::HashMap<u16, u64>,
    request: u64,
    pub(crate) read_pool: Vec<(Vec<u8>, Vec<f32>)>,
    base: GpuInt4,
    buffers: Vec<GpuBuffer>,
    silu_pipeline: vk::Pipeline,
    reduce_pipeline: vk::Pipeline,
    silu_pipeline_layout: vk::PipelineLayout,
    silu_descriptor_set_layout: vk::DescriptorSetLayout,
    expert_descriptor_pool: vk::DescriptorPool,
    descriptor_sets: Vec<[vk::DescriptorSet; 3]>,
    silu_descriptor_set: vk::DescriptorSet,
    reduce_descriptor_set: vk::DescriptorSet,
    cache_slots: usize,
    cache_policy: CachePolicy,
    copy_order: CopyOrder,
    total_layers: usize,
    cache: std::collections::HashMap<(u16, u16), CacheEntry>,
    access_counts: std::collections::HashMap<(u16, u16), u32>,
    cache_clock: u64,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    hidden: usize,
    expert_width: usize,
    max_experts: usize,
    gate_bytes: u64,
    packed_total: u64,
    scales_total: usize,
    scales_bytes: u64,
    gate_scale_bytes: u64,
    down_scale_bytes: u64,
    segment_bytes: usize,
    stats: GpuExpertStats,
}

fn desc_info(buffer: vk::Buffer, offset: u64, range: u64) -> vk::DescriptorBufferInfo {
    vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(offset)
        .range(range)
}

fn buffer_barrier<'a>(
    buffer: vk::Buffer,
    size: u64,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> vk::BufferMemoryBarrier<'a> {
    buffer_barrier_at(buffer, 0, size, src_access, dst_access)
}

fn buffer_barrier_at<'a>(
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) -> vk::BufferMemoryBarrier<'a> {
    vk::BufferMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .buffer(buffer)
        .offset(offset)
        .size(size)
}

fn build_compute_pipeline(
    device: &Device,
    layout: vk::PipelineLayout,
    spirv: &[u8],
) -> Result<vk::Pipeline, String> {
    let words = spirv
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect::<Vec<u32>>();
    let module = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
    }
    .map_err(|e| format!("creating shader module: {e}"))?;
    let entry_name = CString::new("main").unwrap();
    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&entry_name);
    let pipeline_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(layout);
    let result = match unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
    } {
        Ok(pipelines) => Ok(pipelines.into_iter().next().unwrap()),
        Err((_, e)) => Err(format!("creating compute pipeline: {e}")),
    };
    unsafe {
        device.destroy_shader_module(module, None);
    }
    result
}

impl GpuExpertExecutor {
    pub fn new(config: GpuExpertConfig) -> Result<Self, String> {
        let GpuExpertConfig {
            hidden,
            expert_width,
            group_size,
            max_experts,
            cache_slots,
            cache_policy,
            copy_order,
            layers,
        } = config;
        if hidden == 0
            || expert_width == 0
            || group_size == 0
            || max_experts == 0
            || layers == 0
            || cache_slots < max_experts
            || !hidden.is_multiple_of(group_size)
            || !expert_width.is_multiple_of(group_size)
            || !hidden.is_multiple_of(8)
            || !expert_width.is_multiple_of(8)
        {
            return Err("invalid GPU expert dimensions".to_string());
        }
        let gate_bytes = (expert_width * hidden / 2) as u64;
        let packed_total = gate_bytes * 3;
        let gate_scale_count = expert_width * (hidden / group_size);
        let down_scale_count = hidden * (expert_width / group_size);
        let scales_total = 2 * gate_scale_count + down_scale_count;
        let scales_bytes = (scales_total * 4) as u64;
        let gate_scale_bytes = (gate_scale_count * 4) as u64;
        let down_scale_bytes = (down_scale_count * 4) as u64;
        let total_cache_slots = cache_slots
            + if cache_policy == CachePolicy::Lru {
                0
            } else {
                max_experts
            };
        let segment_bytes = (packed_total + scales_bytes) as usize;
        // A submission is either one row with K experts or K rows with
        // one expert. Reuse the unused staging segments in the latter case.
        let staging_in_bytes = (segment_bytes as u64 * max_experts as u64 + (hidden * 4) as u64)
            .max(segment_bytes as u64 + (hidden * 4 * max_experts) as u64);
        let staging_out_bytes = hidden as u64 * 4 * max_experts as u64;

        let mut base = GpuInt4::new()?;
        let device = base.device.clone();
        let storage_dst = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let host_props =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let specs: [(u64, vk::BufferUsageFlags, vk::MemoryPropertyFlags); 11] = [
            (
                (hidden * 4 * max_experts) as u64,
                storage_dst,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                packed_total * total_cache_slots as u64,
                storage_dst,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                scales_bytes * total_cache_slots as u64,
                storage_dst,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                (expert_width * 4 * max_experts) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                (expert_width * 4 * max_experts) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                (expert_width * 4 * max_experts) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                (hidden * 4 * max_experts) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                staging_in_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC,
                host_props,
            ),
            (
                staging_out_bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
                host_props,
            ),
            (64, vk::BufferUsageFlags::UNIFORM_BUFFER, host_props),
            (
                hidden as u64 * 4 * max_experts as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
        ];
        let mut buffers: Vec<GpuBuffer> = Vec::new();
        for (size, usage, props) in specs {
            match base.alloc_buffer(size, usage, props) {
                Ok(buffer) => buffers.push(buffer),
                Err(e) => {
                    for b in buffers.drain(..) {
                        base.free_buffer(b);
                    }
                    return Err(e);
                }
            }
        }

        macro_rules! step {
            ($result:expr, $msg:literal) => {
                match $result {
                    Ok(value) => value,
                    Err(e) => {
                        for b in buffers.drain(..) {
                            base.free_buffer(b);
                        }
                        return Err(format!("{}: {}", $msg, e));
                    }
                }
            };
        }

        let silu_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let silu_descriptor_set_layout = step!(
            unsafe {
                device.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&silu_bindings),
                    None,
                )
            },
            "creating silu descriptor set layout"
        );
        let silu_pipeline_layout = step!(
            unsafe {
                device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[silu_descriptor_set_layout]),
                    None,
                )
            },
            "creating silu pipeline layout"
        );
        let silu_pipeline =
            match build_compute_pipeline(&device, silu_pipeline_layout, SILU_SPV_BYTES) {
                Ok(pipeline) => pipeline,
                Err(e) => {
                    unsafe {
                        device.destroy_pipeline_layout(silu_pipeline_layout, None);
                        device.destroy_descriptor_set_layout(silu_descriptor_set_layout, None);
                    }
                    for b in buffers.drain(..) {
                        base.free_buffer(b);
                    }
                    return Err(e);
                }
            };
        let reduce_pipeline =
            match build_compute_pipeline(&device, silu_pipeline_layout, EXPERT_REDUCE_SPV_BYTES) {
                Ok(pipeline) => pipeline,
                Err(e) => {
                    unsafe {
                        device.destroy_pipeline(silu_pipeline, None);
                        device.destroy_pipeline_layout(silu_pipeline_layout, None);
                        device.destroy_descriptor_set_layout(silu_descriptor_set_layout, None);
                    }
                    for b in buffers.drain(..) {
                        base.free_buffer(b);
                    }
                    return Err(e);
                }
            };
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count((max_experts * 12 + 11) as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count((max_experts * 3 + 3) as u32),
        ];
        let expert_descriptor_pool = match unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets((max_experts * 3 + 2) as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )
        } {
            Ok(pool) => pool,
            Err(e) => {
                unsafe {
                    device.destroy_pipeline(silu_pipeline, None);
                    device.destroy_pipeline(reduce_pipeline, None);
                    device.destroy_pipeline_layout(silu_pipeline_layout, None);
                    device.destroy_descriptor_set_layout(silu_descriptor_set_layout, None);
                }
                for b in buffers.drain(..) {
                    base.free_buffer(b);
                }
                return Err(format!("creating expert descriptor pool: {e}"));
            }
        };
        macro_rules! step_full {
            ($result:expr, $msg:literal) => {
                match $result {
                    Ok(value) => value,
                    Err(e) => {
                        unsafe {
                            device.destroy_descriptor_pool(expert_descriptor_pool, None);
                            device.destroy_pipeline(silu_pipeline, None);
                            device.destroy_pipeline(reduce_pipeline, None);
                            device.destroy_pipeline_layout(silu_pipeline_layout, None);
                            device.destroy_descriptor_set_layout(silu_descriptor_set_layout, None);
                        }
                        for b in buffers.drain(..) {
                            base.free_buffer(b);
                        }
                        return Err(format!("{}: {}", $msg, e));
                    }
                }
            };
        }

        let mut layouts = Vec::with_capacity(max_experts * 3 + 2);
        for _ in 0..max_experts {
            layouts.push(base.descriptor_set_layout);
            layouts.push(base.descriptor_set_layout);
            layouts.push(base.descriptor_set_layout);
        }
        layouts.push(silu_descriptor_set_layout);
        layouts.push(silu_descriptor_set_layout);
        let sets = step_full!(
            unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(expert_descriptor_pool)
                        .set_layouts(&layouts),
                )
            },
            "allocating expert descriptor sets"
        );
        let silu_descriptor_set = sets[max_experts * 3];
        let reduce_descriptor_set = sets[max_experts * 3 + 1];
        let descriptor_sets: Vec<[vk::DescriptorSet; 3]> = sets[..max_experts * 3]
            .as_chunks::<3>()
            .0
            .iter()
            .map(|chunk| [chunk[0], chunk[1], chunk[2]])
            .collect();

        let act_b = buffers[B_ACT].buffer;
        let packed_b = buffers[B_PACKED].buffer;
        let scales_b = buffers[B_SCALES].buffer;
        let gate_b = buffers[B_GATE].buffer;
        let up_b = buffers[B_UP].buffer;
        let silu_b = buffers[B_SILU].buffer;
        let out_b = buffers[B_OUT].buffer;
        let reduce_b = buffers[B_REDUCE].buffer;
        let params_b = buffers[B_PARAMS].buffer;
        // Disabled until the device-local reduction buffer has a validated
        // barrier/descriptor sequence on this Vulkan driver.
        let reduce_enabled = false;
        let width_bytes = (expert_width * 4 * max_experts) as u64;
        let hidden_bytes = (hidden * 4 * max_experts) as u64;
        let gate_infos = [
            desc_info(act_b, 0, hidden_bytes),
            desc_info(packed_b, 0, gate_bytes),
            desc_info(scales_b, 0, gate_scale_bytes),
            desc_info(gate_b, 0, width_bytes),
            desc_info(params_b, 0, 16),
        ];
        let up_infos = [
            desc_info(act_b, 0, hidden_bytes),
            desc_info(packed_b, gate_bytes, gate_bytes),
            desc_info(scales_b, gate_scale_bytes, gate_scale_bytes),
            desc_info(up_b, 0, width_bytes),
            desc_info(params_b, 16, 16),
        ];
        let down_infos = [
            desc_info(silu_b, 0, width_bytes),
            desc_info(packed_b, gate_bytes * 2, gate_bytes),
            desc_info(scales_b, gate_scale_bytes * 2, down_scale_bytes),
            desc_info(out_b, 0, hidden_bytes),
            desc_info(params_b, 32, 16),
        ];
        let silu_infos = [
            desc_info(gate_b, 0, width_bytes),
            desc_info(up_b, 0, width_bytes),
            desc_info(silu_b, 0, width_bytes),
            desc_info(params_b, 48, 4),
        ];
        let reduce_infos = [
            desc_info(reduce_b, 0, hidden as u64 * 4 * max_experts as u64),
            desc_info(
                buffers[B_STAGE_IN].buffer,
                buffers[B_STAGE_IN].allocation_size - (max_experts * 4) as u64,
                (max_experts * 4) as u64,
            ),
            desc_info(act_b, 0, (hidden * 4) as u64),
            desc_info(params_b, 48, 16),
        ];
        let storage = vk::DescriptorType::STORAGE_BUFFER;
        let uniform = vk::DescriptorType::UNIFORM_BUFFER;
        let write_set = |set: vk::DescriptorSet,
                         infos: &[vk::DescriptorBufferInfo],
                         types: &[vk::DescriptorType]| {
            let writes = infos
                .iter()
                .zip(types.iter())
                .enumerate()
                .map(|(i, (info, ty))| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(*ty)
                        .buffer_info(std::slice::from_ref(info))
                })
                .collect::<Vec<_>>();
            unsafe {
                device.update_descriptor_sets(&writes, &[]);
            }
        };
        for (expert_index, set_group) in descriptor_sets.iter().enumerate() {
            write_set(
                set_group[0],
                &gate_infos,
                &[storage, storage, storage, storage, uniform],
            );
            write_set(
                set_group[1],
                &up_infos,
                &[storage, storage, storage, storage, uniform],
            );
            if reduce_enabled {
                let mut target = down_infos;
                target[3] = desc_info(reduce_b, expert_index as u64 * hidden_bytes, hidden_bytes);
                write_set(
                    set_group[2],
                    &target,
                    &[storage, storage, storage, storage, uniform],
                );
            } else {
                write_set(
                    set_group[2],
                    &down_infos,
                    &[storage, storage, storage, storage, uniform],
                );
            }
        }
        write_set(
            silu_descriptor_set,
            &silu_infos,
            &[storage, storage, storage, uniform],
        );
        write_set(
            reduce_descriptor_set,
            &reduce_infos,
            &[storage, storage, storage, uniform],
        );

        let command_buffers = step_full!(
            unsafe {
                device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(base.command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            },
            "allocating expert command buffer"
        );
        let command_buffer = command_buffers[0];
        let fence = step_full!(
            unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) },
            "creating expert fence"
        );

        // Params slots: gate @0, up @16, down @32, silu count @48.
        {
            let params_buf = &buffers[B_PARAMS];
            let ptr = base.map_buffer(params_buf)?;
            let gate_params = Params {
                input_width: hidden as u32,
                output_width: expert_width as u32,
                groups: (hidden / group_size) as u32,
                group_size: group_size as u32,
            };
            let down_params = Params {
                input_width: expert_width as u32,
                output_width: hidden as u32,
                groups: (expert_width / group_size) as u32,
                group_size: group_size as u32,
            };
            unsafe {
                std::ptr::copy_nonoverlapping(&gate_params as *const Params as *const u8, ptr, 16);
                std::ptr::copy_nonoverlapping(
                    &gate_params as *const Params as *const u8,
                    ptr.add(16),
                    16,
                );
                std::ptr::copy_nonoverlapping(
                    &down_params as *const Params as *const u8,
                    ptr.add(32),
                    16,
                );
                std::ptr::copy_nonoverlapping(
                    &(expert_width as u32) as *const u32 as *const u8,
                    ptr.add(48),
                    4,
                );
            }
            base.unmap_buffer(params_buf);
        }

        let resident_expert_bytes = packed_total + scales_bytes;
        Ok(Self {
            read_pool: Vec::new(),
            previous_end: None,
            detailed_trace: std::env::var_os("QWEN_TRACE").is_some(),
            history: Default::default(),
            turns: Default::default(),
            request: 0,
            stats: GpuExpertStats {
                resident_expert_bytes,
                cache_slots,
                vram_budget_bytes: MAX_VRAM_BYTES,
                ..GpuExpertStats::default()
            },
            base,
            buffers,
            silu_pipeline,
            reduce_pipeline,
            silu_pipeline_layout,
            silu_descriptor_set_layout,
            expert_descriptor_pool,
            descriptor_sets,
            silu_descriptor_set,
            reduce_descriptor_set,
            cache_slots,
            cache_policy,
            copy_order,
            total_layers: layers,
            cache: std::collections::HashMap::new(),
            access_counts: std::collections::HashMap::new(),
            cache_clock: 0,
            command_buffer,
            fence,
            hidden,
            expert_width,
            max_experts,
            gate_bytes,
            packed_total,
            scales_total,
            scales_bytes,
            gate_scale_bytes,
            down_scale_bytes,
            segment_bytes,
        })
    }

    pub fn device_info(&self) -> GpuDeviceInfo {
        self.base.device_info()
    }

    pub fn resident_expert_bytes(&self) -> u64 {
        self.packed_total + self.scales_bytes
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.base.vram_allocated
    }

    pub fn stats(&self) -> GpuExpertStats {
        GpuExpertStats {
            allocated_bytes: self.base.vram_allocated,
            cache_resident_bytes: self.cache.len() as u64 * self.resident_expert_bytes(),
            ..self.stats
        }
    }

    pub fn forward_expert_ffn(
        &mut self,
        input: &[f32],
        packed: &[u8],
        scales: &[f32],
    ) -> Result<(Vec<f32>, ExpertBatchTiming), String> {
        self.forward_batch(input, &[packed], &[scales], &[1.0])
    }

    pub fn forward_batch(
        &mut self,
        input: &[f32],
        packed: &[&[u8]],
        scales: &[&[f32]],
        route_weights: &[f32],
    ) -> Result<(Vec<f32>, ExpertBatchTiming), String> {
        self.forward_batch_impl(input, packed, scales, route_weights, None)
    }

    pub(crate) fn resident(&self, key: (u16, u16)) -> bool {
        self.cache.contains_key(&key)
    }
    pub(crate) fn begin_request(&mut self) {
        self.request += 1;
    }

    fn adaptive_slot(
        &mut self,
        key: (u16, u16),
        reserved: &std::collections::HashSet<usize>,
    ) -> Option<usize> {
        if self.cache.len() < self.cache_slots {
            return Some(self.choose_cache_slot(reserved));
        }
        let stall =
            (self.stats.upload_ms + self.stats.staging_ms) / self.stats.cache_misses.max(1) as f64;
        let contention = self.stats.lookup_ms / self.stats.experts.max(1) as f64;
        let benefit =
            |k: &(u16, u16)| self.history[k].reuse(self.turns[&k.0], self.request) * stall;
        let (&victim, entry) = self
            .cache
            .iter()
            .filter(|(_, v)| !reserved.contains(&v.slot))
            .min_by(|(a, x), (b, y)| {
                benefit(a)
                    .total_cmp(&benefit(b))
                    .then(x.last_used.cmp(&y.last_used))
            })?;
        // The incoming expert was demanded; no speculative read cost.
        let expected = benefit(&key) - benefit(&victim) - contention;
        if expected <= 0. {
            return None;
        }
        let slot = entry.slot;
        self.cache.remove(&victim);
        Some(slot)
    }
    pub(crate) fn row_capacity(&self) -> usize {
        self.max_experts
    }

    /// Either weighted experts for one row, or a single shared expert
    /// over contiguous rows, returning the same number of rows.
    pub fn forward_batch_with_keys(
        &mut self,
        input: &[f32],
        packed: &[&[u8]],
        scales: &[&[f32]],
        route_weights: &[f32],
        expert_keys: &[(u16, u16)],
    ) -> Result<(Vec<f32>, ExpertBatchTiming), String> {
        let result =
            self.forward_batch_impl(input, packed, scales, route_weights, Some(expert_keys));
        // A failed submit may leave planned slots uninitialized.
        if result.is_err() {
            self.cache.clear();
        }
        result
    }

    fn plan_cache(&mut self, experts: usize, keys: Option<&[(u16, u16)]>) -> Vec<(usize, bool)> {
        let Some(keys) = keys else {
            self.cache.retain(|_, v| v.slot >= experts);
            self.stats.cache_misses += experts as u64;
            // Distinct temporary slot per batch position (slots are
            // guaranteed >= max_experts by constructor validation).
            return (0..experts).map(|index| (index, true)).collect();
        };
        if self.cache_policy == CachePolicy::Demand {
            self.stats.cache_misses += experts as u64;
            return (0..experts).map(|i| (i, true)).collect();
        }
        if self.cache_policy == CachePolicy::Adaptive {
            let mut seen = std::collections::HashSet::new();
            for &key in keys {
                let turn = self.turns.entry(key.0).or_default();
                if seen.insert(key.0) {
                    *turn += 1;
                }
                self.history
                    .entry(key)
                    .or_default()
                    .observe(*turn, self.request);
            }
        } else if self.cache_policy != CachePolicy::Lru {
            for key in keys {
                *self.access_counts.entry(*key).or_insert(0) += 1;
            }
        }
        let mut reserved: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut plans = vec![(0usize, false); experts];
        let mut hits = vec![false; experts];
        for (index, key) in keys.iter().enumerate() {
            if let Some(entry) = self.cache.get_mut(key) {
                self.cache_clock += 1;
                entry.last_used = self.cache_clock;
                plans[index] = (entry.slot, false);
                hits[index] = true;
                reserved.insert(entry.slot);
                self.stats.cache_hits += 1;
            }
        }
        for index in 0..experts {
            if hits[index] {
                continue;
            }
            self.stats.cache_misses += 1;
            if self.cache_policy == CachePolicy::Adaptive {
                if let Some(slot) = self.adaptive_slot(keys[index], &reserved) {
                    self.cache_clock += 1;
                    self.cache.insert(
                        keys[index],
                        CacheEntry {
                            slot,
                            last_used: self.cache_clock,
                        },
                    );
                    reserved.insert(slot);
                    plans[index] = (slot, true);
                } else {
                    plans[index] = (self.cache_slots + index, true);
                }
                continue;
            }
            if self.cache_policy != CachePolicy::Lru {
                let count = self.access_counts.get(&keys[index]).copied().unwrap_or(0);
                let admit = if self.cache_policy == CachePolicy::PerLayerLfu {
                    let seg = self.layer_segment(keys[index].0);
                    let occupied = self
                        .cache
                        .values()
                        .filter(|entry| entry.slot >= seg.0 && entry.slot < seg.1)
                        .count();
                    (seg.0..seg.1).any(|s| !reserved.contains(&s))
                        && (occupied < (seg.1 - seg.0) || count >= 2)
                } else {
                    self.cache.len() < self.cache_slots || count >= 2
                };
                if !admit {
                    // Temporary slot beyond the admitted cache range.
                    plans[index] = (self.cache_slots + index, true);
                    continue;
                }
                let slot = if self.cache_policy == CachePolicy::PerLayerLfu {
                    self.choose_per_layer_slot(keys[index].0, &reserved)
                } else {
                    self.choose_lfu_slot(&reserved)
                };
                self.cache_clock += 1;
                self.cache.insert(
                    keys[index],
                    CacheEntry {
                        slot,
                        last_used: self.cache_clock,
                    },
                );
                reserved.insert(slot);
                plans[index] = (slot, true);
                continue;
            }
            let slot = self.choose_cache_slot(&reserved);
            self.cache_clock += 1;
            self.cache.insert(
                keys[index],
                CacheEntry {
                    slot,
                    last_used: self.cache_clock,
                },
            );
            reserved.insert(slot);
            plans[index] = (slot, true);
        }
        plans
    }

    fn choose_lfu_slot(&mut self, reserved: &std::collections::HashSet<usize>) -> usize {
        if self.cache.len() < self.cache_slots {
            return self.choose_cache_slot(reserved);
        }
        let evict = self
            .cache
            .iter()
            .filter(|(_, entry)| !reserved.contains(&entry.slot))
            .min_by_key(|(key, entry)| {
                (
                    self.access_counts.get(*key).copied().unwrap_or(0),
                    entry.last_used,
                )
            })
            .map(|(key, entry)| (*key, entry.slot));
        match evict {
            Some((key, slot)) => {
                self.cache.remove(&key);
                slot
            }
            None => 0,
        }
    }

    fn layer_segment(&self, layer: u16) -> (usize, usize) {
        let per_layer = (self.cache_slots / self.total_layers.max(1)).max(1);
        let start = (layer as usize * per_layer).min(self.cache_slots);
        let end = ((layer as usize + 1) * per_layer).min(self.cache_slots);
        (start, end.max(start + 1).min(self.cache_slots))
    }

    fn choose_per_layer_slot(
        &mut self,
        layer: u16,
        reserved: &std::collections::HashSet<usize>,
    ) -> usize {
        let (seg_start, seg_end) = self.layer_segment(layer);
        for slot in seg_start..seg_end {
            let occupied = self.cache.values().any(|entry| entry.slot == slot);
            if !occupied && !reserved.contains(&slot) {
                return slot;
            }
        }
        let evict = self
            .cache
            .iter()
            .filter(|(_, entry)| {
                entry.slot >= seg_start && entry.slot < seg_end && !reserved.contains(&entry.slot)
            })
            .min_by_key(|(key, entry)| {
                (
                    self.access_counts.get(*key).copied().unwrap_or(0),
                    entry.last_used,
                )
            })
            .map(|(key, entry)| (*key, entry.slot));
        match evict {
            Some((key, slot)) => {
                self.cache.remove(&key);
                slot
            }
            None => seg_start,
        }
    }

    fn choose_cache_slot(&mut self, reserved: &std::collections::HashSet<usize>) -> usize {
        if self.cache.len() < self.cache_slots {
            let mut occupied = vec![false; self.cache_slots];
            for entry in self.cache.values() {
                occupied[entry.slot] = true;
            }
            if let Some(slot) = occupied.iter().position(|&v| !v) {
                return slot;
            }
        }
        let evict = self
            .cache
            .iter()
            .filter(|(_, entry)| !reserved.contains(&entry.slot))
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(key, entry)| (*key, entry.slot));
        match evict {
            Some((key, slot)) => {
                self.cache.remove(&key);
                slot
            }
            None => 0,
        }
    }

    fn forward_batch_impl(
        &mut self,
        input: &[f32],
        packed: &[&[u8]],
        scales: &[&[f32]],
        route_weights: &[f32],
        expert_keys: Option<&[(u16, u16)]>,
    ) -> Result<(Vec<f32>, ExpertBatchTiming), String> {
        let host_start = Instant::now();
        let rows = input.len() / self.hidden;
        if rows == 0
            || rows > self.max_experts
            || !input.len().is_multiple_of(self.hidden)
            || (rows > 1 && packed.len() != 1)
            || packed.is_empty()
            || packed.len() > self.max_experts
            || packed.len() != scales.len()
            || packed.len() != route_weights.len()
            || expert_keys.is_some_and(|keys| keys.len() != packed.len())
        {
            return Err("invalid GPU expert batch shapes".to_string());
        }
        for (i, (p, s)) in packed.iter().zip(scales.iter()).enumerate() {
            if p.is_empty()
                && s.is_empty()
                && expert_keys.is_some_and(|keys| self.resident(keys[i]))
            {
                continue;
            }
            if p.len() as u64 != self.packed_total || s.len() != self.scales_total {
                return Err("expert tensor sizes do not match GPU executor geometry".to_string());
            }
        }
        let experts = packed.len();
        let detailed = self.detailed_trace && experts <= 8;
        let query_count = if detailed { 3 + experts * 2 } else { 3 };
        let lookup = Instant::now();
        let plans = self.plan_cache(experts, expert_keys);
        let lookup_time = lookup.elapsed();
        crate::profile::add_duration(crate::profile::Category::Cache, lookup_time);
        self.stats.lookup_ms += lookup_time.as_secs_f64() * 1e3;
        let miss_indices: Vec<usize> = plans
            .iter()
            .enumerate()
            .filter(|(_, (_, miss))| *miss)
            .map(|(index, _)| index)
            .collect();
        let misses = miss_indices.len();

        let staging_start = Instant::now();
        // Stage only cache-miss weights into the persistent staging buffer.
        {
            let staging = &self.buffers[B_STAGE_IN];
            let ptr = self.base.map_buffer(staging)?;
            let total = self.buffers[B_STAGE_IN].allocation_size as usize;
            let dst = unsafe { std::slice::from_raw_parts_mut(ptr, total) };
            let segment = self.segment_bytes;
            let packed_total = self.packed_total as usize;
            let scales_bytes = self.scales_bytes as usize;
            if misses > 0 {
                let weight_region = &mut dst[..misses * segment];
                use rayon::prelude::*;
                weight_region
                    .par_chunks_mut(segment)
                    .zip(miss_indices.par_iter().copied())
                    .for_each(|(chunk, expert_index)| {
                        let p = packed[expert_index];
                        let s = scales[expert_index];
                        chunk[..packed_total].copy_from_slice(p);
                        let scale_bytes = unsafe {
                            std::slice::from_raw_parts(
                                s.as_ptr() as *const u8,
                                std::mem::size_of_val(s),
                            )
                        };
                        chunk[packed_total..packed_total + scales_bytes]
                            .copy_from_slice(scale_bytes);
                    });
            }
            let act_offset = misses * segment;
            for (i, value) in input.iter().enumerate() {
                dst[act_offset + i * 4..act_offset + i * 4 + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
            if std::env::var("QWEN_GPU_EXPERT_REDUCE").ok().as_deref() == Some("1") {
                let route_offset = total.saturating_sub(self.max_experts * 4);
                for (i, value) in route_weights.iter().enumerate() {
                    dst[route_offset + i * 4..route_offset + i * 4 + 4]
                        .copy_from_slice(&value.to_le_bytes());
                }
            }
            self.base.unmap_buffer(staging);
        }
        let staging_ms = staging_start.elapsed().as_secs_f64() * 1e3;
        crate::profile::add_duration(crate::profile::Category::Staging, staging_start.elapsed());

        let device = self.base.device.clone();
        let cmd = self.command_buffer;
        let queue = self.base.queue;
        let packed_total = self.packed_total;
        let scales_bytes = self.scales_bytes;
        let gate_scale_bytes = self.gate_scale_bytes;
        let down_scale_bytes = self.down_scale_bytes;
        let width_bytes = (self.expert_width * 4 * rows) as u64;
        let hidden_bytes = (self.hidden * 4 * rows) as u64;
        let act_offset = (misses * self.segment_bytes) as u64;
        let act_b = self.buffers[B_ACT].buffer;
        let packed_b = self.buffers[B_PACKED].buffer;
        let scales_b = self.buffers[B_SCALES].buffer;
        let gate_buf = self.buffers[B_GATE].buffer;
        let up_buf = self.buffers[B_UP].buffer;
        let silu_buf = self.buffers[B_SILU].buffer;
        let out_buf = self.buffers[B_OUT].buffer;
        let reduce_buf = self.buffers[B_REDUCE].buffer;
        let stage_in = self.buffers[B_STAGE_IN].buffer;
        let stage_out = self.buffers[B_STAGE_OUT].buffer;
        let params_b = self.buffers[B_PARAMS].buffer;
        let matvec_pipeline = self.base.pipeline;
        let matvec_layout = self.base.pipeline_layout;
        let silu_pipeline = self.silu_pipeline;
        let silu_layout = self.silu_pipeline_layout;
        let silu_set = self.silu_descriptor_set;
        let reduce_pipeline = self.reduce_pipeline;
        let reduce_set = self.reduce_descriptor_set;
        let sets = &self.descriptor_sets;
        let gpu_reduce = false;

        // Point each batch position's descriptor sets at its expert's cache
        // slot. Each position set is used once in this submission, so the
        // updates are not overwritten before execution.
        for (position, &(slot, _)) in plans.iter().enumerate() {
            let packed_off = slot as u64 * packed_total;
            let scales_off = slot as u64 * scales_bytes;
            let gate_infos = [
                desc_info(act_b, 0, hidden_bytes),
                desc_info(packed_b, packed_off, self.gate_bytes),
                desc_info(scales_b, scales_off, gate_scale_bytes),
                desc_info(gate_buf, 0, width_bytes),
                desc_info(params_b, 0, 16),
            ];
            let up_infos = [
                desc_info(act_b, 0, hidden_bytes),
                desc_info(packed_b, packed_off + self.gate_bytes, self.gate_bytes),
                desc_info(scales_b, scales_off + gate_scale_bytes, gate_scale_bytes),
                desc_info(up_buf, 0, width_bytes),
                desc_info(params_b, 16, 16),
            ];
            let down_infos = [
                desc_info(silu_buf, 0, width_bytes),
                desc_info(packed_b, packed_off + self.gate_bytes * 2, self.gate_bytes),
                desc_info(
                    scales_b,
                    scales_off + gate_scale_bytes * 2,
                    down_scale_bytes,
                ),
                desc_info(out_buf, 0, hidden_bytes),
                desc_info(params_b, 32, 16),
            ];
            let storage = vk::DescriptorType::STORAGE_BUFFER;
            let entries = [
                (sets[position][0], 1, gate_infos[1]),
                (sets[position][0], 2, gate_infos[2]),
                (sets[position][1], 1, up_infos[1]),
                (sets[position][1], 2, up_infos[2]),
                (sets[position][2], 1, down_infos[1]),
                (sets[position][2], 2, down_infos[2]),
            ];
            let writes = entries
                .iter()
                .map(|(set, binding, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(*set)
                        .dst_binding(*binding)
                        .descriptor_type(storage)
                        .buffer_info(std::slice::from_ref(info))
                })
                .collect::<Vec<_>>();
            unsafe {
                device.update_descriptor_sets(&writes, &[]);
            }
        }

        let record_result: Result<(), String> = (|| {
            unsafe {
                device
                    .reset_command_pool(self.base.command_pool, vk::CommandPoolResetFlags::empty())
            }
            .map_err(|e| format!("resetting expert command pool: {e}"))?;
            unsafe { device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()) }
                .map_err(|e| format!("beginning expert command buffer: {e}"))?;

            unsafe {
                device.cmd_reset_query_pool(cmd, self.base.query_pool, 0, query_count as u32);
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    self.base.query_pool,
                    0,
                );
            }
            let act_copy = vk::BufferCopy::default()
                .src_offset(act_offset)
                .dst_offset(0)
                .size(hidden_bytes);
            unsafe {
                device.cmd_copy_buffer(cmd, stage_in, act_b, &[act_copy]);
            }

            // Upload all cache misses into their slots, then one barrier.
            if self.copy_order == CopyOrder::Upfront {
                let mut upload_barriers = vec![buffer_barrier(
                    act_b,
                    hidden_bytes,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                )];
                for (miss_ord, &expert_index) in miss_indices.iter().enumerate() {
                    let slot = plans[expert_index].0 as u64;
                    let seg_src = (miss_ord * self.segment_bytes) as u64;
                    let packed_copy = vk::BufferCopy::default()
                        .src_offset(seg_src)
                        .dst_offset(slot * packed_total)
                        .size(packed_total);
                    let scales_copy = vk::BufferCopy::default()
                        .src_offset(seg_src + packed_total)
                        .dst_offset(slot * scales_bytes)
                        .size(scales_bytes);
                    unsafe {
                        device.cmd_copy_buffer(cmd, stage_in, packed_b, &[packed_copy]);
                        device.cmd_copy_buffer(cmd, stage_in, scales_b, &[scales_copy]);
                    }
                    upload_barriers.push(buffer_barrier_at(
                        packed_b,
                        slot * packed_total,
                        packed_total,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ));
                    upload_barriers.push(buffer_barrier_at(
                        scales_b,
                        slot * scales_bytes,
                        scales_bytes,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ));
                }
                unsafe {
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &upload_barriers,
                        &[],
                    );
                }
            }

            unsafe {
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    self.base.query_pool,
                    2,
                );
            }
            let mut miss_ord = 0usize;
            for (index, position_sets) in sets.iter().enumerate().take(experts) {
                if index > 0 {
                    // Reuse barriers for the shared intermediate buffers.
                    let reuse_barriers = [
                        buffer_barrier(
                            gate_buf,
                            width_bytes,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                        buffer_barrier(
                            up_buf,
                            width_bytes,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                        buffer_barrier(
                            silu_buf,
                            width_bytes,
                            vk::AccessFlags::SHADER_READ,
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                        buffer_barrier(
                            out_buf,
                            hidden_bytes,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                    ];
                    unsafe {
                        device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER
                                | vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &reuse_barriers,
                            &[],
                        );
                    }
                }
                if self.copy_order == CopyOrder::Interleaved {
                    let mut barriers = Vec::new();
                    if index == 0 {
                        barriers.push(buffer_barrier(
                            act_b,
                            hidden_bytes,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ));
                    }
                    if plans[index].1 {
                        let slot = plans[index].0 as u64;
                        let seg_src = (miss_ord * self.segment_bytes) as u64;
                        miss_ord += 1;
                        let packed_copy = vk::BufferCopy::default()
                            .src_offset(seg_src)
                            .dst_offset(slot * packed_total)
                            .size(packed_total);
                        let scales_copy = vk::BufferCopy::default()
                            .src_offset(seg_src + packed_total)
                            .dst_offset(slot * scales_bytes)
                            .size(scales_bytes);
                        unsafe {
                            device.cmd_copy_buffer(cmd, stage_in, packed_b, &[packed_copy]);
                            device.cmd_copy_buffer(cmd, stage_in, scales_b, &[scales_copy]);
                        }
                        barriers.push(buffer_barrier_at(
                            packed_b,
                            slot * packed_total,
                            packed_total,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ));
                        barriers.push(buffer_barrier_at(
                            scales_b,
                            slot * scales_bytes,
                            scales_bytes,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ));
                    }
                    if !barriers.is_empty() {
                        unsafe {
                            device.cmd_pipeline_barrier(
                                cmd,
                                vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::DependencyFlags::empty(),
                                &[],
                                &barriers,
                                &[],
                            );
                        }
                    }
                }
                unsafe {
                    if detailed {
                        device.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            self.base.query_pool,
                            3 + 2 * index as u32,
                        );
                    }
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, matvec_pipeline);
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        matvec_layout,
                        0,
                        &[position_sets[0]],
                        &[],
                    );
                    device.cmd_dispatch(cmd, self.expert_width as u32, rows as u32, 1);
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        matvec_layout,
                        0,
                        &[position_sets[1]],
                        &[],
                    );
                    device.cmd_dispatch(cmd, self.expert_width as u32, rows as u32, 1);
                    let gate_up_barriers = [
                        buffer_barrier(
                            gate_buf,
                            width_bytes,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                        buffer_barrier(
                            up_buf,
                            width_bytes,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                    ];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &gate_up_barriers,
                        &[],
                    );
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, silu_pipeline);
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        silu_layout,
                        0,
                        &[silu_set],
                        &[],
                    );
                    device.cmd_dispatch(cmd, self.expert_width.div_ceil(64) as u32, rows as u32, 1);
                    let silu_barriers = [
                        buffer_barrier(
                            silu_buf,
                            width_bytes,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                        buffer_barrier(
                            out_buf,
                            hidden_bytes,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                    ];
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &silu_barriers,
                        &[],
                    );
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, matvec_pipeline);
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        matvec_layout,
                        0,
                        &[position_sets[2]],
                        &[],
                    );
                    device.cmd_dispatch(cmd, self.hidden as u32, rows as u32, 1);
                    if detailed {
                        device.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            self.base.query_pool,
                            4 + 2 * index as u32,
                        );
                    }
                    if !gpu_reduce {
                        let out_barrier = [buffer_barrier(
                            out_buf,
                            hidden_bytes,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::TRANSFER_READ,
                        )];
                        device.cmd_pipeline_barrier(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &out_barrier,
                            &[],
                        );
                        let out_copy = vk::BufferCopy::default()
                            .src_offset(0)
                            .dst_offset((index as u64) * hidden_bytes)
                            .size(hidden_bytes);
                        device.cmd_copy_buffer(cmd, out_buf, stage_out, &[out_copy]);
                    }
                }
            }
            if gpu_reduce {
                let route_offset =
                    self.buffers[B_STAGE_IN].allocation_size - (self.max_experts * 4) as u64;
                let reduce_barriers = [
                    buffer_barrier(
                        reduce_buf,
                        hidden_bytes * experts as u64,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    buffer_barrier(
                        act_b,
                        hidden_bytes,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::SHADER_WRITE,
                    ),
                    buffer_barrier_at(
                        stage_in,
                        route_offset,
                        (self.max_experts * 4) as u64,
                        vk::AccessFlags::HOST_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                ];
                unsafe {
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &reduce_barriers,
                        &[],
                    );
                }
                let mut params = [0u8; 16];
                params[..4].copy_from_slice(&(self.hidden as u32).to_le_bytes());
                params[4..8].copy_from_slice(&(experts as u32).to_le_bytes());
                let ptr = self.base.map_buffer(&self.buffers[B_PARAMS])?;
                unsafe {
                    std::ptr::copy_nonoverlapping(params.as_ptr(), ptr.add(48), params.len());
                }
                self.base.unmap_buffer(&self.buffers[B_PARAMS]);
                unsafe {
                    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, reduce_pipeline);
                    device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        silu_layout,
                        0,
                        &[reduce_set],
                        &[],
                    );
                    device.cmd_dispatch(cmd, self.hidden as u32, 1, 1);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[buffer_barrier(
                            act_b,
                            hidden_bytes,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::TRANSFER_READ,
                        )],
                        &[],
                    );
                    device.cmd_copy_buffer(
                        cmd,
                        act_b,
                        stage_out,
                        &[vk::BufferCopy::default().size(hidden_bytes)],
                    );
                }
            }

            unsafe {
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.base.query_pool,
                    1,
                );
            }
            unsafe { device.end_command_buffer(cmd) }
                .map_err(|e| format!("ending expert command buffer: {e}"))?;
            Ok(())
        })();
        record_result?;

        unsafe { device.reset_fences(&[self.fence]) }
            .map_err(|e| format!("resetting expert fence: {e}"))?;
        let command_buffers = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
        unsafe { device.queue_submit(queue, &[submit], self.fence) }
            .map_err(|e| format!("submitting expert batch: {e}"))?;
        let waiting = Instant::now();
        unsafe { device.wait_for_fences(&[self.fence], true, u64::MAX) }
            .map_err(|e| format!("waiting for expert batch: {e}"))?;
        self.stats.fence_ms += waiting.elapsed().as_secs_f64() * 1e3;
        crate::profile::add_duration(crate::profile::Category::Fence, waiting.elapsed());

        let gpu_ms = {
            let mut stamps = [0u64; 19];
            let queried = unsafe {
                device.get_query_pool_results(
                    self.base.query_pool,
                    0,
                    &mut stamps[..query_count],
                    vk::QueryResultFlags::TYPE_64,
                )
            };
            if queried.is_ok() && stamps[1] >= stamps[2] && stamps[2] >= stamps[0] {
                self.stats.timed_batches += 1;
                let ms = self.base.timestamp_period_ns / 1e6;
                if let Some(end) = self.previous_end {
                    self.stats.queue_gap_ms += stamps[0].saturating_sub(end) as f64 * ms;
                }
                self.previous_end = Some(stamps[1]);
                for pair in stamps[3..query_count].chunks_exact(2) {
                    self.stats.compute_span_ms += pair[1].saturating_sub(pair[0]) as f64 * ms;
                }
                self.stats.upload_ms +=
                    (stamps[2] - stamps[0]) as f64 * self.base.timestamp_period_ns / 1e6;
                Some((stamps[1] - stamps[0]) as f64 * self.base.timestamp_period_ns / 1e6)
            } else {
                self.previous_end = None;
                None
            }
        };

        let mut moe_branch = vec![0.0f32; input.len()];
        {
            let staging = &self.buffers[B_STAGE_OUT];
            let ptr = self.base.map_buffer(staging)?;
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    ptr,
                    if gpu_reduce {
                        input.len() * 4
                    } else {
                        experts * input.len() * 4
                    },
                )
            };
            if gpu_reduce {
                for (column, sum) in moe_branch.iter_mut().enumerate() {
                    let at = column * 4;
                    let value = f32::from_le_bytes([
                        bytes[at],
                        bytes[at + 1],
                        bytes[at + 2],
                        bytes[at + 3],
                    ]);
                    *sum = value;
                }
            } else {
                for (index, weight) in route_weights.iter().copied().enumerate() {
                    for (column, sum) in moe_branch.iter_mut().enumerate() {
                        let at = (index * input.len() + column) * 4;
                        let value = f32::from_le_bytes([
                            bytes[at],
                            bytes[at + 1],
                            bytes[at + 2],
                            bytes[at + 3],
                        ]);
                        *sum += weight * value;
                    }
                }
            }
            self.base.unmap_buffer(staging);
        }

        let bytes_h2d = hidden_bytes + misses as u64 * (packed_total + scales_bytes);
        let bytes_d2h = experts as u64 * hidden_bytes;
        let dispatches = experts as u64 * 4;
        crate::profile::add_duration(crate::profile::Category::VulkanHost, host_start.elapsed());
        let host_ms = host_start.elapsed().as_secs_f64() * 1e3;
        self.stats.batches += 1;
        self.stats.experts += experts as u64;
        self.stats.dispatches += dispatches;
        self.stats.host_ms += host_ms;
        self.stats.staging_ms += staging_ms;
        self.stats.gpu_ms += gpu_ms.unwrap_or(0.0);
        self.stats.bytes_h2d += bytes_h2d;
        self.stats.bytes_d2h += bytes_d2h;
        Ok((
            moe_branch,
            ExpertBatchTiming {
                host_ms,
                staging_ms,
                gpu_ms,
                bytes_h2d,
                bytes_d2h,
                dispatches,
                experts,
            },
        ))
    }
}

impl Drop for GpuExpertExecutor {
    fn drop(&mut self) {
        unsafe {
            let _ = self.base.device.device_wait_idle();
            self.base
                .device
                .free_command_buffers(self.base.command_pool, &[self.command_buffer]);
            self.base.device.destroy_fence(self.fence, None);
            self.base
                .device
                .destroy_descriptor_pool(self.expert_descriptor_pool, None);
            self.base.device.destroy_pipeline(self.silu_pipeline, None);
            self.base
                .device
                .destroy_pipeline(self.reduce_pipeline, None);
            self.base
                .device
                .destroy_pipeline_layout(self.silu_pipeline_layout, None);
            self.base
                .device
                .destroy_descriptor_set_layout(self.silu_descriptor_set_layout, None);
        }
        for buffer in self.buffers.drain(..) {
            self.base.free_buffer(buffer);
        }
    }
}

// Persistent Vulkan F16 dense matvec executor (projections / LM head).
// Included textually in gpu.rs to reuse GpuInt4 device/queue/pools and the
// shared VRAM allocation accounting. Buffers, pipeline, descriptor set,
// command buffer and fence are allocated once; each call refills staging
// memory, records one submission, and waits on the persistent fence.

const F16_SPV_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/f16_matvec.spv"));
const F16_GEMM_SPV_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/f16_gemm.spv"));

#[derive(Clone, Copy, Debug)]
pub struct GpuDenseConfig {
    pub max_input: usize,
    pub max_output: usize,
    pub max_batch: usize,
    pub max_weight_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DenseTiming {
    pub host_ms: f64,
    pub staging_ms: f64,
    pub gpu_ms: Option<f64>,
    pub bytes_h2d: u64,
    pub bytes_d2h: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuDenseStats {
    pub calls: u64,
    pub host_ms: f64,
    pub staging_ms: f64,
    pub gpu_ms: f64,
    pub bytes_h2d: u64,
    pub bytes_d2h: u64,
    pub allocated_bytes: u64,
    pub vram_budget_bytes: u64,
}

const D_INPUT: usize = 0;
const D_WEIGHTS: usize = 1;
const D_OUTPUT: usize = 2;
const D_STAGE_IN: usize = 3;
const D_STAGE_OUT: usize = 4;
const D_PARAMS: usize = 5;

pub struct GpuDenseExecutor {
    base: GpuInt4,
    buffers: Vec<GpuBuffer>,
    pipeline: vk::Pipeline,
    batch_pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    command_buffer: vk::CommandBuffer,
    fence: vk::Fence,
    max_input: usize,
    max_output: usize,
    max_batch: usize,
    max_weight_bytes: u64,
    stats: GpuDenseStats,
}

impl GpuDenseExecutor {
    pub fn new(config: GpuDenseConfig) -> Result<Self, String> {
        if config.max_input == 0
            || !config.max_input.is_multiple_of(2)
            || config.max_output == 0
            || config.max_batch == 0
            || config.max_weight_bytes == 0
        {
            return Err("invalid GPU dense dimensions".to_string());
        }
        let mut base = GpuInt4::new()?;
        let device = base.device.clone();
        let storage_dst = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let host_props =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let stage_in_bytes =
            config.max_weight_bytes + (config.max_input * config.max_batch * 4) as u64;
        let specs: [(u64, vk::BufferUsageFlags, vk::MemoryPropertyFlags); 6] = [
            (
                (config.max_input * config.max_batch * 4) as u64,
                storage_dst,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                config.max_weight_bytes,
                storage_dst,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                (config.max_output * config.max_batch * 4) as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ),
            (
                stage_in_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC,
                host_props,
            ),
            (
                (config.max_output * config.max_batch * 4) as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                host_props,
            ),
            (16, vk::BufferUsageFlags::UNIFORM_BUFFER, host_props),
        ];
        let mut buffers: Vec<GpuBuffer> = Vec::new();
        for (size, usage, props) in specs {
            match base.alloc_buffer(size, usage, props) {
                Ok(buffer) => buffers.push(buffer),
                Err(e) => {
                    for b in buffers.drain(..) {
                        base.free_buffer(b);
                    }
                    return Err(e);
                }
            }
        }

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let descriptor_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| format!("creating dense descriptor set layout: {e}"))?;
        let pipeline_layout = unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[descriptor_set_layout]),
                None,
            )
        }
        .map_err(|e| format!("creating dense pipeline layout: {e}"))?;
        let pipeline = build_compute_pipeline(&device, pipeline_layout, F16_SPV_BYTES)?;
        let batch_pipeline = build_compute_pipeline(&device, pipeline_layout, F16_GEMM_SPV_BYTES)?;
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(4),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(2),
        ];
        let descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("creating dense descriptor pool: {e}"))?;
        let sets = unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(descriptor_pool)
                    .set_layouts(&[descriptor_set_layout]),
            )
        }
        .map_err(|e| format!("allocating dense descriptor set: {e}"))?;
        let set = sets[0];
        let infos = [
            desc_info(buffers[D_INPUT].buffer, 0, buffers[D_INPUT].allocation_size),
            desc_info(
                buffers[D_WEIGHTS].buffer,
                0,
                buffers[D_WEIGHTS].allocation_size,
            ),
            desc_info(
                buffers[D_OUTPUT].buffer,
                0,
                buffers[D_OUTPUT].allocation_size,
            ),
            desc_info(buffers[D_PARAMS].buffer, 0, 16),
        ];
        let types = [
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
        ];
        let writes = infos
            .iter()
            .zip(types.iter())
            .enumerate()
            .map(|(i, (info, ty))| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(*ty)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect::<Vec<_>>();
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
        }
        let command_buffer = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(base.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("allocating dense command buffer: {e}"))?[0];
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("creating dense fence: {e}"))?;

        Ok(Self {
            stats: GpuDenseStats {
                vram_budget_bytes: MAX_VRAM_BYTES,
                ..GpuDenseStats::default()
            },
            base,
            buffers,
            pipeline,
            batch_pipeline,
            pipeline_layout,
            descriptor_set_layout,
            descriptor_pool,
            descriptor_set: set,
            command_buffer,
            fence,
            max_input: config.max_input,
            max_output: config.max_output,
            max_batch: config.max_batch,
            max_weight_bytes: config.max_weight_bytes,
        })
    }

    pub fn device_info(&self) -> GpuDeviceInfo {
        self.base.device_info()
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.base.vram_allocated
    }

    pub fn stats(&self) -> GpuDenseStats {
        GpuDenseStats {
            allocated_bytes: self.base.vram_allocated,
            ..self.stats
        }
    }

    pub fn run_f16_gemm(
        &mut self,
        inputs: &[&[f32]],
        weights: &[u8],
        output_width: usize,
    ) -> Result<(Vec<Vec<f32>>, DenseTiming), String> {
        let host_start = Instant::now();
        if inputs.is_empty()
            || inputs.len() > self.max_batch
            || inputs.iter().any(|input| {
                input.is_empty() || !input.len().is_multiple_of(2) || input.len() > self.max_input
            })
            || output_width == 0
            || output_width > self.max_output
        {
            return Err("invalid GPU dense GEMM shapes".to_string());
        }
        let input_width = inputs[0].len();
        if inputs.iter().any(|input| input.len() != input_width)
            || weights.len() != output_width * input_width * 2
            || weights.len() as u64 > self.max_weight_bytes
        {
            return Err("GPU dense GEMM dimensions do not match".to_string());
        }
        let batch = inputs.len();
        let input_bytes = (batch * input_width * 4) as u64;
        let weight_bytes = weights.len() as u64;
        let output_bytes = (batch * output_width * 4) as u64;
        let staging_start = Instant::now();
        {
            let staging = &self.buffers[D_STAGE_IN];
            let ptr = self.base.map_buffer(staging)?;
            let dst = unsafe {
                std::slice::from_raw_parts_mut(ptr, (input_bytes + weight_bytes) as usize)
            };
            for (row, input) in inputs.iter().enumerate() {
                for (column, value) in input.iter().enumerate() {
                    let at = (row * input_width + column) * 4;
                    dst[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
            dst[input_bytes as usize..].copy_from_slice(weights);
            self.base.unmap_buffer(staging);
        }
        {
            let params = &self.buffers[D_PARAMS];
            let ptr = self.base.map_buffer(params)?;
            let values = [input_width as u32, output_width as u32, batch as u32];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    values.as_ptr() as *const u8,
                    ptr,
                    std::mem::size_of_val(&values),
                );
            }
            self.base.unmap_buffer(params);
        }
        let staging_ms = staging_start.elapsed().as_secs_f64() * 1e3;
        let device = self.base.device.clone();
        let cmd = self.command_buffer;
        let stage_in = self.buffers[D_STAGE_IN].buffer;
        let input_b = self.buffers[D_INPUT].buffer;
        let weights_b = self.buffers[D_WEIGHTS].buffer;
        let output_b = self.buffers[D_OUTPUT].buffer;
        let stage_out = self.buffers[D_STAGE_OUT].buffer;
        let record_result: Result<(), String> = (|| {
            unsafe {
                device
                    .reset_command_pool(self.base.command_pool, vk::CommandPoolResetFlags::empty())
            }
            .map_err(|e| format!("resetting dense GEMM command pool: {e}"))?;
            unsafe { device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()) }
                .map_err(|e| format!("beginning dense GEMM command buffer: {e}"))?;
            unsafe {
                device.cmd_reset_query_pool(cmd, self.base.query_pool, 0, 2);
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    self.base.query_pool,
                    0,
                );
                device.cmd_copy_buffer(
                    cmd,
                    stage_in,
                    input_b,
                    &[vk::BufferCopy::default().size(input_bytes)],
                );
                device.cmd_copy_buffer(
                    cmd,
                    stage_in,
                    weights_b,
                    &[vk::BufferCopy::default()
                        .src_offset(input_bytes)
                        .size(weight_bytes)],
                );
                let barriers = [
                    buffer_barrier(
                        input_b,
                        input_bytes,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    buffer_barrier(
                        weights_b,
                        weight_bytes,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                ];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &barriers,
                    &[],
                );
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.batch_pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[self.descriptor_set],
                    &[],
                );
                device.cmd_dispatch(cmd, output_width as u32, batch as u32, 1);
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[buffer_barrier(
                        output_b,
                        output_bytes,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    )],
                    &[],
                );
                device.cmd_copy_buffer(
                    cmd,
                    output_b,
                    stage_out,
                    &[vk::BufferCopy::default().size(output_bytes)],
                );
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.base.query_pool,
                    1,
                );
            }
            unsafe { device.end_command_buffer(cmd) }
                .map_err(|e| format!("ending dense GEMM command buffer: {e}"))?;
            Ok(())
        })();
        record_result?;
        unsafe { device.reset_fences(&[self.fence]) }
            .map_err(|e| format!("resetting dense GEMM fence: {e}"))?;
        unsafe {
            device.queue_submit(
                self.base.queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                self.fence,
            )
        }
        .map_err(|e| format!("submitting dense GEMM: {e}"))?;
        let wait_start = Instant::now();
        unsafe { device.wait_for_fences(&[self.fence], true, u64::MAX) }
            .map_err(|e| format!("waiting for dense GEMM: {e}"))?;
        let _fence_ms = wait_start.elapsed().as_secs_f64() * 1e3;
        let gpu_ms = unsafe {
            let mut stamps = [0u64; 2];
            device
                .get_query_pool_results(
                    self.base.query_pool,
                    0,
                    &mut stamps,
                    vk::QueryResultFlags::TYPE_64,
                )
                .ok()
                .filter(|_| stamps[1] >= stamps[0])
                .map(|_| (stamps[1] - stamps[0]) as f64 * self.base.timestamp_period_ns / 1e6)
        };
        let mut output = vec![vec![0.0f32; output_width]; batch];
        {
            let staging = &self.buffers[D_STAGE_OUT];
            let ptr = self.base.map_buffer(staging)?;
            let bytes = unsafe { std::slice::from_raw_parts(ptr, output_bytes as usize) };
            for (row, values) in output.iter_mut().enumerate() {
                for (column, value) in values.iter_mut().enumerate() {
                    let at = (row * output_width + column) * 4;
                    *value = f32::from_le_bytes([
                        bytes[at],
                        bytes[at + 1],
                        bytes[at + 2],
                        bytes[at + 3],
                    ]);
                }
            }
            self.base.unmap_buffer(staging);
        }
        self.stats.calls += 1;
        self.stats.host_ms += host_start.elapsed().as_secs_f64() * 1e3;
        self.stats.staging_ms += staging_ms;
        self.stats.gpu_ms += gpu_ms.unwrap_or(0.0);
        self.stats.bytes_h2d += input_bytes + weight_bytes;
        self.stats.bytes_d2h += output_bytes;
        Ok((
            output,
            DenseTiming {
                host_ms: host_start.elapsed().as_secs_f64() * 1e3,
                staging_ms,
                gpu_ms,
                bytes_h2d: input_bytes + weight_bytes,
                bytes_d2h: output_bytes,
            },
        ))
    }

    pub fn run_f16_matvec(
        &mut self,
        input: &[f32],
        weights: &[u8],
        output_width: usize,
    ) -> Result<(Vec<f32>, DenseTiming), String> {
        let host_start = Instant::now();
        if input.is_empty()
            || !input.len().is_multiple_of(2)
            || input.len() > self.max_input
            || output_width == 0
            || output_width > self.max_output
            || weights.len() != output_width * input.len() * 2
            || weights.len() as u64 > self.max_weight_bytes
        {
            return Err("invalid GPU dense matvec shapes".to_string());
        }
        let input_bytes = (input.len() * 4) as u64;
        let weight_bytes = weights.len() as u64;
        let output_bytes = (output_width * 4) as u64;

        let staging_start = Instant::now();
        {
            let staging = &self.buffers[D_STAGE_IN];
            let ptr = self.base.map_buffer(staging)?;
            let dst = unsafe {
                std::slice::from_raw_parts_mut(ptr, (input_bytes + weight_bytes) as usize)
            };
            for (i, value) in input.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
            dst[input_bytes as usize..].copy_from_slice(weights);
            self.base.unmap_buffer(staging);
        }
        {
            let params_buf = &self.buffers[D_PARAMS];
            let ptr = self.base.map_buffer(params_buf)?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    &(input.len() as u32) as *const u32 as *const u8,
                    ptr,
                    4,
                );
                std::ptr::copy_nonoverlapping(
                    &(output_width as u32) as *const u32 as *const u8,
                    ptr.add(4),
                    4,
                );
            }
            self.base.unmap_buffer(params_buf);
        }
        let staging_ms = staging_start.elapsed().as_secs_f64() * 1e3;

        let device = self.base.device.clone();
        let cmd = self.command_buffer;
        let queue = self.base.queue;
        let set = self.descriptor_set;
        let input_b = self.buffers[D_INPUT].buffer;
        let weights_b = self.buffers[D_WEIGHTS].buffer;
        let output_b = self.buffers[D_OUTPUT].buffer;
        let stage_in = self.buffers[D_STAGE_IN].buffer;
        let stage_out = self.buffers[D_STAGE_OUT].buffer;

        let record_result: Result<(), String> = (|| {
            unsafe {
                device
                    .reset_command_pool(self.base.command_pool, vk::CommandPoolResetFlags::empty())
            }
            .map_err(|e| format!("resetting dense command pool: {e}"))?;
            unsafe { device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()) }
                .map_err(|e| format!("beginning dense command buffer: {e}"))?;
            unsafe {
                device.cmd_reset_query_pool(cmd, self.base.query_pool, 0, 2);
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    self.base.query_pool,
                    0,
                );
                let in_copy = vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(0)
                    .size(input_bytes);
                device.cmd_copy_buffer(cmd, stage_in, input_b, &[in_copy]);
                let w_copy = vk::BufferCopy::default()
                    .src_offset(input_bytes)
                    .dst_offset(0)
                    .size(weight_bytes);
                device.cmd_copy_buffer(cmd, stage_in, weights_b, &[w_copy]);
                let upload_barriers = [
                    buffer_barrier(
                        input_b,
                        input_bytes,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    buffer_barrier(
                        weights_b,
                        weight_bytes,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                ];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &upload_barriers,
                    &[],
                );
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    &[set],
                    &[],
                );
                device.cmd_dispatch(cmd, output_width as u32, 1, 1);
                let out_barrier = [buffer_barrier(
                    output_b,
                    output_bytes,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                )];
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &out_barrier,
                    &[],
                );
                let out_copy = vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(0)
                    .size(output_bytes);
                device.cmd_copy_buffer(cmd, output_b, stage_out, &[out_copy]);
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.base.query_pool,
                    1,
                );
            }
            unsafe { device.end_command_buffer(cmd) }
                .map_err(|e| format!("ending dense command buffer: {e}"))?;
            Ok(())
        })();
        record_result?;

        unsafe { device.reset_fences(&[self.fence]) }
            .map_err(|e| format!("resetting dense fence: {e}"))?;
        let command_buffers = [cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
        unsafe { device.queue_submit(queue, &[submit], self.fence) }
            .map_err(|e| format!("submitting dense matvec: {e}"))?;
        unsafe { device.wait_for_fences(&[self.fence], true, u64::MAX) }
            .map_err(|e| format!("waiting for dense matvec: {e}"))?;

        let gpu_ms = {
            let mut stamps = [0u64; 2];
            let queried = unsafe {
                device.get_query_pool_results(
                    self.base.query_pool,
                    0,
                    &mut stamps,
                    vk::QueryResultFlags::TYPE_64,
                )
            };
            if queried.is_ok() && stamps[1] >= stamps[0] {
                Some((stamps[1] - stamps[0]) as f64 * self.base.timestamp_period_ns / 1e6)
            } else {
                None
            }
        };

        let mut output = vec![0.0f32; output_width];
        {
            let staging = &self.buffers[D_STAGE_OUT];
            let ptr = self.base.map_buffer(staging)?;
            let bytes = unsafe { std::slice::from_raw_parts(ptr, output_width * 4) };
            for (i, value) in output.iter_mut().enumerate() {
                *value = f32::from_le_bytes([
                    bytes[i * 4],
                    bytes[i * 4 + 1],
                    bytes[i * 4 + 2],
                    bytes[i * 4 + 3],
                ]);
            }
            self.base.unmap_buffer(staging);
        }

        let timing = DenseTiming {
            host_ms: host_start.elapsed().as_secs_f64() * 1e3,
            staging_ms,
            gpu_ms,
            bytes_h2d: input_bytes + weight_bytes,
            bytes_d2h: output_bytes,
        };
        self.stats.calls += 1;
        self.stats.host_ms += timing.host_ms;
        self.stats.staging_ms += staging_ms;
        self.stats.gpu_ms += gpu_ms.unwrap_or(0.0);
        self.stats.bytes_h2d += timing.bytes_h2d;
        self.stats.bytes_d2h += timing.bytes_d2h;
        Ok((output, timing))
    }

    pub fn run_f16_matvec_chunked(
        &mut self,
        input: &[f32],
        weights: &[u8],
        output_width: usize,
        chunk_rows: usize,
    ) -> Result<(Vec<f32>, DenseTiming), String> {
        if chunk_rows == 0 || chunk_rows > self.max_output {
            return Err("invalid LM chunk rows".to_string());
        }
        if weights.len() != output_width * input.len() * 2 {
            return Err("LM weight size does not match dimensions".to_string());
        }
        let row_bytes = input.len() * 2;
        let mut output = Vec::with_capacity(output_width);
        let mut totals = DenseTiming::default();
        let mut gpu_sum = 0.0f64;
        let mut any_gpu = false;
        for chunk_start in (0..output_width).step_by(chunk_rows) {
            let rows = chunk_rows.min(output_width - chunk_start);
            let start = chunk_start * row_bytes;
            let slice = &weights[start..start + rows * row_bytes];
            let (mut out, timing) = self.run_f16_matvec(input, slice, rows)?;
            output.append(&mut out);
            totals.host_ms += timing.host_ms;
            totals.staging_ms += timing.staging_ms;
            totals.bytes_h2d += timing.bytes_h2d;
            totals.bytes_d2h += timing.bytes_d2h;
            if let Some(ms) = timing.gpu_ms {
                gpu_sum += ms;
                any_gpu = true;
            }
        }
        if any_gpu {
            totals.gpu_ms = Some(gpu_sum);
        }
        Ok((output, totals))
    }
}

impl Drop for GpuDenseExecutor {
    fn drop(&mut self) {
        unsafe {
            let _ = self.base.device.device_wait_idle();
            self.base
                .device
                .free_command_buffers(self.base.command_pool, &[self.command_buffer]);
            self.base.device.destroy_fence(self.fence, None);
            self.base
                .device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.base.device.destroy_pipeline(self.pipeline, None);
            self.base.device.destroy_pipeline(self.batch_pipeline, None);
            self.base
                .device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.base
                .device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
        }
        for buffer in self.buffers.drain(..) {
            self.base.free_buffer(buffer);
        }
    }
}
