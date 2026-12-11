use super::*;

pub(super) struct VulkanWaveNetTrainer {
    vk: VulkanBackend,
    indices: wgpu::Buffer,
    settings: wgpu::Buffer,
    state: wgpu::Buffer,
    readback: wgpu::Buffer,
    loss_read: wgpu::Buffer,
    gradient: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    count: u32,
}

impl VulkanWaveNetTrainer {
    pub(super) fn new(
        pair: &AudioPair,
        batch: usize,
        dilations: &[usize],
        state_data: &[[f32; 4]],
    ) -> Result<Self> {
        let vk = pollster::block_on(init_vulkan())?;
        let limits = vk.device.limits();
        let width = dilations
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_add(d))
            .context("invalid WaveNet receptive field")?;
        anyhow::ensure!(
            width <= 1024,
            "Vulkan WaveNet supports receptive fields up to 1024 samples"
        );
        let count = state_data.len() - 1;
        let partial_size = batch
            .checked_mul(count + 1)
            .and_then(|v| v.checked_mul(4))
            .context("WaveNet batch too large")?;
        let max_bytes =
            u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        anyhow::ensure!(
            batch > 0
                && batch.div_ceil(64) <= limits.max_compute_workgroups_per_dimension as usize
                && [
                    pair.x.len() * 4,
                    pair.y.len() * 4,
                    partial_size,
                    state_data.len() * 16
                ]
                .into_iter()
                .all(|s| s as u64 <= max_bytes),
            "WaveNet batch or audio exceeds Vulkan device limits"
        );
        anyhow::ensure!(
            limits.max_storage_buffers_per_shader_stage >= 7,
            "WaveNet requires seven storage buffer bindings"
        );
        let dev = &vk.device;
        use wgpu::BufferUsages as U;
        let init = |bytes: &[u8], usage| {
            dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytes,
                usage,
            })
        };
        let alloc = |size, usage| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let x = init(cast_slice(&pair.x), U::STORAGE);
        let y = init(cast_slice(&pair.y), U::STORAGE);
        let dilation = init(
            cast_slice(&dilations.iter().map(|&d| d as u32).collect::<Vec<_>>()),
            U::STORAGE,
        );
        let state = init(cast_slice(state_data), U::STORAGE | U::COPY_SRC);
        let partial = alloc(partial_size as u64, U::STORAGE);
        let indices = alloc(batch as u64 * 4, U::STORAGE | U::COPY_DST);
        let settings = alloc(32, U::STORAGE | U::COPY_DST);
        let readback = alloc(state.size(), U::COPY_DST | U::MAP_READ);
        let loss_read = alloc(4, U::COPY_DST | U::MAP_READ);
        let source = include_str!("wavenet.wgsl")
            .replace("WIDTH", &width.to_string())
            .replace("COUNT", &count.to_string());
        dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("WaveNet"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                bgl_entry(0, ro_storage()),
                bgl_entry(1, ro_storage()),
                bgl_entry(2, ro_storage()),
                bgl_entry(3, rw_storage()),
                bgl_entry(4, rw_storage()),
                bgl_entry(5, ro_storage()),
                bgl_entry(6, ro_storage()),
            ],
        });
        let bindings = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                bg_entry(0, &x),
                bg_entry(1, &y),
                bg_entry(2, &indices),
                bg_entry(3, &state),
                bg_entry(4, &partial),
                bg_entry(5, &settings),
                bg_entry(6, &dilation),
            ],
        });
        let pipeline_layout = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = |entry_point| {
            dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point,
                compilation_options: Default::default(),
            })
        };
        let gradient = pipeline("gradient");
        let update = pipeline("update");
        if let Some(error) = pollster::block_on(dev.pop_error_scope()) {
            bail!("WaveNet Vulkan pipeline: {error}");
        }
        Ok(Self {
            vk,
            indices,
            settings,
            state,
            readback,
            loss_read,
            gradient,
            update,
            bindings,
            count: count as u32,
        })
    }
    pub(super) fn step(&self, indices: &[u32], settings: [f32; 8]) -> Result<f32> {
        self.vk
            .queue
            .write_buffer(&self.indices, 0, cast_slice(indices));
        self.vk
            .queue
            .write_buffer(&self.settings, 0, cast_slice(&settings));
        let mut encoder = self.vk.device.create_command_encoder(&Default::default());
        for (pipeline, x, y) in [
            (
                &self.gradient,
                indices.len().div_ceil(64) as u32,
                self.count + 1,
            ),
            (&self.update, self.count + 1, 1),
        ] {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        encoder.copy_buffer_to_buffer(
            &self.state,
            u64::from(self.count) * 16,
            &self.loss_read,
            0,
            4,
        );
        self.vk.queue.submit(Some(encoder.finish()));
        Ok(read_f32_buffer_blocking(&self.vk.device, &self.loss_read, 1)?[0])
    }
    pub(super) fn snapshot(&self) -> Result<Vec<f32>> {
        let mut encoder = self.vk.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.state, 0, &self.readback, 0, self.state.size());
        self.vk.queue.submit(Some(encoder.finish()));
        read_f32_buffer_blocking(
            &self.vk.device,
            &self.readback,
            self.state.size() as usize / 4,
        )
    }
}
