use std::borrow::Cow;
use std::sync::mpsc;

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

use crate::dem::DemGrid;
use crate::kernel_types::{
    GpuDownsampleParams, GpuTileUniforms, OrthoGridSpec, PanFusionModel, PyramidLevel, SourceWindow,
};
use crate::rpc::RpcModel;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuAdapterSummary {
    pub index: usize,
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
    pub backend: String,
}

/// Enumerate all available GPU / Vulkan / Metal / DX12 / GL compute adapters on the host.
pub fn list_gpu_adapters() -> Vec<GpuAdapterSummary> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        flags: wgpu::InstanceFlags::empty(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY));
    adapters
        .into_iter()
        .enumerate()
        .map(|(index, adapter)| {
            let info = adapter.get_info();
            GpuAdapterSummary {
                index,
                name: info.name,
                vendor: info.vendor,
                device: info.device,
                device_type: format!("{:?}", info.device_type),
                driver: info.driver,
                driver_info: info.driver_info,
                backend: format!("{:?}", info.backend),
            }
        })
        .collect()
}

struct GpuTileBufferPool {
    uniform_buf: wgpu::Buffer,
    mss_cap: u64,
    mss_buf: wgpu::Buffer,
    pan_cap: u64,
    pan_buf: wgpu::Buffer,
    out_cap: u64,
    out_storage_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
}

/// Persistent `wgpu` compute context compiling `src/shaders/preproc.wgsl` once and reusing
/// the DEM GPU buffer and tile staging/storage buffers across all output tiles of a scene.
pub struct GpuPreprocessor {
    pub adapter_summary: GpuAdapterSummary,
    device: wgpu::Device,
    queue: wgpu::Queue,
    bind_group_layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    ds_bind_group_layout: wgpu::BindGroupLayout,
    ds_u16_pipeline: wgpu::ComputePipeline,
    ds_rgba_pipeline: wgpu::ComputePipeline,
    dem_buffer: Option<wgpu::Buffer>,
    tile_pool: Option<GpuTileBufferPool>,
}

impl GpuPreprocessor {
    /// Initialize high-performance GPU compute device (preferring discrete GPU such as RTX 4060).
    pub fn try_new() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: wgpu::InstanceFlags::empty(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY));

        // Rank adapters: DiscreteGpu > IntegratedGpu > VirtualGpu > Cpu
        let chosen =
            adapters
                .into_iter()
                .enumerate()
                .min_by_key(|(_, a)| match a.get_info().device_type {
                    wgpu::DeviceType::DiscreteGpu => 0,
                    wgpu::DeviceType::IntegratedGpu => 1,
                    wgpu::DeviceType::VirtualGpu => 2,
                    wgpu::DeviceType::Other => 3,
                    wgpu::DeviceType::Cpu => 4,
                });

        let (index, adapter) = match chosen {
            Some(pair) => pair,
            None => {
                let fallback =
                    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: None,
                        force_fallback_adapter: false,
                        apply_limit_buckets: false,
                    }))
                    .context("no compatible wgpu compute adapter found")?;
                (0, fallback)
            }
        };

        let info = adapter.get_info();
        let adapter_summary = GpuAdapterSummary {
            index,
            name: info.name.clone(),
            vendor: info.vendor,
            device: info.device,
            device_type: format!("{:?}", info.device_type),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            backend: format!("{:?}", info.backend),
        };

        let required_limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cangling-data-compute-device"),
            required_features: wgpu::Features::empty(),
            required_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .context("failed to request wgpu compute device")?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cangling-data-preproc-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/preproc.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cangling-data-bgl"),
            entries: &[
                // @binding(0): TileUniforms
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(1): DEM float32 grid
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(2): MSS packed u16 window
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(3): PAN packed u16 window
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // @binding(4): Output packed 4x u16 tile
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cangling-data-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cangling-data-ortho-pansharpen-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let ds_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cangling-data-downsample-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/downsample.wgsl").into()),
        });

        let ds_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cangling-data-downsample-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let ds_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cangling-data-downsample-layout"),
            bind_group_layouts: &[Some(&ds_bind_group_layout)],
            immediate_size: 0,
        });

        let ds_u16_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cangling-data-ds-u16-pipeline"),
            layout: Some(&ds_pipeline_layout),
            module: &ds_shader,
            entry_point: Some("downsample_u16_4ch"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let ds_rgba_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cangling-data-ds-rgba-pipeline"),
            layout: Some(&ds_pipeline_layout),
            module: &ds_shader,
            entry_point: Some("downsample_rgba8"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok(Self {
            adapter_summary,
            device,
            queue,
            bind_group_layout,
            pipeline,
            ds_bind_group_layout,
            ds_u16_pipeline,
            ds_rgba_pipeline,
            dem_buffer: None,
            tile_pool: None,
        })
    }

    /// Upload the scene's WGS84 DEM float32 grid once to GPU VRAM.
    pub fn upload_dem(&mut self, dem: &DemGrid) {
        let buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dem-storage-buffer"),
                contents: bytemuck::cast_slice(&dem.data),
                usage: wgpu::BufferUsages::STORAGE,
            });
        self.dem_buffer = Some(buf);
    }

    /// Dispatch the WGSL orthorectification + pan-sharpening compute shader for one output tile,
    /// returning `tile_w * tile_h * 4` band-interleaved `u16` values.
    #[allow(clippy::too_many_arguments)]
    pub fn process_tile(
        &mut self,
        grid: &OrthoGridSpec,
        tile_col0: usize,
        tile_row0: usize,
        tile_w: usize,
        tile_h: usize,
        dem: &DemGrid,
        mss_rpc: &RpcModel,
        mss_win: &SourceWindow,
        pan_rpc_and_win: Option<(&RpcModel, &SourceWindow)>,
        fusion: &PanFusionModel,
    ) -> Result<Vec<u16>> {
        if self.dem_buffer.is_none() {
            self.upload_dem(dem);
        }
        let dem_buf = self
            .dem_buffer
            .as_ref()
            .ok_or_else(|| anyhow!("DEM buffer missing on GPU"))?;

        let uniforms = GpuTileUniforms::build(
            grid,
            tile_col0,
            tile_row0,
            tile_w,
            tile_h,
            dem,
            mss_rpc,
            mss_win,
            pan_rpc_and_win,
            fusion,
        );

        let mss_bytes = padded_u16_cow(&mss_win.pixels);
        let max_buf_size = self.device.limits().max_storage_buffer_binding_size;
        if mss_bytes.len() as u64 > max_buf_size {
            bail!(
                "MSS source window ({} bytes) exceeds GPU max_storage_buffer_binding_size ({max_buf_size}); reduce --tile-size",
                mss_bytes.len()
            );
        }

        let dummy_pan = [0u16; 4];
        let pan_slice = pan_rpc_and_win
            .map(|(_, w)| w.pixels.as_slice())
            .unwrap_or(&dummy_pan);
        let pan_bytes = padded_u16_cow(pan_slice);
        if pan_bytes.len() as u64 > max_buf_size {
            bail!(
                "PAN source window ({} bytes) exceeds GPU max_storage_buffer_binding_size ({max_buf_size}); reduce --tile-size",
                pan_bytes.len()
            );
        }

        let mss_need = mss_bytes.len() as u64;
        let pan_need = pan_bytes.len() as u64;
        let out_u16_len = tile_w * tile_h * 4;
        let out_byte_len = (out_u16_len * std::mem::size_of::<u16>()) as u64;

        let grow_cap = |need: u64| -> u64 {
            need.saturating_add(need / 4)
                .next_multiple_of(256)
                .min(max_buf_size)
                .max(need)
        };

        if self.tile_pool.is_none() {
            let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tile-uniform-buffer"),
                size: std::mem::size_of::<GpuTileUniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mss_cap = grow_cap(mss_need);
            let mss_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mss-window-buffer"),
                size: mss_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let pan_cap = grow_cap(pan_need);
            let pan_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pan-window-buffer"),
                size: pan_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let out_cap = out_byte_len.max(256);
            let out_storage_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tile-out-storage-buffer"),
                size: out_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tile-readback-buffer"),
                size: out_cap,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.tile_pool = Some(GpuTileBufferPool {
                uniform_buf,
                mss_cap,
                mss_buf,
                pan_cap,
                pan_buf,
                out_cap,
                out_storage_buf,
                readback_buf,
            });
        }

        let pool = self.tile_pool.as_mut().expect("tile_pool initialized");
        if mss_need > pool.mss_cap {
            pool.mss_cap = grow_cap(mss_need);
            pool.mss_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mss-window-buffer"),
                size: pool.mss_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if pan_need > pool.pan_cap {
            pool.pan_cap = grow_cap(pan_need);
            pool.pan_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pan-window-buffer"),
                size: pool.pan_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if out_byte_len > pool.out_cap {
            pool.out_cap = out_byte_len;
            pool.out_storage_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tile-out-storage-buffer"),
                size: pool.out_cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            pool.readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tile-readback-buffer"),
                size: pool.out_cap,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        self.queue
            .write_buffer(&pool.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        self.queue.write_buffer(&pool.mss_buf, 0, &mss_bytes);
        self.queue.write_buffer(&pool.pan_buf, 0, &pan_bytes);

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tile-bind-group"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pool.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: dem_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pool.mss_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pool.pan_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pool.out_storage_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tile-compute-encoder"),
            });

        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ortho-pansharpen-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            let wg_x = (tile_w as u32).div_ceil(16);
            let wg_y = (tile_h as u32).div_ceil(16);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        encoder.copy_buffer_to_buffer(
            &pool.out_storage_buf,
            0,
            &pool.readback_buf,
            0,
            out_byte_len,
        );
        let sub_idx = self.queue.submit(Some(encoder.finish()));

        let (tx, rx) = mpsc::channel();
        pool.readback_buf
            .slice(..out_byte_len)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });

        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub_idx),
                timeout: None,
            })
            .map_err(|e| anyhow!("GPU poll wait failed: {e:?}"))?;

        rx.recv()
            .context("GPU readback channel closed")?
            .context("GPU buffer map_async failed")?;

        let mapped = pool
            .readback_buf
            .slice(..out_byte_len)
            .get_mapped_range()
            .map_err(|e| anyhow!("failed to get mapped GPU buffer range: {e:?}"))?;
        let out_slice: &[u16] = bytemuck::cast_slice(&mapped);
        let out_vec = out_slice.to_vec();
        drop(mapped);
        pool.readback_buf.unmap();

        Ok(out_vec)
    }

    /// Downsample a single `src_w x src_h x 4` (`u16`) tile by 2x on GPU (`ceil(src_w/2) x ceil(src_h/2) x 4`).
    pub fn downsample_u16_4ch_2x(
        &self,
        src_pixels: &[u16],
        src_w: usize,
        src_h: usize,
    ) -> Result<(usize, usize, Vec<u16>)> {
        let dst_w = src_w.div_ceil(2);
        let dst_h = src_h.div_ceil(2);
        let out_bytes = self.run_downsample_2x_raw(
            bytemuck::cast_slice(src_pixels),
            src_w,
            src_h,
            dst_w,
            dst_h,
            8, // 4 * sizeof(u16)
            true,
        )?;
        let slice: &[u16] = bytemuck::cast_slice(&out_bytes);
        Ok((dst_w, dst_h, slice.to_vec()))
    }

    /// Downsample a single `src_w x src_h x 4` (`RGBA8`) tile by 2x on GPU.
    pub fn downsample_rgba8_2x(
        &self,
        src_rgba: &[u8],
        src_w: usize,
        src_h: usize,
    ) -> Result<(usize, usize, Vec<u8>)> {
        let dst_w = src_w.div_ceil(2);
        let dst_h = src_h.div_ceil(2);
        let out_bytes = self.run_downsample_2x_raw(
            src_rgba, src_w, src_h, dst_w, dst_h, 4, // 4 * sizeof(u8)
            false,
        )?;
        Ok((dst_w, dst_h, out_bytes))
    }

    /// Chain multi-level pyramid downsampling (`factor = 4, 8, 16, 32, ...` until `max(w, h) <= 256`)
    /// directly inside GPU VRAM starting from Level-1 (`factor = 2`), returning all pyramid levels `[2, 4, 8, ...]`.
    pub fn build_u16_4ch_pyramid_from_level1(
        &self,
        level1: PyramidLevel<u16>,
    ) -> Result<Vec<PyramidLevel<u16>>> {
        self.build_u16_4ch_pyramid_from_level1_with_progress(level1, |_, _, _, _, _| {})
    }

    pub fn build_u16_4ch_pyramid_from_level1_with_progress<F>(
        &self,
        level1: PyramidLevel<u16>,
        mut on_level: F,
    ) -> Result<Vec<PyramidLevel<u16>>>
    where
        F: FnMut(usize, usize, i32, usize, usize),
    {
        let max_buf = self.device.limits().max_storage_buffer_binding_size as usize;
        let l1_bytes: &[u8] = bytemuck::cast_slice(&level1.pixels);
        if l1_bytes.len() > max_buf {
            return Ok(
                crate::cpu_kernel::build_u16_4ch_pyramid_from_level1_cpu_with_progress(
                    level1, on_level,
                ),
            );
        }

        let mut levels = Vec::new();
        let mut cur_w = level1.width;
        let mut cur_h = level1.height;
        let mut cur_factor = level1.factor;

        let mut cur_gpu_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pyramid-u16-l1-buf"),
                contents: l1_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });

        levels.push(level1);
        if cur_w.max(cur_h) <= 256 {
            return Ok(levels);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pyramid-u16-chain-encoder"),
            });
        let mut pending_readbacks: Vec<(i32, usize, usize, wgpu::Buffer)> = Vec::new();

        while cur_w.max(cur_h) > 256 {
            let next_w = cur_w.div_ceil(2);
            let next_h = cur_h.div_ceil(2);
            let next_factor = cur_factor * 2;
            let byte_len = (next_w * next_h * 8) as u64;

            let params = GpuDownsampleParams {
                dims: [cur_w as u32, cur_h as u32, next_w as u32, next_h as u32],
            };
            let ubuf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ds-u16-params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let next_gpu_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pyramid-u16-next-buf"),
                size: byte_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pyramid-u16-readback"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ds-u16-bg"),
                layout: &self.ds_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur_gpu_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: next_gpu_buf.as_entire_binding(),
                    },
                ],
            });

            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ds-u16-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.ds_u16_pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(
                    (next_w as u32).div_ceil(16),
                    (next_h as u32).div_ceil(16),
                    1,
                );
            }
            encoder.copy_buffer_to_buffer(&next_gpu_buf, 0, &readback, 0, byte_len);
            pending_readbacks.push((next_factor, next_w, next_h, readback));

            cur_gpu_buf = next_gpu_buf;
            cur_w = next_w;
            cur_h = next_h;
            cur_factor = next_factor;
        }

        let sub_idx = self.queue.submit(Some(encoder.finish()));
        let (tx, rx) = mpsc::channel();
        for (_, _, _, rb) in &pending_readbacks {
            let tx_c = tx.clone();
            rb.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx_c.send(res);
            });
        }
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub_idx),
                timeout: None,
            })
            .map_err(|e| anyhow!("GPU pyramid poll failed: {e:?}"))?;

        for _ in 0..pending_readbacks.len() {
            rx.recv()
                .context("GPU pyramid channel closed")?
                .context("GPU pyramid map_async failed")?;
        }

        let total_rb = pending_readbacks.len();
        for (idx, (factor, w, h, rb)) in pending_readbacks.into_iter().enumerate() {
            let mapped = rb
                .slice(..)
                .get_mapped_range()
                .map_err(|e| anyhow!("failed to map pyramid buffer: {e:?}"))?;
            let slice: &[u16] = bytemuck::cast_slice(&mapped);
            let pixels = slice.to_vec();
            drop(mapped);
            rb.unmap();
            levels.push(PyramidLevel {
                factor,
                width: w,
                height: h,
                pixels,
            });
            on_level(idx + 1, total_rb, factor, w, h);
        }

        Ok(levels)
    }

    /// Chain multi-level RGBA8 pyramid downsampling directly inside GPU VRAM starting from Level-1 (`factor = 2`).
    pub fn build_rgba8_pyramid_from_level1(
        &self,
        level1: PyramidLevel<u8>,
    ) -> Result<Vec<PyramidLevel<u8>>> {
        self.build_rgba8_pyramid_from_level1_with_progress(level1, |_, _, _, _, _| {})
    }

    pub fn build_rgba8_pyramid_from_level1_with_progress<F>(
        &self,
        level1: PyramidLevel<u8>,
        mut on_level: F,
    ) -> Result<Vec<PyramidLevel<u8>>>
    where
        F: FnMut(usize, usize, i32, usize, usize),
    {
        let max_buf = self.device.limits().max_storage_buffer_binding_size as usize;
        if level1.pixels.len() > max_buf {
            return Ok(
                crate::cpu_kernel::build_rgba8_pyramid_from_level1_cpu_with_progress(
                    level1, on_level,
                ),
            );
        }

        let mut levels = Vec::new();
        let mut cur_w = level1.width;
        let mut cur_h = level1.height;
        let mut cur_factor = level1.factor;

        let mut cur_gpu_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pyramid-rgba-l1-buf"),
                contents: &level1.pixels,
                usage: wgpu::BufferUsages::STORAGE,
            });

        levels.push(level1);
        if cur_w.max(cur_h) <= 256 {
            return Ok(levels);
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pyramid-rgba-chain-encoder"),
            });
        let mut pending_readbacks: Vec<(i32, usize, usize, wgpu::Buffer)> = Vec::new();

        while cur_w.max(cur_h) > 256 {
            let next_w = cur_w.div_ceil(2);
            let next_h = cur_h.div_ceil(2);
            let next_factor = cur_factor * 2;
            let byte_len = (next_w * next_h * 4) as u64;

            let params = GpuDownsampleParams {
                dims: [cur_w as u32, cur_h as u32, next_w as u32, next_h as u32],
            };
            let ubuf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("ds-rgba-params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let next_gpu_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pyramid-rgba-next-buf"),
                size: byte_len,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pyramid-rgba-readback"),
                size: byte_len,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("ds-rgba-bg"),
                layout: &self.ds_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: cur_gpu_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: next_gpu_buf.as_entire_binding(),
                    },
                ],
            });

            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("ds-rgba-pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.ds_rgba_pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(
                    (next_w as u32).div_ceil(16),
                    (next_h as u32).div_ceil(16),
                    1,
                );
            }
            encoder.copy_buffer_to_buffer(&next_gpu_buf, 0, &readback, 0, byte_len);
            pending_readbacks.push((next_factor, next_w, next_h, readback));

            cur_gpu_buf = next_gpu_buf;
            cur_w = next_w;
            cur_h = next_h;
            cur_factor = next_factor;
        }

        let sub_idx = self.queue.submit(Some(encoder.finish()));
        let (tx, rx) = mpsc::channel();
        for (_, _, _, rb) in &pending_readbacks {
            let tx_c = tx.clone();
            rb.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx_c.send(res);
            });
        }
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub_idx),
                timeout: None,
            })
            .map_err(|e| anyhow!("GPU RGBA pyramid poll failed: {e:?}"))?;

        for _ in 0..pending_readbacks.len() {
            rx.recv()
                .context("GPU RGBA pyramid channel closed")?
                .context("GPU RGBA pyramid map_async failed")?;
        }

        let total_rb = pending_readbacks.len();
        for (idx, (factor, w, h, rb)) in pending_readbacks.into_iter().enumerate() {
            let mapped = rb
                .slice(..)
                .get_mapped_range()
                .map_err(|e| anyhow!("failed to map RGBA pyramid buffer: {e:?}"))?;
            let pixels = mapped.to_vec();
            drop(mapped);
            rb.unmap();
            levels.push(PyramidLevel {
                factor,
                width: w,
                height: h,
                pixels,
            });
            on_level(idx + 1, total_rb, factor, w, h);
        }

        Ok(levels)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_downsample_2x_raw(
        &self,
        src_bytes: &[u8],
        src_w: usize,
        src_h: usize,
        dst_w: usize,
        dst_h: usize,
        bytes_per_pixel: usize,
        is_u16: bool,
    ) -> Result<Vec<u8>> {
        let params = GpuDownsampleParams {
            dims: [src_w as u32, src_h as u32, dst_w as u32, dst_h as u32],
        };
        let ubuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ds-2x-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let sbuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ds-2x-src"),
                contents: src_bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_byte_len = (dst_w * dst_h * bytes_per_pixel) as u64;
        let dbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ds-2x-dst"),
            size: out_byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ds-2x-readback"),
            size: out_byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ds-2x-bg"),
            layout: &self.ds_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dbuf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ds-2x-encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ds-2x-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(if is_u16 {
                &self.ds_u16_pipeline
            } else {
                &self.ds_rgba_pipeline
            });
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups((dst_w as u32).div_ceil(16), (dst_h as u32).div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(&dbuf, 0, &readback, 0, out_byte_len);
        let sub_idx = self.queue.submit(Some(encoder.finish()));

        let (tx, rx) = mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub_idx),
                timeout: None,
            })
            .map_err(|e| anyhow!("GPU ds-2x poll failed: {e:?}"))?;
        rx.recv()
            .context("GPU ds-2x channel closed")?
            .context("GPU ds-2x map_async failed")?;

        let mapped = readback
            .slice(..)
            .get_mapped_range()
            .map_err(|e| anyhow!("failed to map ds-2x buffer: {e:?}"))?;
        let out = mapped.to_vec();
        drop(mapped);
        readback.unmap();
        Ok(out)
    }
}

fn padded_u16_cow(src: &[u16]) -> Cow<'_, [u8]> {
    let raw: &[u8] = bytemuck::cast_slice(src);
    if raw.len().is_multiple_of(4) && !raw.is_empty() {
        Cow::Borrowed(raw)
    } else {
        let target_len = raw.len().max(4).next_multiple_of(4);
        let mut padded = Vec::with_capacity(target_len);
        padded.extend_from_slice(raw);
        padded.resize(target_len, 0);
        Cow::Owned(padded)
    }
}

#[allow(dead_code)]
fn padded_u16_bytes(src: &[u16]) -> Vec<u8> {
    padded_u16_cow(src).into_owned()
}
