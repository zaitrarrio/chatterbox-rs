//! Backend trait + the three backends.
//!
//! Design (following the fastwan-rs `Backend` philosophy — a deliberately
//! small, fused op vocabulary; flat contiguous buffers; dtype conversion
//! at the upload/download boundary; see `docs/REUSE.md`):
//!
//! - [`Backend`] exposes only the ops the model hot path needs. Everything
//!   else runs on the host [`Tensor`] (CPU reference), which is also what
//!   every GPU kernel is checked against (`fastwan check` discipline).
//! - [`CpuBackend`]: full implementation, pure Rust. The default.
//! - [`CudaBackend`] (feature `cuda`): cudarc directly — cuBLAS SGEMM for
//!   matmul, host fallback for elementwise ops (custom NVRTC kernels are
//!   a v0.2 item). Needs libcuda + a GPU at runtime; compiles without one.
//! - [`WgpuBackend`] (feature `webgpu`): wgpu + hand-written WGSL
//!   (see `shaders.rs`). `matmul`/`add`/`mul` are real compute
//!   dispatches. On native targets the calls are synchronous (poll-wait);
//!   on wasm32 the sync readback returns `NotImplemented` because WebGPU
//!   completion is driven by the browser event loop — the v0.1 wasm build
//!   therefore runs the model on CPU with the wgpu device available for
//!   the async path (v0.2: `JsFuture` promise bridge + async model forward).
//!
//! Backend selection is explicit: there is no generic `gpu` flag.
//! `cpu` (default) / `cuda` (cudarc) / `webgpu` (wgpu/WebGPU).

#[allow(unused_imports)]
use crate::error::{ChatterboxError, Result};
use crate::tensor::Tensor;

/// Which compute device the pipeline should use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceKind {
    #[default]
    Cpu,
    Cuda(usize),
    WebGpu,
}

/// The small op vocabulary every backend implements.
pub trait Backend {
    fn name(&self) -> &'static str;
    fn device(&self) -> DeviceKind;
    /// 2-D matmul [M,K] x [K,N] → [M,N].
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor>;
    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor>;
    fn mul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor>;
    /// RMSNorm over the last dim (gamma [dim], eps).
    fn rmsnorm(&self, x: &Tensor, gamma: &Tensor, eps: f64) -> Result<Tensor>;
}

// ---------------------------------------------------------------------------
// CPU
// ---------------------------------------------------------------------------

/// Pure-Rust CPU backend (plain loops, no BLAS).
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuBackend;

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }
    fn device(&self) -> DeviceKind {
        DeviceKind::Cpu
    }
    fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        a.matmul(b)
    }
    fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        a.add(b)
    }
    fn mul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        a.mul(b)
    }
    fn rmsnorm(&self, x: &Tensor, gamma: &Tensor, eps: f64) -> Result<Tensor> {
        crate::nn::rms_norm(x, gamma, eps)
    }
}

// ---------------------------------------------------------------------------
// CUDA (cudarc, direct)
// ---------------------------------------------------------------------------

/// Native GPU backend via cudarc (CUDA driver API + cuBLAS).
/// Only compiled with `--features cuda`.
#[cfg(feature = "cuda")]
pub mod cuda_backend {
    use super::*;
    use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
    use cudarc::driver::{CudaContext, CudaSlice};
    use std::sync::Arc;

    pub struct CudaBackend {
        pub device: Arc<CudaContext>,
        pub stream: Arc<cudarc::driver::CudaStream>,
        pub blas: CudaBlas,
        pub ordinal: usize,
    }

    impl CudaBackend {
        /// Open CUDA device `ordinal`. Fails cleanly (no panic) when no
        /// GPU / libcuda is present — the CLI then falls back to CPU.
        pub fn new(ordinal: usize) -> Result<Self> {
            let device = CudaContext::new(ordinal)
                .map_err(|e| ChatterboxError::Gpu(format!("cudarc device {ordinal}: {e:?}")))?;
            let stream = device.default_stream();
            let blas = CudaBlas::new(stream.clone())
                .map_err(|e| ChatterboxError::Gpu(format!("cublas init: {e:?}")))?;
            Ok(Self {
                device,
                stream,
                blas,
                ordinal,
            })
        }

        fn upload(&self, t: &Tensor) -> Result<CudaSlice<f32>> {
            let stream = self.device.default_stream();
            let mut buf = self
                .stream
                .alloc_zeros::<f32>(t.numel())
                .map_err(|e| ChatterboxError::Gpu(format!("{e:?}")))?;
            stream
                .memcpy_htod(&t.data, &mut buf)
                .map_err(|e| ChatterboxError::Gpu(format!("{e:?}")))?;
            Ok(buf)
        }

        fn download(&self, buf: &CudaSlice<f32>, n: usize) -> Result<Vec<f32>> {
            let stream = self.device.default_stream();
            let mut out = vec![0.0f32; n];
            stream
                .memcpy_dtoh(buf, &mut out)
                .map_err(|e| ChatterboxError::Gpu(format!("{e:?}")))?;
            Ok(out)
        }
    }

    impl Backend for CudaBackend {
        fn name(&self) -> &'static str {
            "cuda (cudarc)"
        }
        fn device(&self) -> DeviceKind {
            DeviceKind::Cuda(self.ordinal)
        }

        /// cuBLAS SGEMM. cuBLAS is column-major, so a row-major
        /// C[M,N] = A[M,K] @ B[K,N] is computed as C^T[N,M] =
        /// B^T[N,K] @ A^T[K,M] with both inputs transposed.
        fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
            if a.ndim() != 2 || b.ndim() != 2 || a.shape[1] != b.shape[0] {
                return Err(ChatterboxError::Shape(format!(
                    "cuda matmul {:?} x {:?}",
                    a.shape, b.shape
                )));
            }
            let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
            let da = self.upload(a)?;
            let db = self.upload(b)?;
            let mut dc = self
                .stream
                .alloc_zeros::<f32>(m * n)
                .map_err(|e| ChatterboxError::Gpu(format!("{e:?}")))?;
            let cfg = GemmConfig {
                transa: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
                transb: cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T,
                m: n as i32,
                n: m as i32,
                k: k as i32,
                alpha: 1.0f32,
                lda: n as i32,
                ldb: k as i32,
                beta: 0.0f32,
                ldc: n as i32,
            };
            unsafe {
                self.blas
                    .gemm(cfg, &db, &da, &mut dc)
                    .map_err(|e| ChatterboxError::Gpu(format!("sgemm: {e:?}")))?;
            }
            let data = self.download(&dc, m * n)?;
            Tensor::new(vec![m, n], data)
        }

        /// Host fallback (documented): elementwise kernels via NVRTC are
        /// a v0.2 item; the round-trip cost is acceptable for v0.1.
        fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
            a.add(b)
        }
        fn mul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
            a.mul(b)
        }
        fn rmsnorm(&self, x: &Tensor, gamma: &Tensor, eps: f64) -> Result<Tensor> {
            crate::nn::rms_norm(x, gamma, eps)
        }
    }
}

// ---------------------------------------------------------------------------
// WebGPU (wgpu + WGSL)
// ---------------------------------------------------------------------------

/// WebGPU backend via wgpu + hand-written WGSL.
/// Only compiled with `--features webgpu`.
#[cfg(feature = "webgpu")]
pub mod wgpu_backend {
    use super::*;
    use crate::shaders::{ADD_WGSL, MATMUL_WGSL, MUL_WGSL, RMSNORM_WGSL};

    pub struct WgpuBackend {
        pub device: wgpu::Device,
        pub queue: wgpu::Queue,
        matmul_pipeline: wgpu::ComputePipeline,
        add_pipeline: wgpu::ComputePipeline,
        mul_pipeline: wgpu::ComputePipeline,
        rmsnorm_pipeline: wgpu::ComputePipeline,
    }

    impl WgpuBackend {
        /// Async constructor: requests a high-performance adapter and a
        /// device. On native targets callers block with `pollster`
        /// (`new_blocking`); on wasm32 callers await it from JS.
        pub async fn new_async() -> Result<Self> {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                flags: wgpu::InstanceFlags::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                backend_options: wgpu::BackendOptions::default(),
                display: None,
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|e| ChatterboxError::Gpu(format!("no WebGPU adapter: {e:?}")))?;
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("chatterbox"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits::default(),
                    ..Default::default()
                })
                .await
                .map_err(|e| ChatterboxError::Gpu(format!("request_device: {e:?}")))?;
            let matmul_pipeline = make_pipeline(&device, "matmul", MATMUL_WGSL);
            let add_pipeline = make_pipeline(&device, "add", ADD_WGSL);
            let mul_pipeline = make_pipeline(&device, "mul", MUL_WGSL);
            let rmsnorm_pipeline = make_pipeline(&device, "rmsnorm", RMSNORM_WGSL);
            Ok(Self {
                device,
                queue,
                matmul_pipeline,
                add_pipeline,
                mul_pipeline,
                rmsnorm_pipeline,
            })
        }

        /// Blocking constructor for native targets.
        #[cfg(not(target_arch = "wasm32"))]
        pub fn new_blocking() -> Result<Self> {
            pollster::block_on(Self::new_async())
        }

        fn storage_buffer(&self, data: &[f32]) -> wgpu::Buffer {
            use wgpu::util::DeviceExt;
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: f32_slice_to_bytes(data),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                })
        }

        /// Dispatch one compute shader over two input buffers.
        /// Returns the output buffer (STORAGE | COPY_SRC) of `out_numel` f32s.
        fn run_compute(
            &self,
            pipeline: &wgpu::ComputePipeline,
            a: &wgpu::Buffer,
            b: &wgpu::Buffer,
            param_bytes: &[u8],
            workgroups: (u32, u32, u32),
            out_numel: usize,
        ) -> wgpu::Buffer {
            let out = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("out"),
                size: (out_numel * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let param = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("param"),
                size: param_bytes.len().max(4) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&param, 0, param_bytes);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: a.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: param.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
            }
            self.queue.submit(Some(encoder.finish()));
            out
        }

        /// Read a storage buffer back to the host. Native: poll-wait.
        /// wasm32: returns `NotImplemented` — WebGPU readback completes
        /// from the browser event loop, so the wasm crate must use an
        /// async readback (v0.2: `JsFuture` promise bridge). Until then
        /// the wasm model forward runs on CPU.
        fn readback(&self, buf: &wgpu::Buffer, n: usize) -> Result<Vec<f32>> {
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: (n * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, (n * 4) as u64);
            self.queue.submit(Some(encoder.finish()));
            #[cfg(not(target_arch = "wasm32"))]
            {
                let slice = staging.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
                rx.recv()
                    .map_err(|_| ChatterboxError::Gpu("map_async channel closed".into()))?
                    .map_err(|e| ChatterboxError::Gpu(format!("map_async: {e:?}")))?;
                let data = slice
                    .get_mapped_range()
                    .map_err(|e| ChatterboxError::Gpu(format!("get_mapped_range: {e:?}")))?;
                let (chunks, _) = data.as_chunks::<4>();
                let out: Vec<f32> = chunks.iter().map(|c| f32::from_le_bytes(*c)).collect();
                drop(data);
                staging.unmap();
                Ok(out)
            }
            #[cfg(target_arch = "wasm32")]
            {
                let _ = staging;
                crate::error::unimplemented(
                    "WebGPU readback on wasm32 needs an async context (v0.2: JsFuture promise bridge); sync model forward runs on CPU in v0.1",
                )
            }
        }

        fn elementwise(
            &self,
            pipeline: &wgpu::ComputePipeline,
            a: &Tensor,
            b: &Tensor,
        ) -> Result<Tensor> {
            if a.shape != b.shape {
                return Err(ChatterboxError::Shape(format!(
                    "wgpu elementwise {:?} vs {:?}",
                    a.shape, b.shape
                )));
            }
            let n = a.numel();
            let ba = self.storage_buffer(&a.data);
            let bb = self.storage_buffer(&b.data);
            let out = self.run_compute(
                pipeline,
                &ba,
                &bb,
                u32_slice_to_bytes(&[n as u32]),
                (n.div_ceil(256) as u32, 1, 1),
                n,
            );
            let data = self.readback(&out, n)?;
            Tensor::new(a.shape.clone(), data)
        }
    }

    fn make_pipeline(device: &wgpu::Device, label: &str, wgsl: &str) -> wgpu::ComputePipeline {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        })
    }

    /// f32 slice → byte slice (alignment-safe: `Vec<f32>` is 4-byte aligned).
    fn f32_slice_to_bytes(data: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) }
    }

    fn u32_slice_to_bytes(data: &[u32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) }
    }

    impl Backend for WgpuBackend {
        fn name(&self) -> &'static str {
            "webgpu (wgpu + WGSL)"
        }
        fn device(&self) -> DeviceKind {
            DeviceKind::WebGpu
        }
        fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
            if a.ndim() != 2 || b.ndim() != 2 || a.shape[1] != b.shape[0] {
                return Err(ChatterboxError::Shape(format!(
                    "wgpu matmul {:?} x {:?}",
                    a.shape, b.shape
                )));
            }
            let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
            let ba = self.storage_buffer(&a.data);
            let bb = self.storage_buffer(&b.data);
            let dims: [u32; 3] = [m as u32, n as u32, k as u32];
            let out = self.run_compute(
                &self.matmul_pipeline,
                &ba,
                &bb,
                u32_slice_to_bytes(&dims),
                (n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1),
                m * n,
            );
            let data = self.readback(&out, m * n)?;
            Tensor::new(vec![m, n], data)
        }
        fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
            self.elementwise(&self.add_pipeline, a, b)
        }
        fn mul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
            self.elementwise(&self.mul_pipeline, a, b)
        }
        fn rmsnorm(&self, x: &Tensor, gamma: &Tensor, eps: f64) -> Result<Tensor> {
            // v0.1: RMSNorm stays on the host (the WGSL kernel exists and
            // is compiled at init, but its uniform param packing for
            // (rows, dim, eps) needs a 16-byte-aligned struct — wire it in
            // v0.2 alongside the async readback).
            let _ = (&self.rmsnorm_pipeline, eps);
            crate::nn::rms_norm(x, gamma, eps)
        }
    }
}
