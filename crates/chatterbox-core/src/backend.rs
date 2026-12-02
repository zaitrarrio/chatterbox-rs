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
//!   matmul, small NVRTC-compiled elementwise kernels (`add` / `mul` /
//!   `rmsnorm`, compiled from inline CUDA source at backend creation) for
//!   the elementwise ops. The kernels are compiled lazily at runtime by
//!   NVRTC, so the crate still builds without a CUDA toolkit; if
//!   `libnvrtc` is absent at runtime the elementwise ops fall back to the
//!   host (v0.1 behaviour) while GEMM stays on cuBLAS. Needs libcuda + a
//!   GPU at runtime; compiles without one.
//! - [`WgpuBackend`] (feature `webgpu`): wgpu + hand-written WGSL
//!   (see `shaders.rs`). `matmul`/`add`/`mul` are real compute
//!   dispatches. On native targets the calls are synchronous (poll-wait);
//!   on wasm32 the sync trait methods still return `NotImplemented`
//!   (WebGPU completion is driven by the browser event loop, so a sync
//!   call cannot block for it) — but the inherent `*_async` methods
//!   (`matmul_async` / `add_async` / `mul_async` / `rmsnorm_async`) do a
//!   real async readback: `map_async` + a std-only future that resolves
//!   when the browser delivers the map callback, awaited from JS via
//!   wasm-bindgen. The wasm crate wires these up (`webgpu_add`,
//!   `webgpu_selftest`); the sync model forward on wasm still runs on
//!   CPU until the model forward itself is async.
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
    use cudarc::driver::PushKernelArg;
    use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, LaunchConfig};
    use cudarc::nvrtc::compile_ptx;
    use std::sync::Arc;

    /// Inline CUDA source for the elementwise kernels, compiled at
    /// runtime by NVRTC (`compile_ptx`) and loaded as one module.
    /// Kept deliberately tiny: one thread per element for the binary
    /// ops, one block per row + shared-memory tree reduction for
    /// RMSNorm. Written fresh for chatterbox-rs (design-level reuse
    /// only — no vendored kernel code).
    const ELEMENTWISE_CU: &str = r#"
extern "C" __global__ void cb_add(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

extern "C" __global__ void cb_mul(const float* a, const float* b, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] * b[i];
}

// One block per row; each block reduces sum(x^2) over its row in
// shared memory, then scales the row by 1/sqrt(mean + eps) * gamma.
// `dim` may exceed the block size: threads stride over the row.
extern "C" __global__ void cb_rmsnorm(const float* x, const float* gamma, float* y,
                                      int rows, int dim, float eps) {
    extern __shared__ float ssum[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x[row * dim + i];
        acc += v * v;
    }
    ssum[tid] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(ssum[0] / (float)dim + eps);
    for (int i = tid; i < dim; i += blockDim.x) {
        y[row * dim + i] = x[row * dim + i] * inv * gamma[i];
    }
}
"#;

    /// Compiled elementwise kernels. `None` on the backend means NVRTC
    /// was unavailable at runtime (no `libnvrtc` — it ships with the
    /// CUDA toolkit, not the driver) and the ops fall back to the host.
    pub struct ElementwiseKernels {
        pub module: Arc<CudaModule>,
        pub add: CudaFunction,
        pub mul: CudaFunction,
        pub rmsnorm: CudaFunction,
    }

    impl ElementwiseKernels {
        /// Compile the inline CUDA source with NVRTC and load the
        /// module + the three entry points. Returns `None` (rather
        /// than erroring) when NVRTC is missing so the backend can
        /// still serve GEMM via cuBLAS with host elementwise ops.
        fn load(device: &Arc<CudaContext>) -> Option<Self> {
            let ptx = compile_ptx(ELEMENTWISE_CU).ok()?;
            let module = device.load_module(ptx).ok()?;
            let add = module.load_function("cb_add").ok()?;
            let mul = module.load_function("cb_mul").ok()?;
            let rmsnorm = module.load_function("cb_rmsnorm").ok()?;
            Some(Self {
                module,
                add,
                mul,
                rmsnorm,
            })
        }
    }

    pub struct CudaBackend {
        pub device: Arc<CudaContext>,
        pub stream: Arc<cudarc::driver::CudaStream>,
        pub blas: CudaBlas,
        pub ordinal: usize,
        /// NVRTC elementwise kernels; `None` when `libnvrtc` is
        /// absent at runtime (host fallback for elementwise ops).
        pub elementwise: Option<ElementwiseKernels>,
    }

    impl CudaBackend {
        /// Open CUDA device `ordinal`. Fails cleanly (no panic) when no
        /// GPU / libcuda is present — the CLI then falls back to CPU.
        ///
        /// Note: cudarc's dynamic loader *panics* (lib.rs, `panic!`
        /// "Unable to dynamically load the \"cuda\" shared library")
        /// when `libcuda.so` cannot be found, instead of returning an
        /// error — so construction is wrapped in `catch_unwind` here to
        /// keep this method's documented clean-failure contract.
        pub fn new(ordinal: usize) -> Result<Self> {
            match std::panic::catch_unwind(|| Self::try_new(ordinal)) {
                Ok(r) => r,
                Err(_) => Err(ChatterboxError::Gpu(format!(
                    "cudarc device {ordinal}: libcuda could not be loaded \
                     (no NVIDIA driver installed?)"
                ))),
            }
        }

        fn try_new(ordinal: usize) -> Result<Self> {
            let device = CudaContext::new(ordinal)
                .map_err(|e| ChatterboxError::Gpu(format!("cudarc device {ordinal}: {e:?}")))?;
            let stream = device.default_stream();
            let blas = CudaBlas::new(stream.clone())
                .map_err(|e| ChatterboxError::Gpu(format!("cublas init: {e:?}")))?;
            // Best-effort: if NVRTC is unavailable the elementwise ops
            // fall back to the host (see `ElementwiseKernels`); this
            // must not fail backend creation — GEMM still works.
            let elementwise = ElementwiseKernels::load(&device);
            Ok(Self {
                device,
                stream,
                blas,
                ordinal,
                elementwise,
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

        /// Run a binary elementwise kernel (`cb_add` / `cb_mul`) over
        /// two equal-shape host tensors. Returns `None` when the NVRTC
        /// kernels are unavailable so the caller can fall back to the
        /// host op.
        fn elementwise_binary(
            &self,
            func: &CudaFunction,
            a: &Tensor,
            b: &Tensor,
        ) -> Option<Result<Tensor>> {
            if self.elementwise.is_none() {
                return None;
            }
            let n = a.numel();
            if n == 0 {
                return Some(Tensor::new(a.shape.clone(), vec![]));
            }
            let run = || -> Result<Tensor> {
                let da = self.upload(a)?;
                let db = self.upload(b)?;
                let mut dc = self
                    .stream
                    .alloc_zeros::<f32>(n)
                    .map_err(|e| ChatterboxError::Gpu(format!("{e:?}")))?;
                let n32 = n as i32;
                let cfg = LaunchConfig::for_num_elems(n as u32);
                // SAFETY: `func` is the `cb_add`/`cb_mul` entry point
                // whose signature is (const float*, const float*,
                // float*, int); all three device buffers hold exactly
                // `n` f32s and `n32` is their length, so every thread
                // with i < n reads/writes in bounds.
                unsafe {
                    self.stream
                        .launch_builder(func)
                        .arg(&da)
                        .arg(&db)
                        .arg(&mut dc)
                        .arg(&n32)
                        .launch(cfg)
                        .map_err(|e| ChatterboxError::Gpu(format!("elementwise launch: {e:?}")))?;
                }
                let data = self.download(&dc, n)?;
                Tensor::new(a.shape.clone(), data)
            };
            Some(run())
        }

        /// Run the `cb_rmsnorm` kernel. Returns `None` when the NVRTC
        /// kernels are unavailable (host fallback).
        fn elementwise_rmsnorm(
            &self,
            x: &Tensor,
            gamma: &Tensor,
            eps: f64,
        ) -> Option<Result<Tensor>> {
            let func = match self.elementwise.as_ref() {
                Some(k) => &k.rmsnorm,
                None => return None,
            };
            let rows = x.shape[..x.ndim() - 1].iter().product::<usize>();
            let dim = *x.shape.last().unwrap();
            if rows == 0 || dim == 0 {
                return Some(Tensor::new(x.shape.clone(), vec![]));
            }
            let run = || -> Result<Tensor> {
                let dx = self.upload(x)?;
                let dg = self.upload(gamma)?;
                let mut dy = self
                    .stream
                    .alloc_zeros::<f32>(x.numel())
                    .map_err(|e| ChatterboxError::Gpu(format!("{e:?}")))?;
                const BLOCK: u32 = 256;
                let cfg = LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: BLOCK * 4,
                };
                let rows32 = rows as i32;
                let dim32 = dim as i32;
                let eps32 = eps as f32;
                // SAFETY: `func` is `cb_rmsnorm` with signature
                // (const float*, const float*, float*, int, int,
                // float); `dx`/`dy` hold rows*dim f32s, `dg` holds
                // dim f32s, and the grid has exactly one block per
                // row, so every access is in bounds. Shared memory is
                // BLOCK f32s, matching the kernel's `ssum` array.
                unsafe {
                    self.stream
                        .launch_builder(func)
                        .arg(&dx)
                        .arg(&dg)
                        .arg(&mut dy)
                        .arg(&rows32)
                        .arg(&dim32)
                        .arg(&eps32)
                        .launch(cfg)
                        .map_err(|e| ChatterboxError::Gpu(format!("rmsnorm launch: {e:?}")))?;
                }
                let data = self.download(&dy, x.numel())?;
                Tensor::new(x.shape.clone(), data)
            };
            Some(run())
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

        /// NVRTC `cb_add` kernel when `libnvrtc` was available at
        /// backend creation; host fallback otherwise (same result,
        /// paid for with a device round-trip — see
        /// `ElementwiseKernels`).
        fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
            if a.shape != b.shape {
                return Err(ChatterboxError::Shape(format!(
                    "cuda add {:?} vs {:?}",
                    a.shape, b.shape
                )));
            }
            match self.elementwise.as_ref() {
                Some(k) => self
                    .elementwise_binary(&k.add, a, b)
                    .expect("kernels present"),
                None => a.add(b),
            }
        }
        /// NVRTC `cb_mul` kernel when available; host fallback otherwise.
        fn mul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
            if a.shape != b.shape {
                return Err(ChatterboxError::Shape(format!(
                    "cuda mul {:?} vs {:?}",
                    a.shape, b.shape
                )));
            }
            match self.elementwise.as_ref() {
                Some(k) => self
                    .elementwise_binary(&k.mul, a, b)
                    .expect("kernels present"),
                None => a.mul(b),
            }
        }
        /// NVRTC `cb_rmsnorm` kernel when available; host fallback
        /// otherwise. Shape validation mirrors `nn::rms_norm` so the
        /// GPU and host paths reject the same inputs.
        fn rmsnorm(&self, x: &Tensor, gamma: &Tensor, eps: f64) -> Result<Tensor> {
            if x.ndim() < 1 || gamma.shape != vec![*x.shape.last().unwrap()] {
                return Err(ChatterboxError::Shape(format!(
                    "cuda rmsnorm {:?} gamma {:?}",
                    x.shape, gamma.shape
                )));
            }
            match self.elementwise_rmsnorm(x, gamma, eps) {
                Some(r) => r,
                None => crate::nn::rms_norm(x, gamma, eps),
            }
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

    /// Shared state between a `map_async` callback and the future
    /// awaiting it (wasm32 only).
    #[cfg(target_arch = "wasm32")]
    struct MapState {
        result: Option<std::result::Result<(), wgpu::BufferAsyncError>>,
        waker: Option<std::task::Waker>,
    }

    /// std-only future that resolves when a wgpu `map_async` callback
    /// fires. No executor crate is needed: on wasm the future is
    /// driven by wasm-bindgen's promise machinery (the
    /// `#[wasm_bindgen] pub async fn` in chatterbox-wasm awaits it),
    /// and the callback wakes it through the stored waker. The
    /// browser event loop delivers the callback — wgpu's web backend
    /// registers it on the JS `GPUBuffer.mapAsync()` promise, so no
    /// `device.poll` wait is possible (or needed) on wasm.
    #[cfg(target_arch = "wasm32")]
    struct MapReady {
        state: std::sync::Arc<std::sync::Mutex<MapState>>,
    }

    #[cfg(target_arch = "wasm32")]
    impl std::future::Future for MapReady {
        type Output = std::result::Result<(), wgpu::BufferAsyncError>;

        fn poll(
            self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Self::Output> {
            let mut st = self.state.lock().unwrap();
            if let Some(r) = st.result.take() {
                return std::task::Poll::Ready(r);
            }
            st.waker = Some(cx.waker().clone());
            std::task::Poll::Pending
        }
    }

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
                    "sync WebGPU readback cannot run on wasm32 (the browser event loop owns completion); \
                     use `readback_async` / the `*_async` methods from an async context instead",
                )
            }
        }

        /// Async readback (wasm32 only): copies `buf` to a MAP_READ
        /// staging buffer, then awaits the `map_async` callback via
        /// [`MapReady`]. This is the readback the wasm model path must
        /// use — the sync `readback` above cannot block for the browser
        /// event loop. Mirrors the sync version's staging copy exactly.
        #[cfg(target_arch = "wasm32")]
        pub async fn readback_async(&self, buf: &wgpu::Buffer, n: usize) -> Result<Vec<f32>> {
            if n == 0 {
                return Ok(vec![]);
            }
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
            let slice = staging.slice(..);
            let state = std::sync::Arc::new(std::sync::Mutex::new(MapState {
                result: None,
                waker: None,
            }));
            let state_cb = std::sync::Arc::clone(&state);
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let mut st = state_cb.lock().unwrap();
                st.result = Some(r);
                if let Some(w) = st.waker.take() {
                    w.wake();
                }
            });
            MapReady { state }
                .await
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

        /// Async elementwise dispatch (wasm32 only). Mirrors
        /// [`Self::elementwise`] but reads back with
        /// [`Self::readback_async`].
        #[cfg(target_arch = "wasm32")]
        async fn elementwise_async(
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
            let data = self.readback_async(&out, n).await?;
            Tensor::new(a.shape.clone(), data)
        }

        /// Async matmul (wasm32 only): C[M,N] = A[M,K] @ B[K,N] via the
        /// tiled WGSL kernel, read back with [`Self::readback_async`].
        #[cfg(target_arch = "wasm32")]
        pub async fn matmul_async(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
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
            let data = self.readback_async(&out, m * n).await?;
            Tensor::new(vec![m, n], data)
        }

        /// Async elementwise add (wasm32 only).
        #[cfg(target_arch = "wasm32")]
        pub async fn add_async(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
            self.elementwise_async(&self.add_pipeline, a, b).await
        }

        /// Async elementwise multiply (wasm32 only).
        #[cfg(target_arch = "wasm32")]
        pub async fn mul_async(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
            self.elementwise_async(&self.mul_pipeline, a, b).await
        }

        /// Async RMSNorm (wasm32 only): runs the WGSL `rmsnorm` kernel
        /// (one workgroup per row) and reads back with
        /// [`Self::readback_async`]. The uniform params are packed as
        /// `[rows, dim, eps_bits, pad]` — 16 bytes, so the struct stays
        /// 16-byte aligned even though the WGSL `Params` struct is 12
        /// bytes (a uniform binding may be larger than the struct).
        #[cfg(target_arch = "wasm32")]
        pub async fn rmsnorm_async(&self, x: &Tensor, gamma: &Tensor, eps: f64) -> Result<Tensor> {
            if x.ndim() < 1 || gamma.shape != vec![*x.shape.last().unwrap()] {
                return Err(ChatterboxError::Shape(format!(
                    "wgpu rmsnorm {:?} gamma {:?}",
                    x.shape, gamma.shape
                )));
            }
            let rows = x.shape[..x.ndim() - 1].iter().product::<usize>();
            let dim = *x.shape.last().unwrap();
            let bx = self.storage_buffer(&x.data);
            let bg = self.storage_buffer(&gamma.data);
            let params: [u32; 4] = [rows as u32, dim as u32, (eps as f32).to_bits(), 0];
            let out = self.run_compute(
                &self.rmsnorm_pipeline,
                &bx,
                &bg,
                u32_slice_to_bytes(&params),
                (rows as u32, 1, 1),
                x.numel(),
            );
            let data = self.readback_async(&out, x.numel()).await?;
            Tensor::new(x.shape.clone(), data)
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
            // Sync trait method stays on the host: on wasm32 the sync
            // readback cannot run (see `readback`), and on native the
            // host op is the reference. The WGSL kernel itself is real
            // and is used by `rmsnorm_async` on wasm32.
            let _ = &self.rmsnorm_pipeline;
            crate::nn::rms_norm(x, gamma, eps)
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    fn approx_eq(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn cpu_add_mul_match_tensor_ops() {
        let be = CpuBackend;
        let a = Tensor::new(vec![2, 3], vec![1.0, -2.0, 3.0, 0.5, 4.0, -1.5]).unwrap();
        let b = Tensor::new(vec![2, 3], vec![2.0, 3.0, -1.0, 1.5, -4.0, 2.5]).unwrap();
        assert_eq!(be.add(&a, &b).unwrap(), a.add(&b).unwrap());
        assert_eq!(be.mul(&a, &b).unwrap(), a.mul(&b).unwrap());
        // Shape mismatch must fail on both paths.
        let c = Tensor::new(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
        assert!(be.add(&a, &c).is_err());
        assert!(be.mul(&a, &c).is_err());
    }

    #[test]
    fn cpu_matmul_matches_tensor_op() {
        let be = CpuBackend;
        // 2x3 @ 3x2, non-square, with negative values.
        let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, -1.0, 0.0, 2.0]).unwrap();
        let b = Tensor::new(vec![3, 2], vec![4.0, -1.0, 0.0, 2.0, 1.0, 3.0]).unwrap();
        let got = be.matmul(&a, &b).unwrap();
        assert_eq!(got.shape, vec![2, 2]);
        assert!(approx_eq(&got.data, &[7.0, 12.0, -2.0, 7.0], 1e-6));
        // Inner-dim mismatch must fail.
        let bad = Tensor::new(vec![2, 2], vec![1.0; 4]).unwrap();
        assert!(be.matmul(&a, &bad).is_err());
    }

    #[test]
    fn cpu_rmsnorm_matches_nn_reference() {
        let be = CpuBackend;
        let x = Tensor::new(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 2.0, -2.0]).unwrap();
        let gamma = Tensor::new(vec![4], vec![1.0, 0.5, 2.0, 1.5]).unwrap();
        let got = be.rmsnorm(&x, &gamma, 1e-5).unwrap();
        let want = crate::nn::rms_norm(&x, &gamma, 1e-5).unwrap();
        assert_eq!(got.shape, want.shape);
        assert!(approx_eq(&got.data, &want.data, 1e-6));
        // Wrong gamma length must fail.
        let bad_gamma = Tensor::new(vec![3], vec![1.0; 3]).unwrap();
        assert!(be.rmsnorm(&x, &bad_gamma, 1e-5).is_err());
    }

    /// CUDA elementwise + matmul vs the CPU reference. Skips cleanly
    /// (no GPU / no libcuda on this machine) — the kernels are only
    /// exercised where a GPU exists; the compile check for the feature
    /// is `cargo check -p chatterbox-core --features cuda`.
    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_elementwise_and_matmul_match_cpu() {
        let be = match cuda_backend::CudaBackend::new(0) {
            Ok(be) => be,
            Err(_) => return, // no GPU here; nothing to check at runtime
        };
        // Elementwise kernels present only when libnvrtc was found;
        // either way the result must match the CPU reference.
        let a = Tensor::new(vec![2, 3], vec![1.0, -2.0, 3.0, 0.5, 4.0, -1.5]).unwrap();
        let b = Tensor::new(vec![2, 3], vec![2.0, 3.0, -1.0, 1.5, -4.0, 2.5]).unwrap();
        assert!(approx_eq(
            &be.add(&a, &b).unwrap().data,
            &a.add(&b).unwrap().data,
            1e-6
        ));
        assert!(approx_eq(
            &be.mul(&a, &b).unwrap().data,
            &a.mul(&b).unwrap().data,
            1e-6
        ));
        let x = Tensor::new(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 2.0, -2.0]).unwrap();
        let gamma = Tensor::new(vec![4], vec![1.0, 0.5, 2.0, 1.5]).unwrap();
        let want = crate::nn::rms_norm(&x, &gamma, 1e-5).unwrap();
        // rsqrtf in the kernel is approximate; 1e-4 is generous.
        assert!(approx_eq(
            &be.rmsnorm(&x, &gamma, 1e-5).unwrap().data,
            &want.data,
            1e-4
        ));
        // cuBLAS SGEMM (unchanged path) vs the CPU matmul.
        let m1 = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, -1.0, 0.0, 2.0]).unwrap();
        let m2 = Tensor::new(vec![3, 2], vec![4.0, -1.0, 0.0, 2.0, 1.0, 3.0]).unwrap();
        assert!(approx_eq(
            &be.matmul(&m1, &m2).unwrap().data,
            &[7.0, 12.0, -2.0, 7.0],
            1e-5
        ));
    }

    /// wasm32 async WebGPU readback vs the CPU reference. Runs only
    /// under `wasm-pack test` in a browser with WebGPU (the test needs
    /// a real adapter; it is compiled — but not executed — by
    /// `cargo check --target wasm32-unknown-unknown`).
    #[cfg(all(target_arch = "wasm32", feature = "webgpu"))]
    #[wasm_bindgen_test::wasm_bindgen_test]
    async fn wasm_async_readback_matches_cpu() {
        let be = match wgpu_backend::WgpuBackend::new_async().await {
            Ok(be) => be,
            Err(_) => return, // no WebGPU adapter in this browser; skip
        };
        let cpu = CpuBackend;
        let a = Tensor::new(vec![2, 3], vec![1.0, -2.0, 3.0, 0.5, 4.0, -1.5]).unwrap();
        let b = Tensor::new(vec![2, 3], vec![2.0, 3.0, -1.0, 1.5, -4.0, 2.5]).unwrap();
        assert!(approx_eq(
            &be.add_async(&a, &b).await.unwrap().data,
            &cpu.add(&a, &b).unwrap().data,
            1e-6
        ));
        assert!(approx_eq(
            &be.mul_async(&a, &b).await.unwrap().data,
            &cpu.mul(&a, &b).unwrap().data,
            1e-6
        ));
        let m1 = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, -1.0, 0.0, 2.0]).unwrap();
        let m2 = Tensor::new(vec![3, 2], vec![4.0, -1.0, 0.0, 2.0, 1.0, 3.0]).unwrap();
        assert!(approx_eq(
            &be.matmul_async(&m1, &m2).await.unwrap().data,
            &[7.0, 12.0, -2.0, 7.0],
            1e-5
        ));
        let x = Tensor::new(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 2.0, -2.0]).unwrap();
        let gamma = Tensor::new(vec![4], vec![1.0, 0.5, 2.0, 1.5]).unwrap();
        let want = crate::nn::rms_norm(&x, &gamma, 1e-5).unwrap();
        assert!(approx_eq(
            &be.rmsnorm_async(&x, &gamma, 1e-5).await.unwrap().data,
            &want.data,
            1e-5
        ));
    }
}
