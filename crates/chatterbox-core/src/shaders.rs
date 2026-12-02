//! WGSL compute shaders for the WebGPU backend.
//!
//! Small, focused shaders following the pattern proven in fastwan-rs
//! (`fastwan-wgpu/src/shaders/`): one shader per fused op, flat contiguous
//! buffers, shapes passed as integers in a uniform/param buffer. These
//! shaders are written fresh for chatterbox-rs (not copied) — see
//! `docs/REUSE.md`.
//!
//! All shaders use f32 math (WebGPU has no f16 storage requirement here;
//! `f16` math kernels are a v0.2 optimization).

/// Tiled 16×16 matmul: C[M,N] = A[M,K] @ B[K,N], row-major.
/// Bindings: 0 = A, 1 = B, 2 = C, 3 = dims {M, N, K} (u32x3).
/// Workgroup 16×16, one workgroup per tile.
pub const MATMUL_WGSL: &str = r#"
struct Dims { m: u32, n: u32, k: u32 };

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dims;

var<workgroup> tile_a: array<array<f32, 16>, 16>;
var<workgroup> tile_b: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let row = wg.y * 16u + li.y;
    let col = wg.x * 16u + li.x;
    var acc: f32 = 0.0;
    for (var t = 0u; t < (dims.k + 15u) / 16u; t = t + 1u) {
        let a_col = t * 16u + li.x;
        let b_row = t * 16u + li.y;
        if (row < dims.m && a_col < dims.k) {
            tile_a[li.y][li.x] = a[row * dims.k + a_col];
        } else {
            tile_a[li.y][li.x] = 0.0;
        }
        if (b_row < dims.k && col < dims.n) {
            tile_b[li.y][li.x] = b[b_row * dims.n + col];
        } else {
            tile_b[li.y][li.x] = 0.0;
        }
        workgroupBarrier();
        for (var k = 0u; k < 16u; k = k + 1u) {
            acc = acc + tile_a[li.y][k] * tile_b[k][li.x];
        }
        workgroupBarrier();
    }
    if (row < dims.m && col < dims.n) {
        c[row * dims.n + col] = acc;
    }
}
"#;

/// Elementwise add: c[i] = a[i] + b[i]. Binding 3 = n (u32).
pub const ADD_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> n: u32;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < n) {
        c[gid.x] = a[gid.x] + b[gid.x];
    }
}
"#;

/// Elementwise multiply: c[i] = a[i] * b[i]. Binding 3 = n (u32).
pub const MUL_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> n: u32;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < n) {
        c[gid.x] = a[gid.x] * b[gid.x];
    }
}
"#;

/// RMSNorm over the last dim: y = x / sqrt(mean(x^2)+eps) * gamma.
/// Bindings: 0 = x, 1 = gamma, 2 = y, 3 = {rows, dim, eps_bits} (u32, u32, f32).
/// One workgroup per row (256 threads, dim ≤ 1024 → looped).
pub const RMSNORM_WGSL: &str = r#"
struct Params { rows: u32, dim: u32, eps: f32 };

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> partial: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let row = wg.x;
    if (row >= p.rows) { return; }
    var sum: f32 = 0.0;
    for (var i = li.x; i < p.dim; i = i + 256u) {
        let v = x[row * p.dim + i];
        sum = sum + v * v;
    }
    partial[li.x] = sum;
    workgroupBarrier();
    // Tree reduction in shared memory.
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (li.x < s) { partial[li.x] = partial[li.x] + partial[li.x + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(partial[0] / f32(p.dim) + p.eps);
    for (var i = li.x; i < p.dim; i = i + 256u) {
        y[row * p.dim + i] = x[row * p.dim + i] * inv * gamma[i];
    }
}
"#;
