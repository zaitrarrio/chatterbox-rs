//! Minimal row-major f32 tensor engine (CPU).
//!
//! This is deliberately tiny: one contiguous `Vec<f32>`, shapes as `Vec<usize>`,
//! and plain-Rust kernels. No BLAS, no ndarray, no framework. The GPU backends
//! (see `backend.rs`) share this tensor *layout* but keep their storage on-device;
//! host tensors are the interchange format for weights and I/O.
//!
//! Performance notes (v0.1): matmul is a cache-blocked naive SGEMM. It is correct
//! and fast enough for shape tests and small models; the CUDA (cublas) and WebGPU
//! (WGSL tiled) backends exist for real inference speed. A future v0.2 may add a
//! hand-written SIMD matmul (e.g. via `std::simd` once stable) — see ARCHITECTURE.md.

use crate::error::{ChatterboxError, Result};

/// Row-major dense tensor of f32.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn new(shape: impl Into<Vec<usize>>, data: Vec<f32>) -> Result<Self> {
        let shape = shape.into();
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(ChatterboxError::Shape(format!(
                "shape {:?} needs {} elements, got {}",
                shape,
                n,
                data.len()
            )));
        }
        Ok(Self { shape, data })
    }

    pub fn zeros(shape: impl Into<Vec<usize>>) -> Self {
        let shape = shape.into();
        let n: usize = shape.iter().product();
        Self {
            shape,
            data: vec![0.0; n],
        }
    }

    pub fn ones(shape: impl Into<Vec<usize>>) -> Self {
        let shape = shape.into();
        let n: usize = shape.iter().product();
        Self {
            shape,
            data: vec![1.0; n],
        }
    }

    pub fn full(shape: impl Into<Vec<usize>>, v: f32) -> Self {
        let shape = shape.into();
        let n: usize = shape.iter().product();
        Self {
            shape,
            data: vec![v; n],
        }
    }

    pub fn scalar(v: f32) -> Self {
        Self {
            shape: vec![],
            data: vec![v],
        }
    }

    /// Pseudo-random tensor from a small xorshift RNG (deterministic given seed).
    /// Used for tests and weight init — NOT for sampling (see `sampling::Rng`).
    pub fn rand(shape: impl Into<Vec<usize>>, seed: u64, lo: f32, hi: f32) -> Self {
        let shape = shape.into();
        let n: usize = shape.iter().product();
        let mut state = seed | 1;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            // xorshift64
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            data.push(lo + (hi - lo) * u as f32);
        }
        Self { shape, data }
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// Row-major strides.
    pub fn strides(&self) -> Vec<usize> {
        let mut s = vec![1; self.shape.len()];
        for i in (0..self.shape.len().saturating_sub(1)).rev() {
            s[i] = s[i + 1] * self.shape[i + 1];
        }
        s
    }

    pub fn reshape(&self, shape: impl Into<Vec<usize>>) -> Result<Self> {
        Self::new(shape, self.data.clone())
    }

    /// Transpose the last two axes (2-D only for now; batched transpose is
    /// `transpose_axes` in a later version).
    pub fn transpose2d(&self) -> Result<Self> {
        if self.ndim() != 2 {
            return Err(ChatterboxError::Shape(format!(
                "transpose2d needs 2-D, got {:?}",
                self.shape
            )));
        }
        let (r, c) = (self.shape[0], self.shape[1]);
        let mut out = vec![0.0f32; r * c];
        for i in 0..r {
            for j in 0..c {
                out[j * r + i] = self.data[i * c + j];
            }
        }
        Ok(Self {
            shape: vec![c, r],
            data: out,
        })
    }

    /// Slice rows [start, end) of a 2-D tensor.
    pub fn slice_rows(&self, start: usize, end: usize) -> Result<Self> {
        if self.ndim() != 2 || end > self.shape[0] || start > end {
            return Err(ChatterboxError::Shape(format!(
                "slice_rows [{start}..{end}) of {:?}",
                self.shape
            )));
        }
        let c = self.shape[1];
        Ok(Self {
            shape: vec![end - start, c],
            data: self.data[start * c..end * c].to_vec(),
        })
    }

    pub fn get(&self, idx: &[usize]) -> Result<f32> {
        let strides = self.strides();
        if idx.len() != self.shape.len() {
            return Err(ChatterboxError::Shape(format!(
                "index {:?} does not match shape {:?}",
                idx, self.shape
            )));
        }
        let mut off = 0;
        for (i, &d) in idx.iter().enumerate() {
            if d >= self.shape[i] {
                return Err(ChatterboxError::Shape(format!(
                    "index {d} out of bounds for dim {i} (size {})",
                    self.shape[i]
                )));
            }
            off += d * strides[i];
        }
        Ok(self.data[off])
    }

    // ---- elementwise -------------------------------------------------------

    pub fn map(&self, f: impl Fn(f32) -> f32) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|&x| f(x)).collect(),
        }
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        self.zip_with(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.zip_with(other, |a, b| a - b)
    }

    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.zip_with(other, |a, b| a * b)
    }

    pub fn add_scalar(&self, s: f32) -> Self {
        self.map(|x| x + s)
    }

    pub fn mul_scalar(&self, s: f32) -> Self {
        self.map(|x| x * s)
    }

    fn zip_with(&self, other: &Self, f: impl Fn(f32, f32) -> f32) -> Result<Self> {
        if self.shape != other.shape {
            return Err(ChatterboxError::Shape(format!(
                "elementwise needs equal shapes: {:?} vs {:?}",
                self.shape, other.shape
            )));
        }
        Ok(Self {
            shape: self.shape.clone(),
            data: self
                .data
                .iter()
                .zip(other.data.iter())
                .map(|(&a, &b)| f(a, b))
                .collect(),
        })
    }

    /// Add a 1-D bias broadcast over the last dimension (any ndim ≥ 2;
    /// v0.2 generalized from 2-D-only, which the Perceiver's 3-D
    /// `[1, 32, 1024]` projections need).
    pub fn add_row_bias(&self, bias: &Self) -> Result<Self> {
        let last = match self.shape.last() {
            Some(&d) => d,
            None => 0,
        };
        if self.ndim() < 2 || bias.ndim() != 1 || bias.shape[0] != last {
            return Err(ChatterboxError::Shape(format!(
                "add_row_bias {:?} + {:?}",
                self.shape, bias.shape
            )));
        }
        let mut out = self.data.clone();
        for (i, v) in out.iter_mut().enumerate() {
            *v += bias.data[i % last];
        }
        Ok(Self {
            shape: self.shape.clone(),
            data: out,
        })
    }

    // ---- reductions / activations ------------------------------------------

    pub fn sum(&self) -> f32 {
        self.data.iter().sum()
    }

    pub fn mean(&self) -> f32 {
        if self.data.is_empty() {
            0.0
        } else {
            self.sum() / self.data.len() as f32
        }
    }

    /// Softmax over the last dimension (any ndim).
    pub fn softmax_last(&self) -> Self {
        let last = *self.shape.last().unwrap_or(&1);
        let mut out = self.data.clone();
        for chunk in out.chunks_mut(last) {
            let m = chunk.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let mut s = 0.0f32;
            for x in chunk.iter_mut() {
                *x = (*x - m).exp();
                s += *x;
            }
            let inv = 1.0 / s;
            for x in chunk.iter_mut() {
                *x *= inv;
            }
        }
        Self {
            shape: self.shape.clone(),
            data: out,
        }
    }

    pub fn silu(&self) -> Self {
        self.map(|x| x / (1.0 + (-x).exp()))
    }

    pub fn gelu(&self) -> Self {
        // Exact-erf GELU: HF GPT-2's default activation (`gelu`, not
        // `gelu_new`/tanh). The tanh approximation used before is a small
        // numerical deviation, not a noise cause, but exact erf is what
        // the checkpoint was trained with.
        self.map(|x| 0.5 * x * (1.0 + erf_f32(x / std::f32::consts::SQRT_2)))
    }

    /// Snake activation (HiFT): x + sin^2(alpha * x) / alpha, per-channel alpha.
    pub fn snake(&self, alpha: &[f32]) -> Result<Self> {
        // alpha is per-channel (last dim).
        let last = *self
            .shape
            .last()
            .ok_or_else(|| ChatterboxError::Shape("snake needs at least 1-D".to_string()))?;
        if alpha.len() != last {
            return Err(ChatterboxError::Shape(format!(
                "snake alpha len {} != channels {}",
                alpha.len(),
                last
            )));
        }
        let mut out = self.data.clone();
        for (i, x) in out.iter_mut().enumerate() {
            let a = alpha[i % last];
            let s = (a * *x).sin();
            *x += s * s / a;
        }
        Ok(Self {
            shape: self.shape.clone(),
            data: out,
        })
    }

    // ---- matmul ------------------------------------------------------------

    /// 2-D matmul: [M, K] x [K, N] -> [M, N]. Cache-blocked naive kernel.
    pub fn matmul(&self, other: &Self) -> Result<Self> {
        if self.ndim() != 2 || other.ndim() != 2 || self.shape[1] != other.shape[0] {
            return Err(ChatterboxError::Shape(format!(
                "matmul {:?} x {:?}",
                self.shape, other.shape
            )));
        }
        let (m, k, n) = (self.shape[0], self.shape[1], other.shape[1]);
        let mut out = vec![0.0f32; m * n];
        const BM: usize = 64;
        const BN: usize = 64;
        const BK: usize = 32;
        for i0 in (0..m).step_by(BM) {
            for j0 in (0..n).step_by(BN) {
                for k0 in (0..k).step_by(BK) {
                    let i1 = (i0 + BM).min(m);
                    let j1 = (j0 + BN).min(n);
                    let k1 = (k0 + BK).min(k);
                    for i in i0..i1 {
                        for kk in k0..k1 {
                            let a = self.data[i * k + kk];
                            if a == 0.0 {
                                continue;
                            }
                            let base = i * n;
                            let brow = kk * n;
                            for j in j0..j1 {
                                out[base + j] += a * other.data[brow + j];
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            shape: vec![m, n],
            data: out,
        })
    }

    /// Batched matmul: [B, M, K] x [B, K, N] -> [B, M, N].
    pub fn bmm(&self, other: &Self) -> Result<Self> {
        if self.ndim() != 3
            || other.ndim() != 3
            || self.shape[0] != other.shape[0]
            || self.shape[2] != other.shape[1]
        {
            return Err(ChatterboxError::Shape(format!(
                "bmm {:?} x {:?}",
                self.shape, other.shape
            )));
        }
        let (b, m, k, n) = (self.shape[0], self.shape[1], self.shape[2], other.shape[2]);
        let mut out = vec![0.0f32; b * m * n];
        for bi in 0..b {
            let a = Tensor {
                shape: vec![m, k],
                data: self.data[bi * m * k..(bi + 1) * m * k].to_vec(),
            };
            let bb = Tensor {
                shape: vec![k, n],
                data: other.data[bi * k * n..(bi + 1) * k * n].to_vec(),
            };
            let c = a.matmul(&bb)?;
            out[bi * m * n..(bi + 1) * m * n].copy_from_slice(&c.data);
        }
        Ok(Self {
            shape: vec![b, m, n],
            data: out,
        })
    }

    /// Concatenate along dim 0 (2-D only, v0.1).
    pub fn cat_rows(&self, other: &Self) -> Result<Self> {
        if self.ndim() != 2 || other.ndim() != 2 || self.shape[1] != other.shape[1] {
            return Err(ChatterboxError::Shape(format!(
                "cat_rows {:?} + {:?}",
                self.shape, other.shape
            )));
        }
        let mut data = self.data.clone();
        data.extend_from_slice(&other.data);
        Ok(Self {
            shape: vec![self.shape[0] + other.shape[0], self.shape[1]],
            data,
        })
    }

    /// Right-multiply every [.., k] row by a 2-D [k, n] matrix:
    /// [b, t, k] x [k, n] → [b, t, n] (also works for 2-D [t, k]).
    pub fn matmul_last(&self, other: &Self) -> Result<Self> {
        if other.ndim() != 2 {
            return Err(ChatterboxError::Shape(format!(
                "matmul_last rhs must be 2-D, got {:?}",
                other.shape
            )));
        }
        let (k, n) = (other.shape[0], other.shape[1]);
        let last = *self
            .shape
            .last()
            .ok_or_else(|| ChatterboxError::Shape("matmul_last needs at least 1-D".to_string()))?;
        if last != k {
            return Err(ChatterboxError::Shape(format!(
                "matmul_last {:?} x {:?}",
                self.shape, other.shape
            )));
        }
        let rows = self.numel() / k;
        let mut out = vec![0.0f32; rows * n];
        for r in 0..rows {
            for kk in 0..k {
                let a = self.data[r * k + kk];
                if a == 0.0 {
                    continue;
                }
                for j in 0..n {
                    out[r * n + j] += a * other.data[kk * n + j];
                }
            }
        }
        let mut shape = self.shape.clone();
        *shape.last_mut().unwrap() = n;
        Ok(Self { shape, data: out })
    }
}

/// Error function (Abramowitz & Stegun 7.1.26, |ε| ≤ 1.5e-7).
/// Shared by exact-erf GELU (`Tensor::gelu`) and S3Gen's `gelu_erf`.
pub(crate) fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - (((((1.0614054 * t - 1.453152) * t) + 1.4214137) * t - 0.28449672) * t + 0.2548296)
            * t
            * (-x * x).exp();
    sign * y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_exact_erf_spot_values() {
        // gelu(0) = 0; gelu(1) = Φ(1) ≈ 0.84134475; gelu(-1) ≈ -0.15865525.
        let t = Tensor::new(vec![3], vec![0.0, 1.0, -1.0]).unwrap();
        let g = t.gelu();
        assert!((g.data[0]).abs() < 1e-7);
        assert!((g.data[1] - 0.841_344_7).abs() < 1e-6);
        assert!((g.data[2] + 0.15865525).abs() < 1e-6);
    }

    #[test]
    fn matmul_identity() {
        let a = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let eye = Tensor::new(
            vec![3, 3],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        let c = a.matmul(&eye).unwrap();
        assert_eq!(c.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn softmax_sums_to_one() {
        let t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 0.5, 0.5, 0.5]).unwrap();
        let s = t.softmax_last();
        for row in s.data.chunks(3) {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn transpose_roundtrip() {
        let t = Tensor::rand(vec![4, 5], 42, -1.0, 1.0);
        let tt = t.transpose2d().unwrap().transpose2d().unwrap();
        assert_eq!(t, tt);
    }
}
