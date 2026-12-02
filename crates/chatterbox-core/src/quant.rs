//! Weight-only quantization: Q8 (int8) and Q4 (4-bit), dequantize-as-reference.
//!
//! Follows the design proven in fastwan-rs (`fastwan-core/src/quant.rs`):
//! symmetric round-to-nearest, one f32 scale per group of consecutive input
//! columns of a row; activations stay in the backend's precision; every GPU
//! kernel computes `Σ x · (q · s)` with `q · s` formed in f32, so
//! [`dequantize_q8`] / [`dequantize_q4`] are the exact references the GPU
//! kernels are checked against. This is our own implementation of the same
//! (standard) math — see `docs/REUSE.md`.
//!
//! v0.1 status: Q8 + Q4 dequantize/quantize are implemented and tested.
//! The T3/S3Gen weight loader does not yet *use* quantized storage — weights
//! load as F32/F16/BF16 (`weights.rs`). Quantized loading is a v0.2 step
//! (wire `WeightQuant` through the loader + add int8 WGSL/cuBLAS paths).

/// Columns sharing one scale.
pub const Q8_GROUP: usize = 128;
/// Q4 group size (matches fastwan's `int4-hqq-g64` default family).
pub const Q4_GROUP: usize = 64;

/// How a weight matrix is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightQuant {
    /// Native precision (f32 on CPU, f16 pairs on WebGPU, bf16 on CUDA).
    #[default]
    Native,
    /// Symmetric int8, one scale per [`Q8_GROUP`] columns.
    Int8,
    /// 4-bit, one scale per [`Q4_GROUP`] columns.
    Int4,
}

/// Quantize one row (length `n`) to int8 with per-group scales.
/// Returns `(codes, scales)` where `scales.len() == ceil(n / Q8_GROUP)`.
pub fn quantize_q8_row(row: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut codes = Vec::with_capacity(row.len());
    let mut scales = Vec::new();
    for group in row.chunks(Q8_GROUP) {
        let max = group.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let s = if max > 0.0 { max / 127.0 } else { 1.0 };
        scales.push(s);
        for &x in group {
            codes.push((x / s).round().clamp(-127.0, 127.0) as i8);
        }
    }
    (codes, scales)
}

/// Dequantize int8 codes with per-group scales: `w ≈ q · s`.
pub fn dequantize_q8(codes: &[i8], scales: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(codes.len());
    for (i, &q) in codes.iter().enumerate() {
        let s = scales[i / Q8_GROUP];
        out.push(q as f32 * s);
    }
    out
}

/// Quantize one row to 4-bit (two codes per byte, low nibble first),
/// symmetric per-group scales. Returns `(packed_bytes, scales)`.
pub fn quantize_q4_row(row: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let mut packed = Vec::with_capacity(row.len().div_ceil(2));
    let mut scales = Vec::new();
    for group in row.chunks(Q4_GROUP) {
        let max = group.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let s = if max > 0.0 { max / 7.0 } else { 1.0 };
        scales.push(s);
        let mut it = group.iter();
        while let Some(&a) = it.next() {
            let lo = ((a / s).round().clamp(-7.0, 7.0) as i8 + 7) as u8 & 0xF;
            let hi = match it.next() {
                Some(&b) => ((b / s).round().clamp(-7.0, 7.0) as i8 + 7) as u8 & 0xF,
                None => 7, // odd tail pads to zero code
            };
            packed.push(lo | (hi << 4));
        }
    }
    (packed, scales)
}

/// Dequantize 4-bit packed codes: `w ≈ (nibble - 7) · s`.
pub fn dequantize_q4(packed: &[u8], n: usize, scales: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let byte = packed[i / 2];
        let nib = if i % 2 == 0 { byte & 0xF } else { byte >> 4 };
        let s = scales[i / Q4_GROUP];
        out.push((nib as i8 - 7) as f32 * s);
    }
    out
}

/// Max abs reconstruction error of a Q8 round-trip (used by tests + the
/// `quant_error` conformance check pattern from fastwan).
pub fn q8_max_err(row: &[f32]) -> f32 {
    let (codes, scales) = quantize_q8_row(row);
    let back = dequantize_q8(&codes, &scales);
    row.iter()
        .zip(back.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_roundtrip_bounded() {
        let row: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.37).sin() * 0.9).collect();
        let err = q8_max_err(&row);
        // One scale per 128 columns; max error < half a step ≈ max/127.
        assert!(err < 0.01, "q8 max err {err}");
        let (codes, scales) = quantize_q8_row(&row);
        assert_eq!(scales.len(), 2);
        assert_eq!(codes.len(), 256);
    }

    #[test]
    fn q4_roundtrip_bounded() {
        let row: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.53).cos() * 0.5).collect();
        let (packed, scales) = quantize_q4_row(&row);
        assert_eq!(packed.len(), 64);
        let back = dequantize_q4(&packed, row.len(), &scales);
        let err: f32 = row
            .iter()
            .zip(back.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(err < 0.08, "q4 max err {err}");
    }

    #[test]
    fn q8_zero_row() {
        let (codes, scales) = quantize_q8_row(&[0.0; 10]);
        assert!(codes.iter().all(|&c| c == 0));
        assert_eq!(scales, vec![1.0]);
    }
}
