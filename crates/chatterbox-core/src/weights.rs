//! Weight loading: safetensors (mmap) + dtype handling + weight-norm fusion.
//!
//! Design follows the pattern proven in fastwan-rs (`fastwan-core` uses
//! `memmap2` + `safetensors` directly; fastvideo-rs's `fastvideo-loader`
//! adds lazy/prefetch stages on top). This is our own implementation, not
//! copied code — see `docs/REUSE.md`.
//!
//! Rules:
//! - Files are memory-mapped, never fully read into RAM (3.19 GB of weights).
//! - The loader is `strict=False`-like: unknown/missing keys are reported,
//!   not fatal, matching upstream S3Gen loading.
//! - T3 files may wrap tensors under a `"model"` key (upstream loader
//!   handles `t3_state["model"][0]`).
//! - HiFT/F0 weight-norm pairs (`weight_g` + `weight_v`) are fused at load:
//!   `w = g * v / ||v||` per output channel.

use crate::error::{ChatterboxError, Result};
use crate::tensor::Tensor;
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// A memory-mapped safetensors file.
pub struct MmapWeights {
    _file: File,
    mmap: Mmap,
    /// Tensor name → (dtype string, shape, byte offset, byte len).
    pub index: HashMap<String, TensorMeta>,
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub len: usize,
}

impl MmapWeights {
    /// Open (mmap) a `.safetensors` file and parse its header.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .map_err(|e| ChatterboxError::WeightLoad(format!("{}: {e}", path.display())))?;
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| ChatterboxError::WeightLoad(format!("mmap {}: {e}", path.display())))?;
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| ChatterboxError::WeightLoad(format!("{}: {e}", path.display())))?;
        let mut index = HashMap::new();
        for name in st.names() {
            let t = st.tensor(name)?;
            index.insert(
                name.to_string(),
                TensorMeta {
                    dtype: format!("{:?}", t.dtype()),
                    shape: t.shape().to_vec(),
                    offset: t.data().as_ptr() as usize - mmap.as_ptr() as usize,
                    len: t.data().len(),
                },
            );
        }
        Ok(Self {
            _file: file,
            mmap,
            index,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Load one tensor as f32 (converting F16/BF16/F32; I8/U8 via dequant path
    /// is handled by `quant.rs` callers).
    pub fn get_f32(&self, name: &str) -> Result<Tensor> {
        let meta = self
            .index
            .get(name)
            .ok_or_else(|| ChatterboxError::WeightLoad(format!("tensor not found: {name}")))?;
        let bytes = &self.mmap[meta.offset..meta.offset + meta.len];
        let n: usize = meta.shape.iter().product();
        let data: Vec<f32> = match meta.dtype.as_str() {
            "F32" => {
                let mut out = Vec::with_capacity(n);
                let (chunks, _) = bytes.as_chunks::<4>();
                for chunk in chunks {
                    out.push(f32::from_le_bytes(*chunk));
                }
                out
            }
            "F16" => {
                let mut out = Vec::with_capacity(n);
                let (chunks, _) = bytes.as_chunks::<2>();
                for chunk in chunks {
                    out.push(f16::from_le_bytes(*chunk).to_f32());
                }
                out
            }
            "BF16" => {
                let mut out = Vec::with_capacity(n);
                let (chunks, _) = bytes.as_chunks::<2>();
                for chunk in chunks {
                    out.push(bf16::from_le_bytes(*chunk).to_f32());
                }
                out
            }
            other => {
                return Err(ChatterboxError::WeightLoad(format!(
                    "unsupported dtype {other} for tensor {name} (use quant::dequantize for int tensors)"
                )))
            }
        };
        Tensor::new(meta.shape.clone(), data)
    }

    /// Fuse a weight-norm pair into a single weight tensor, per output
    /// channel (dim 0). Returns `None` when either half is missing.
    ///
    /// Two layouts are supported (v0.2):
    /// - legacy: `{prefix}.weight_g` + `{prefix}.weight_v`
    /// - `torch.nn.utils.parametrizations` (the format the real
    ///   `s3gen.safetensors` checkpoint uses for every HiFT/F0 weight):
    ///   `{prefix}.parametrizations.weight.original0` (g) +
    ///   `{prefix}.parametrizations.weight.original1` (v).
    ///   `original0` may be `[C, 1, 1]` rather than `[C]`; it is flattened.
    ///   For transpose convs `original0` is `[in_channels, 1, 1]` and the
    ///   fusion is still per-dim-0 slice, matching the vocoder loader.
    pub fn get_weight_norm_fused(&self, prefix: &str) -> Result<Option<Tensor>> {
        let legacy_g = format!("{prefix}.weight_g");
        let legacy_v = format!("{prefix}.weight_v");
        let (g_name, v_name) = if self.contains(&legacy_g) && self.contains(&legacy_v) {
            (legacy_g, legacy_v)
        } else {
            let p_g = format!("{prefix}.parametrizations.weight.original0");
            let p_v = format!("{prefix}.parametrizations.weight.original1");
            if !self.contains(&p_g) || !self.contains(&p_v) {
                return Ok(None);
            }
            (p_g, p_v)
        };
        let g = self.get_f32(&g_name)?;
        let v = self.get_f32(&v_name)?;
        // Flatten g: legacy `[C]` or parametrizations `[C, 1, 1]`.
        let g_flat: Vec<f32> = g.data.clone();
        if v.ndim() < 2 || g_flat.len() != v.shape[0] {
            return Err(ChatterboxError::WeightLoad(format!(
                "bad weight-norm pair {prefix}: g {:?} v {:?}",
                g.shape, v.shape
            )));
        }
        let g = Tensor::new(vec![g_flat.len()], g_flat)?;
        let out_ch = v.shape[0];
        let per_ch: usize = v.shape[1..].iter().product();
        let mut data = v.data.clone();
        for oc in 0..out_ch {
            let norm: f32 = v.data[oc * per_ch..(oc + 1) * per_ch]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt();
            let scale = if norm > 0.0 { g.data[oc] / norm } else { 0.0 };
            for x in data[oc * per_ch..(oc + 1) * per_ch].iter_mut() {
                *x *= scale;
            }
        }
        Ok(Some(Tensor::new(v.shape.clone(), data)?))
    }
}

/// Model variant for weight manifests / downloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Standard,
    Turbo,
    Nano,
}

impl ModelKind {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "standard" => Ok(ModelKind::Standard),
            "turbo" => Ok(ModelKind::Turbo),
            "nano" => Ok(ModelKind::Nano),
            other => Err(ChatterboxError::Other(format!(
                "unknown model {other:?} (expected standard, turbo or nano)"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            ModelKind::Standard => "standard",
            ModelKind::Turbo => "turbo",
            ModelKind::Nano => "nano",
        }
    }

    /// Default weights directory for this model.
    pub fn default_dir(&self) -> &'static str {
        match self {
            ModelKind::Standard => "weights",
            ModelKind::Turbo => "weights-turbo",
            ModelKind::Nano => "weights-nano",
        }
    }
}

/// The set of weight files for one English pipeline (upstream
/// `ResembleAI/chatterbox`), plus where the CLI downloads them.
#[derive(Debug, Clone)]
pub struct WeightFiles {
    pub dir: PathBuf,
    pub model: ModelKind,
}

impl WeightFiles {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            model: ModelKind::Standard,
        }
    }

    pub fn new_for(dir: impl Into<PathBuf>, variant: crate::turbo::TurboVariant) -> Self {
        Self {
            dir: dir.into(),
            model: match variant {
                crate::turbo::TurboVariant::Turbo => ModelKind::Turbo,
                crate::turbo::TurboVariant::Nano => ModelKind::Nano,
            },
        }
    }

    pub fn new_model(dir: impl Into<PathBuf>, model: ModelKind) -> Self {
        Self {
            dir: dir.into(),
            model,
        }
    }

    pub fn t3_path(&self) -> PathBuf {
        self.dir.join("t3_cfg.safetensors")
    }

    /// Turbo / Nano T3 checkpoint path.
    pub fn t3_turbo_path(&self, variant: crate::turbo::TurboVariant) -> PathBuf {
        self.dir.join(variant.t3_filename())
    }

    /// Meanflow S3Gen checkpoint path (Turbo / Nano only).
    pub fn s3gen_meanflow_path(&self) -> PathBuf {
        self.dir.join("s3gen_meanflow.safetensors")
    }
    pub fn s3gen_path(&self) -> PathBuf {
        self.dir.join("s3gen.safetensors")
    }
    pub fn ve_path(&self) -> PathBuf {
        self.dir.join("ve.safetensors")
    }
    pub fn tokenizer_path(&self) -> PathBuf {
        self.dir.join("tokenizer.json")
    }
    pub fn conds_path(&self) -> PathBuf {
        self.dir.join("conds.pt")
    }

    /// (file, expected bytes, HF URL) for every English file.
    pub fn manifest() -> Vec<(&'static str, u64, &'static str)> {
        Self::manifest_for(ModelKind::Standard)
    }

    /// (file, expected bytes, HF URL) for a model variant.
    /// Turbo sizes verified against the real HF files 2026-12-02
    /// (see `docs/UPSTREAM.md` §9); `s3gen.safetensors` and
    /// `ve.safetensors` are the same blobs as the standard repo.
    /// `conds.pt` is downloaded for completeness but never required
    /// (torch pickle; the pipeline takes a reference WAV instead).
    /// `special_tokens_map.json` / `added_tokens.json` are optional
    /// tokenizer sidecars and are not in the required manifest.
    pub fn manifest_for(model: ModelKind) -> Vec<(&'static str, u64, &'static str)> {
        match model {
            ModelKind::Standard => vec![
                (
                    "t3_cfg.safetensors",
                    2_129_653_744,
                    "https://huggingface.co/ResembleAI/chatterbox/resolve/main/t3_cfg.safetensors",
                ),
                (
                    "s3gen.safetensors",
                    1_056_484_620,
                    "https://huggingface.co/ResembleAI/chatterbox/resolve/main/s3gen.safetensors",
                ),
                (
                    "ve.safetensors",
                    5_695_784,
                    "https://huggingface.co/ResembleAI/chatterbox/resolve/main/ve.safetensors",
                ),
                (
                    "tokenizer.json",
                    25_470,
                    "https://huggingface.co/ResembleAI/chatterbox/resolve/main/tokenizer.json",
                ),
                (
                    "conds.pt",
                    107_374,
                    "https://huggingface.co/ResembleAI/chatterbox/resolve/main/conds.pt",
                ),
            ],
            ModelKind::Turbo => Self::turbo_manifest(
                "t3_turbo_v1.safetensors",
                1_915_480_052,
                "https://huggingface.co/ResembleAI/chatterbox-turbo/resolve/main/t3_turbo_v1.safetensors",
            ),
            ModelKind::Nano => Self::turbo_manifest(
                "t3_nano_v1.safetensors",
                869_899_204,
                "https://huggingface.co/ResembleAI/chatterbox-nano/resolve/main/t3_nano_v1.safetensors",
            ),
        }
    }

    /// Shared Turbo/Nano manifest (identical files except the T3
    /// checkpoint, which comes from the variant's own repo).
    fn turbo_manifest(
        t3_name: &'static str,
        t3_size: u64,
        t3_url: &'static str,
    ) -> Vec<(&'static str, u64, &'static str)> {
        vec![
            (t3_name, t3_size, t3_url),
            (
                "s3gen_meanflow.safetensors",
                1_064_875_036,
                "https://huggingface.co/ResembleAI/chatterbox-turbo/resolve/main/s3gen_meanflow.safetensors",
            ),
            (
                "s3gen.safetensors",
                1_056_484_620,
                "https://huggingface.co/ResembleAI/chatterbox-turbo/resolve/main/s3gen.safetensors",
            ),
            (
                "ve.safetensors",
                5_695_784,
                "https://huggingface.co/ResembleAI/chatterbox-turbo/resolve/main/ve.safetensors",
            ),
            (
                "vocab.json",
                999_186,
                "https://huggingface.co/ResembleAI/chatterbox-turbo/resolve/main/vocab.json",
            ),
            (
                "merges.txt",
                456_318,
                "https://huggingface.co/ResembleAI/chatterbox-turbo/resolve/main/merges.txt",
            ),
            (
                "tokenizer_config.json",
                3_878,
                "https://huggingface.co/ResembleAI/chatterbox-turbo/resolve/main/tokenizer_config.json",
            ),
            (
                "conds.pt",
                169_454,
                "https://huggingface.co/ResembleAI/chatterbox-turbo/resolve/main/conds.pt",
            ),
        ]
    }

    /// Files missing from `dir` (name, expected bytes, url).
    ///
    /// `conds.pt` is excluded: it is downloaded for completeness but is
    /// a torch pickle the pipeline never parses (v0.1 takes a reference
    /// WAV instead), so its absence must not block synthesis.
    pub fn missing(&self) -> Vec<(&'static str, u64, &'static str)> {
        Self::manifest_for(self.model)
            .into_iter()
            .filter(|(name, _, _)| *name != "conds.pt" && !self.dir.join(name).exists())
            .collect()
    }

    pub fn is_complete(&self) -> bool {
        self.missing().is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{Dtype, TensorView};

    fn write_test_file(path: &Path) {
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        let view = TensorView::new(Dtype::F32, vec![2, 3], &bytes).unwrap();
        safetensors::serialize_to_file([("w".to_string(), view)], None, path).unwrap();
    }

    #[test]
    fn mmap_roundtrip() {
        let dir = std::env::temp_dir().join("chatterbox-test-weights");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        write_test_file(&path);
        let w = MmapWeights::open(&path).unwrap();
        let t = w.get_f32("w").unwrap();
        assert_eq!(t.shape, vec![2, 3]);
        assert_eq!(t.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn weight_norm_fusion_math() {
        // v = [[3,4]] (norm 5), g = [10] → fused = [6,8].
        let dir = std::env::temp_dir().join("chatterbox-test-weights");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("wn.safetensors");
        let vb: Vec<u8> = [3.0f32, 4.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let gb: Vec<u8> = [10.0f32].iter().flat_map(|x| x.to_le_bytes()).collect();
        let views = [
            (
                "conv.weight_v".to_string(),
                TensorView::new(Dtype::F32, vec![1, 2], &vb).unwrap(),
            ),
            (
                "conv.weight_g".to_string(),
                TensorView::new(Dtype::F32, vec![1], &gb).unwrap(),
            ),
        ];
        safetensors::serialize_to_file(views, None, &path).unwrap();
        let w = MmapWeights::open(&path).unwrap();
        let fused = w.get_weight_norm_fused("conv").unwrap().unwrap();
        assert!((fused.data[0] - 6.0).abs() < 1e-6);
        assert!((fused.data[1] - 8.0).abs() < 1e-6);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn weight_norm_fusion_parametrizations_format() {
        // Same math as above, but in the `parametrizations` layout the
        // real s3gen.safetensors uses, with g stored as [C, 1, 1].
        let dir = std::env::temp_dir().join("chatterbox-test-weights");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("wn2.safetensors");
        let vb: Vec<u8> = [3.0f32, 4.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let gb: Vec<u8> = [10.0f32].iter().flat_map(|x| x.to_le_bytes()).collect();
        let views = [
            (
                "conv.parametrizations.weight.original1".to_string(),
                TensorView::new(Dtype::F32, vec![1, 2], &vb).unwrap(),
            ),
            (
                "conv.parametrizations.weight.original0".to_string(),
                TensorView::new(Dtype::F32, vec![1, 1, 1], &gb).unwrap(),
            ),
        ];
        safetensors::serialize_to_file(views, None, &path).unwrap();
        let w = MmapWeights::open(&path).unwrap();
        let fused = w.get_weight_norm_fused("conv").unwrap().unwrap();
        assert!((fused.data[0] - 6.0).abs() < 1e-6);
        assert!((fused.data[1] - 8.0).abs() < 1e-6);
        // Missing either half → None, not an error.
        assert!(w.get_weight_norm_fused("nope").unwrap().is_none());
        std::fs::remove_file(&path).unwrap();
    }
}
