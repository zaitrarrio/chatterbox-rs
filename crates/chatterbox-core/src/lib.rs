//! chatterbox-core — lean hand-rolled Chatterbox TTS engine.
//!
//! No heavy ML framework: a minimal f32 tensor engine (`tensor`), a small
//! fused-op [`Backend`] trait with CPU / cudarc-CUDA / wgpu-WebGPU
//! implementations (`backend`), and the upstream-faithful model modules
//! (`t3`, `s3gen`, `vocoder`, `conditioning`, `s3tokenizer`).
//!
//! See `docs/ARCHITECTURE.md` for the backend split and `docs/REUSE.md`
//! for what was reused (by design) from fastvideo-rs / fastwan-rs.

pub mod audio;
pub mod backend;
pub mod conditioning;
pub mod config;
pub mod error;
pub mod fft;
pub mod nn;
pub mod pipeline;
pub mod quant;
pub mod s3gen;
pub mod s3tokenizer;
pub mod sampling;
pub mod shaders;
pub mod t3;
pub mod t3_gpt2;
pub mod tensor;
pub mod tokenizer;
pub mod turbo;
pub mod vocoder;
pub mod weights;

pub use config::ChatterboxConfig;
pub use error::{ChatterboxError, Result};
pub use pipeline::ChatterboxTTS;
pub use tensor::Tensor;
pub use turbo::ChatterboxTurboTTS;
