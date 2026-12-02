//! Error type for chatterbox-core.

use thiserror::Error;

#[derive(Error, Debug)]
pub enum ChatterboxError {
    #[error("weights not found: {0}. Run `chatterbox-rs download` first (see README).")]
    WeightsNotFound(String),

    #[error("weight file error: {0}")]
    WeightLoad(String),

    #[error("tensor shape mismatch: {0}")]
    Shape(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("audio error: {0}")]
    Audio(String),

    #[error("unsupported in this build: {0}")]
    Unsupported(String),

    #[error("GPU error: {0}")]
    Gpu(String),

    #[error("not implemented in v0.1: {0}")]
    NotImplemented(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("safetensors error: {0}")]
    Safetensors(#[from] safetensors::SafeTensorError),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, ChatterboxError>;

/// Convenience: mark a v0.1 stub with the reason it is not real yet.
/// Never use this to fake a result — stubs must fail loudly.
pub fn unimplemented<T>(what: &str) -> Result<T> {
    Err(ChatterboxError::NotImplemented(what.to_string()))
}
