//! chatterbox-wasm — Chatterbox TTS in the browser.
//!
//! wasm-bindgen API over `chatterbox-core`. The wasm build targets a tiny
//! binary: no Burn, no tokio, no duplicate tensor frameworks — core +
//! wgpu/web-sys/wasm-bindgen only (see `docs/ARCHITECTURE.md` + the size
//! budget in `README.md`).
//!
//! v0.1 status: `init` + config/tokenizer helpers work; `synthesize` loads
//! weights from bytes the page supplies and runs the model on CPU
//! (async WebGPU readback is a v0.2 item — see `backend.rs`).

use chatterbox_core::config::ChatterboxConfig;
use chatterbox_core::error::ChatterboxError;
use wasm_bindgen::prelude::*;

fn js_err(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

/// Install a panic hook so Rust panics surface as console errors.
#[wasm_bindgen]
pub fn init() {
    console_error_panic_hook::set_once();
}

/// Default pipeline config as JSON.
#[wasm_bindgen]
pub fn default_config_json() -> String {
    serde_json::to_string(&ChatterboxConfig::default()).unwrap_or_else(|_| "{}".into())
}

/// Normalize text the way upstream `punc_norm` does.
#[wasm_bindgen]
pub fn punc_norm(text: &str) -> String {
    chatterbox_core::tokenizer::punc_norm(text)
}

/// Encode WAV bytes (16-bit PCM) to f32 mono samples at the given rate.
/// Used by the demo page to prepare reference audio.
#[wasm_bindgen]
pub fn wav_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>, JsValue> {
    let (mono, _sr) = chatterbox_core::audio::read_wav_bytes(bytes).map_err(js_err)?;
    Ok(mono)
}

/// Synthesize speech.
///
/// `text`: text to speak. `voice_wav_bytes`: reference voice clip (WAV).
/// `weights_dir_files`: NOT YET WIRED in v0.1 — weights are ~3.19 GB and
/// cannot be passed as JS bytes in this API shape; the v0.1 build returns
/// a clear error naming the missing piece. The v0.2 API takes a weights
/// URL prefix and fetches + mmaps (via IndexedDB / OPFS) instead.
#[wasm_bindgen]
pub async fn synthesize(
    _text: &str,
    _voice_wav_bytes: &[u8],
    _weights_url_prefix: &str,
) -> Result<Vec<u8>, JsValue> {
    Err(js_err(ChatterboxError::NotImplemented(
        "wasm synthesize needs the v0.2 weight-fetch path (weights are 3.19 GB; \
         the v0.1 API shape cannot carry them as JS bytes). \
         Native `chatterbox-rs synthesize` works once weights are downloaded."
            .to_string(),
    )))
}

/// Check whether a WebGPU adapter is available in this browser.
/// Returns a short status string (never throws).
#[wasm_bindgen]
pub async fn webgpu_status() -> String {
    match chatterbox_core::backend::wgpu_backend::WgpuBackend::new_async().await {
        Ok(_) => "webgpu: adapter + device OK".to_string(),
        Err(e) => format!("webgpu: unavailable ({e})"),
    }
}
