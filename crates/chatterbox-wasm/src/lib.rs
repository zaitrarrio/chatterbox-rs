//! chatterbox-wasm — Chatterbox TTS in the browser.
//!
//! wasm-bindgen API over `chatterbox-core`. The wasm build targets a tiny
//! binary: no Burn, no tokio, no duplicate tensor frameworks — core +
//! wgpu/web-sys/wasm-bindgen only (see `docs/ARCHITECTURE.md` + the size
//! budget in `README.md`).
//!
//! v0.2 status: `init` + config/tokenizer helpers work; the async WebGPU
//! readback is implemented (`WgpuBackend::*_async` in core, wired up here
//! as `webgpu_add` / `webgpu_selftest`); `synthesize` still waits on the
//! weight-fetch path (3.19 GB of weights cannot be passed as JS bytes —
//! the v0.2 API takes a weights URL prefix and fetches via IndexedDB /
//! OPFS instead). Until then the model forward runs on CPU natively.

// Only used by the wasm32-only `webgpu_add` / `webgpu_selftest` fns.
#[cfg(target_arch = "wasm32")]
use chatterbox_core::backend::wgpu_backend::WgpuBackend;
#[cfg(target_arch = "wasm32")]
use chatterbox_core::backend::{Backend, CpuBackend};
use chatterbox_core::config::ChatterboxConfig;
use chatterbox_core::error::ChatterboxError;
#[cfg(target_arch = "wasm32")]
use chatterbox_core::tensor::Tensor;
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

/// Normalize text the way upstream Turbo `punc_norm` does (reduced
/// variant: no `...` → `, `, no `;` rule, no ` - ` rule).
#[wasm_bindgen]
pub fn punc_norm_turbo(text: &str) -> String {
    chatterbox_core::tokenizer::punc_norm_turbo(text)
}

/// Default Turbo pipeline config as JSON (GPT-2-medium T3 + meanflow S3Gen).
#[wasm_bindgen]
pub fn default_turbo_config_json() -> String {
    serde_json::to_string(&ChatterboxConfig::turbo()).unwrap_or_else(|_| "{}".into())
}

/// Default Nano pipeline config as JSON (GPT-2-small T3 + meanflow S3Gen).
#[wasm_bindgen]
pub fn default_nano_config_json() -> String {
    serde_json::to_string(&ChatterboxConfig::nano()).unwrap_or_else(|_| "{}".into())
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
/// `weights_url_prefix`: NOT YET WIRED — weights are ~3.19 GB and cannot
/// be passed as JS bytes in this API shape; the v0.2 API takes a weights
/// URL prefix and fetches + caches them (via IndexedDB / OPFS) instead.
/// This stays a stub on purpose: the async WebGPU readback it would use
/// is already implemented (`WgpuBackend::*_async`, see `webgpu_selftest`
/// below), but without a weight-fetch path there is no model to run, and
/// faking a result here would be worse than a clear error. Native
/// `chatterbox-rs synthesize` works once weights are downloaded.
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

/// Add two equal-length f32 slices elementwise on the WebGPU backend,
/// using the async readback (`WgpuBackend::add_async`). This is the
/// wasm-side entry point for the async path: it exercises the full
/// dispatch → `map_async` → promise-resolution round-trip from JS.
/// wasm32-only: the `*_async` methods exist only on that target, so a
/// native build of this crate (e.g. workspace clippy) must not see it.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn webgpu_add(a: &[f32], b: &[f32]) -> Result<Vec<f32>, JsValue> {
    if a.len() != b.len() {
        return Err(js_err("webgpu_add: input lengths differ"));
    }
    let be = WgpuBackend::new_async().await.map_err(js_err)?;
    let ta = Tensor::new(vec![a.len()], a.to_vec()).map_err(js_err)?;
    let tb = Tensor::new(vec![b.len()], b.to_vec()).map_err(js_err)?;
    let out = be.add_async(&ta, &tb).await.map_err(js_err)?;
    Ok(out.data)
}

/// Self-test the async WebGPU path in this browser: runs `add_async`,
/// `matmul_async`, and `rmsnorm_async` on small fixed tensors and
/// checks them against the CPU reference. Returns a status string on
/// success; throws if WebGPU is unavailable or any result mismatches.
/// wasm32-only (see `webgpu_add`).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn webgpu_selftest() -> Result<String, JsValue> {
    let be = WgpuBackend::new_async().await.map_err(js_err)?;
    let cpu = CpuBackend;
    let approx = |a: &[f32], b: &[f32], tol: f32| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    };

    let a = Tensor::new(vec![2, 3], vec![1.0, -2.0, 3.0, 0.5, 4.0, -1.5]).map_err(js_err)?;
    let b = Tensor::new(vec![2, 3], vec![2.0, 3.0, -1.0, 1.5, -4.0, 2.5]).map_err(js_err)?;
    let got = be.add_async(&a, &b).await.map_err(js_err)?;
    let want = cpu.add(&a, &b).map_err(js_err)?;
    if !approx(&got.data, &want.data, 1e-6) {
        return Err(js_err("webgpu_selftest: add_async mismatch vs CPU"));
    }

    let m1 = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, -1.0, 0.0, 2.0]).map_err(js_err)?;
    let m2 = Tensor::new(vec![3, 2], vec![4.0, -1.0, 0.0, 2.0, 1.0, 3.0]).map_err(js_err)?;
    let got = be.matmul_async(&m1, &m2).await.map_err(js_err)?;
    if !approx(&got.data, &[7.0, 12.0, -2.0, 7.0], 1e-5) {
        return Err(js_err("webgpu_selftest: matmul_async mismatch vs CPU"));
    }

    let x =
        Tensor::new(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, -1.0, 0.0, 2.0, -2.0]).map_err(js_err)?;
    let gamma = Tensor::new(vec![4], vec![1.0, 0.5, 2.0, 1.5]).map_err(js_err)?;
    let got = be.rmsnorm_async(&x, &gamma, 1e-5).await.map_err(js_err)?;
    let want = cpu.rmsnorm(&x, &gamma, 1e-5).map_err(js_err)?;
    if !approx(&got.data, &want.data, 1e-5) {
        return Err(js_err("webgpu_selftest: rmsnorm_async mismatch vs CPU"));
    }

    Ok("webgpu selftest OK: add + matmul + rmsnorm via async readback match CPU".to_string())
}
