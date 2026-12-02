# VERIFICATION.md

Commands run and their measured results. The coordinator extends this file.
All commands run from `~/workspace/chatterbox-rs` with
`export PATH="$HOME/.cargo/bin:$PATH"` unless noted. Toolchain: cargo/rustc
**1.99.1** stable. Date: **Dec 2, 2026**.

## CPU tests — PASS

```
cargo test --workspace
```

- chatterbox-core lib: **46 passed, 0 failed**
- tokenizer_fixture: 4 passed (load/vocab, encode "hello world" → [4,3,5],
  unknown → [UNK], decode round-trip)
- config_fixture: 2 passed
- shapes: 9 passed (T3 prefill/logits, CFG generate, Perceiver, VoiceEncoder,
  Linear/Embedding, mel frontends, FSQ bounds, CFM loop, Q8 round-trip,
  config defaults)
- wav_header: 2 passed (RIFF header bytes, hound round-trip)
- cli_help: 5 passed, **1 ignored** (`synthesize_real_weights` — needs the
  ~3.19 GB download; run `cargo test -- --ignored` with
  `CHATTERBOX_WEIGHTS` / `CHATTERBOX_REF_WAV` set)
- chatterbox-cli / chatterbox-wasm lib: 0 tests each

**Total: 68 passed, 0 failed, 1 ignored.**

## Lint — PASS

```
cargo fmt --all            # clean (no diff)
cargo clippy --workspace --all-targets   # 0 warnings
```

## CUDA feature — COMPILES (runtime NOT verified)

```
cargo check -p chatterbox-core --features cuda   # Finished, no errors
```

- `nvidia-smi` is **not present** on this VM; there is **no GPU and no
  CUDA runtime** here. The check is compile-only. Runtime (cuBLAS SGEMM,
  upload/download) is unverified — needs a CUDA machine.
- Two cudarc 0.17.8 API facts found by compiling (not guessing):
  `CudaDevice` is `CudaContext` in 0.17, and `DriverError`/`CublasError`
  are Debug-only (use `{:?}`). The crate also needs the
  `dynamic-loading` + a CUDA-version feature (`cuda-12080`) — see
  `crates/chatterbox-core/Cargo.toml`.

## wasm32 — BUILDS, size measured

```
cargo build -p chatterbox-wasm --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir web/pkg target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm
```

| Artifact | Bytes | Gzipped (`gzip -9`) |
|---|---|---|
| `target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm` | 551,571 | 130,032 |
| `web/pkg/chatterbox_wasm_bg.wasm` (wasm-bindgen output) | 107,638 | 46,871 |
| `web/pkg/chatterbox_wasm.js` (glue) | 18,411 | — |

Budget: **< 3 MB gzipped — met** (46,871 gzipped for the deployable
`_bg.wasm`). `wasm-opt` and `wasm-strip` are **not installed** on this VM,
so no `-Oz` measurement yet — CI installs them and reports the optimized
size; the CI budget check gates on the gzipped `_bg.wasm`.
Note: `strip = true` in the release profile makes wasm-bindgen warn that
the `target_features` custom section is missing; benign for v0.1.

## CLI smoke — PASS

```
cargo run -q -p chatterbox-cli -- --help        # exit 0, lists 3 subcommands
cargo run -q -p chatterbox-cli -- info          # prints pipeline + backends
cargo run -q -p chatterbox-cli -- download --dry-run   # lists 5 files + sizes + URLs
cargo run -q -p chatterbox-cli -- synthesize --text hello --voice no.wav \
    --out /tmp/o.wav --weights /tmp/no-weights
# -> Error: weights not found: missing 4 in /tmp/no-weights: ... Run `chatterbox-rs download` first.
#    (conds.pt is downloaded but not required — see weights.rs)
cargo run -q -p chatterbox-core --example config_print   # prints default config JSON
```

## Tokenizer findings (verified by test, not assumed)

- `tokenizers` 1.0.0-rc.5 is a rewrite: `Tokenizer::from_file` /
  `get_ids` do not exist; the API is `canonicalize_file` + `from_json`
  + `pipeline::Tokenizer::encode` with `EncodeOptions::default()`.
- Upstream ships a **v1.0** `tokenizer.json`; 1.0 only reads v2.0, so the
  loader canonicalizes 1.0 → 2.0 first.
- The 1.0 slim JSON reader **does not support the `WordLevel` decoder**
  (no `config` feature exists on the facade to enable a full reader), so
  the loader strips the `decoder` key before parsing — encode never uses
  it, and `decode()` joins token strings itself.
- `[SPACE]` is a special token: `decode_tokens(..., skip_special_tokens:
  true)` drops it, so decode uses `false`.

## Not verified (needs other machines / v0.2)

- CUDA runtime (no GPU on this VM).
- WebGPU runtime in a real browser (the `web/` page loads, but no live
  browser check was run from this subagent).
- Real-audio synthesis (needs weights + the v0.2 Conformer/U-Net/HiFT
  stack; the `#[ignore]`d e2e test is the hook for it).
- `wasm-opt -Oz` size (tool not installed on this VM).

## Coordinator re-verification (Dec 2, 2026, cargo/rustc 1.99.1, independent re-run)
- `cargo test --workspace`: 68 passed, 0 failed, 1 ignored (real-weights e2e) — matches implementer's report.
- `cargo fmt --all -- --check`: clean.
- `cargo clippy --workspace --all-targets`: 0 warnings.
- `cargo check -p chatterbox-core --features cuda`: compiles. CUDA runtime NOT verified — no `nvidia-smi`, no GPU on this VM (compile-only).
- `cargo check -p chatterbox-wasm --target wasm32-unknown-unknown`: clean.
- Wasm size re-measured: `web/pkg/chatterbox_wasm_bg.wasm` 107,638 B raw, 46,948 B gzipped — under the <3 MB budget. `wasm-opt`/`wasm-strip` not installed on this VM, so no `-Oz` number yet (CI gates on gzipped size).
- CLI smoke: `--help`, `info` pass; `synthesize` without `--voice` correctly errors on missing args (no fake audio path).
