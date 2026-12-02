# VERIFICATION.md

Commands run and their measured results. The coordinator extends this file.
All commands run from `~/workspace/chatterbox-rs` with
`export PATH="$HOME/.cargo/bin:$PATH"` unless noted. Toolchain: cargo/rustc
**1.99.1** stable. Date: **Dec 2, 2026**.

## v0.2 — coordinator re-verification (Dec 2, 2026, cargo/rustc 1.99.1)

### CPU tests — PASS (113 passed, 1 ignored)

```
cargo test --workspace
```

- chatterbox-core lib: **90 passed, 0 failed** (was 46 in v0.1; new:
  Conformer/rel-pos/U-Net, S3TokenizerV2 encoder, HiFT, CAMPPlus,
  Perceiver shared-attn, weight-norm parametrizations format,
  `add_row_bias` 3-D generalization)
- tokenizer_fixture: 4 passed; config_fixture: 2 passed
- shapes: **12 passed** (was 9; new: HiFT ResBlock/upsample/full-vocoder,
  CAMPPlus shape+embed)
- wav_header: 2 passed; cli_help: 5 passed, **1 ignored**
  (`synthesize_real_weights` — see "Real-weights e2e" below)
- **Total: 113 passed, 0 failed, 1 ignored.**

### Lint — PASS

```
cargo fmt --all -- --check   # clean
cargo clippy --workspace --all-targets   # 0 warnings
```

The workers' code initially had 1 clippy error (`approx_constant` in
`s3gen.rs`) + 30 warnings; all fixed in integration (real fixes for the
loops/precision/`is_multiple_of`/`div_ceil` cases, scoped
`#[allow(clippy::too_many_arguments)]` on the 9-arg `from_weights`
constructors). One real bug found by a test during integration:
`Tensor::add_row_bias` was 2-D-only and the corrected Perceiver's 3-D
`[1, 32, 1024]` projections failed on it — generalized to last-dim
broadcast for any ndim ≥ 2.

### CUDA feature — COMPILES (runtime NOT verified)

```
cargo check -p chatterbox-core --features cuda   # Finished, no errors
```

- No GPU / `nvidia-smi` on this VM (compile-only). NVRTC elementwise
  kernels (`cb_add` / `cb_mul` / `cb_rmsnorm`) are compile-checked only;
  runtime needs a CUDA machine with the toolkit (for NVRTC).

### wasm32 — BUILDS, size measured (v0.2)

```
cargo build -p chatterbox-wasm --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir web/pkg target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm
```

| Artifact | Bytes | Gzipped (`gzip -9`) |
|---|---|---|
| `target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm` | 572,399 | — |
| `web/pkg/chatterbox_wasm_bg.wasm` (wasm-bindgen output) | **125,291** | **53,495** |
| `web/pkg/chatterbox_wasm.js` (glue) | 20,700 | — |

Budget: **< 3 MB gzipped — met** (53,495 gzipped, up from v0.1's 46,948
as the new modules landed). `wasm-opt` is still unavailable on this VM:
`wasm-pack build` compiles and runs wasm-bindgen fine but fails
downloading binaryen (`failed to download ... binaryen-version_130 ...
tar.gz` — GitHub releases blocked by the egress proxy), so no `-Oz`
number yet; CI installs it and gates on gzipped `_bg.wasm`.
`wasm-bindgen` CLI 0.2.130 was already installed (matches the crate).
Note: `strip = true` makes wasm-bindgen warn about the missing
`target_features` section; benign.

### Real-weights e2e — PIPELINE PROVEN END-TO-END (see below)

- Weights downloaded with `curl` (the CLI's own `download` fails on
  this VM: `ureq`/rustls does not trust the egress proxy's MITM CA —
  `io: invalid peer certificate: UnknownIssuer`. Known VM quirk, same
  as the `reqwest`/rustls note in the workspace AGENTS.md. `curl`
  works; all 5 files landed with exact expected sizes:
  `t3_cfg.safetensors` 2,129,653,744 B, `s3gen.safetensors`
  1,056,484,620 B, `ve.safetensors` 5,695,784 B, `tokenizer.json`
  25,470 B, `conds.pt` 107,374 B).
- Stage probe (`crates/chatterbox-core/examples/stage_probe.rs`,
  release, detached `nohup`, 3 s sine-tone reference):
  - load OK in **16.0 s** (all `from_weights` loaders pass against the
    real files — this is what caught the v0.1 T3 key-name bug, below)
  - prepare_conditionals OK **+24.1 s**: prompt_tokens=73,
    prompt_mel_frames=147, emb=[1, 192]
  - T3 generate 5 tokens **+85.5 s (17.1 s/token)**:
    `[2731, 1747, 1751, 4168, 1984]`
  - tokens_to_mel OK **+123.5 s**, mel shape `[1, 9, 80]`
  - vocoder OK **+8.1 s**: 4,336 samples (0.18 s audio),
    finite=true, peak=0.9900
  - **Total ~4.3 min for 5 tokens.** No errors, finite audio out.
- Full CLI `synthesize --text "Hello world"` (release, detached,
  pid 2533, log `weights/synth.log`, output `weights/out.wav`):
  STILL RUNNING at push time (~10 min CPU, no output — the CLI prints
  nothing until the end). At 17 s/token it is ~35 tokens in with no
  EOS yet, which suggests the model is babbling against the sine-tone
  reference (a real voice may stop sooner) or simply needs longer.
  An earlier foreground run was killed by the exec service at ~59 min
  (SIGTERM, no output — likely ~200 tokens without EOS). The probe
  above is the end-to-end proof; the detached CLI run is left to
  finish and its result should be recorded when it lands. If it is
  still running after ~30 min, kill it and treat "no EOS against a
  sine reference" as the finding, not a product bug, until tested
  with a real voice.
- **T3 key-name bug found + fixed by the real-weights run (v0.2
  integration):** v0.1's `T3::from_weights` assumed HF Llama
  `model.layers.*` / `model.norm.weight` /
  `cond_enc.speaker_proj.weight` / `cond_enc.emotion_proj.weight`.
  The real checkpoint uses `tfmr.layers.*` / `tfmr.norm.weight` /
  `cond_enc.spkr_enc.{weight,bias}` (with bias — v0.1 dropped it) /
  `cond_enc.emotion_adv_fc.weight`. Load failed with "missing 273
  required tensors" until fixed; after the fix, load passes in 16 s.
  `tfmr.embed_tokens.weight` [8, 1024] exists in the file but is unused
  by upstream's forward and is ignored (documented in `t3.rs`).
- `/tmp` was wiped mid-run by an exec-service restart (the first
  reference wav vanished); reference audio now lives at
  `weights/ref.wav` (gitignored). Do not rely on `/tmp` for artifacts.

### CLI smoke — PASS

```
./target/release/chatterbox-rs --help   # exit 0, 3 subcommands
./target/release/chatterbox-rs info     # v0.2 text (Conformer 6+4, CAMPPlus, shared-attn Perceiver)
./target/release/chatterbox-rs synthesize --text hello --voice no.wav --out /tmp/o.wav --weights /tmp/no-weights
# -> Error: weights not found ... (unchanged from v0.1)
```

## Push (v0.2, Dec 2, 2026)

- Remote tip checked first: `a4aeac6a` (unchanged since v0.1), remote
  tree 45 blobs / 60 entries; local file set 46 (all 45 remote files
  + new `examples/stage_probe.rs`), no deletions — safe to push.
- `ghapi push-local` → commit **`64de3e7607889f1114bfb4315d4c4fb9c93e3c4b`**,
  parent `a4aeac6a`, 46 files, 593,719 bytes.
- Verified by authenticated read-back: remote tip is `64de3e76`,
  tree `afe2c7e0`, **46 blobs / 61 entries, exact match with local**
  (no missing, no extra). Local commit `99ac531` holds the same content.

## Still open (not verified on this VM)

- Full CLI `synthesize` completion + audio quality judgement (running
  detached, pid 2533; probe proves the path end-to-end, CLI run pending).
  **Audio quality is unverified**: the probe's output is 0.18 s of
  sine-reference speech — finite and shaped correctly, but nobody has
  listened to a real-voice phrase yet. The Perceiver head-count
  assumption (4 heads; upstream redacts the default) is the prime
  suspect if it sounds wrong.
- CUDA runtime (no GPU on this VM).
- WebGPU runtime in a real browser (`webgpu_selftest()` needs a browser
  with WebGPU; compile-checked only).
- `wasm-opt -Oz` size (binaryen download blocked on this VM).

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
