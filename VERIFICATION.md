# VERIFICATION.md

Commands run and their measured results. The coordinator extends this file.
All commands run from `~/workspace/chatterbox-rs` with
`export PATH="$HOME/.cargo/bin:$PATH"` unless noted. Toolchain: cargo/rustc
**1.99.1** stable. Date: **Dec 2, 2026**.

## v0.3 — Turbo (Dec 2, 2026, cargo/rustc 1.99.1)

### CPU tests — PASS (132 passed, 1 ignored)

```
cargo test --workspace
```

- chatterbox-core lib: **107 passed, 0 failed** (was 90 in v0.2; new:
  GPT-2 block shapes + prefill/step agreement + `generate_turbo`
  termination, Conv1D-transpose load test, BPE fixture round-trip +
  Turbo `punc_norm`, meanflow mixer identity + 2-step `basic_euler` +
  `forward_meanflow` == `forward` with identity mixer, Turbo
  conditioning incl. > 5 s enforcement and 375-token truncation,
  KV-cache transpose fix)
- tokenizer_fixture: 4 passed; config_fixture: 2 passed
- shapes: **12 passed**; wav_header: 2 passed; cli_help: 5 passed,
  **1 ignored** (`synthesize_real_weights` — see below)
- **Total: 132 passed, 0 failed, 1 ignored.**

### Lint — PASS

```
cargo fmt --all --check   # clean
cargo clippy --workspace --all-targets   # 0 warnings
```

### CUDA feature — COMPILES (runtime NOT verified)

```
cargo check -p chatterbox-core --features cuda   # Finished, no errors
```

No GPU / `nvidia-smi` on this VM (compile-only).

### wasm32 — BUILDS, size measured (v0.3)

```
cargo check -p chatterbox-wasm --target wasm32-unknown-unknown   # clean
cargo build -p chatterbox-wasm --target wasm32-unknown-unknown --release
wasm-pack build --target web --release --out-dir crates/web/pkg-test
binaryen-version_130/bin/wasm-opt --enable-bulk-memory -Oz \
    crates/web/pkg-test/chatterbox_wasm_bg.wasm -o ...opt.wasm
```

| Artifact | Bytes | Gzipped (`gzip -9`) |
|---|---|---|
| `target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm` | 585,409 | — |
| `chatterbox_wasm_bg.wasm` (wasm-pack / wasm-bindgen output) | **136,683** | **57,279** |
| same, after `wasm-opt -Oz` | **121,012** | **55,869** |

Budget: **< 3 MB gzipped — met** (57,279 gzipped unoptimized,
55,869 after `-Oz`). `wasm-pack build` itself now works on this VM
(v0.2's "wasm-pack is broken" note is stale); only its built-in
wasm-opt step still fails (binaryen 130 download from GitHub releases
blocked by the egress proxy), so it is disabled in
`crates/chatterbox-wasm/Cargo.toml`
(`[package.metadata.wasm-pack.profile.release] wasm-opt = false`).
Binaryen 130 was downloaded with `curl`, extracted to a scratch dir
(`binaryen-version_130/`, removed after use), and run manually.
Two gotchas, both recorded: (1) wasm-opt on the wasm-pack output
fails validation without `--enable-bulk-memory` — the module uses
`memory.copy`/`memory.fill` but `strip = true` drops the
`target_features` section that would declare bulk-memory; (2)
`wasm-pack --out-dir` resolves relative to the crate dir, so the
first v0.3 run landed in `crates/web/pkg-test/` (removed after
measuring) — the shipped demo still uses `web/pkg/`.

### Turbo weights — DOWNLOADED, sizes verified, keys verified

Downloaded with `curl -L --fail --retry 3 -C -` via
`download-turbo.sh` (the CLI's own `download` fails on this VM:
`ureq`/rustls does not trust the egress proxy's MITM CA — same
known quirk as v0.2). `s3gen.safetensors` was hardlinked from
`weights/` (same blob). All byte counts match the manifest exactly:

| File | Bytes | Expected |
|---|---|---|
| `t3_turbo_v1.safetensors` | 1,915,480,052 | 1,915,480,052 |
| `s3gen_meanflow.safetensors` | 1,064,875,036 | 1,064,875,036 |
| `s3gen.safetensors` | 1,056,484,620 | 1,056,484,620 |
| `ve.safetensors` | 5,695,784 | 5,695,784 |
| `vocab.json` | 999,186 | 999,186 |
| `merges.txt` | 456,318 | 456,318 |
| `tokenizer_config.json` | 3,878 | 3,878 |
| `conds.pt` | 169,454 | 169,454 |

Key verification (safetensors header parses, no full load):
- `t3_turbo_v1.safetensors`: **299 keys** — 24 layers × 12 + 11
  top-level. `c_attn.weight` `[1024, 3072]`, `c_fc.weight`
  `[1024, 4096]`, `mlp.c_proj.weight` `[4096, 1024]` — Conv1D
  `[in, out]`, transposed at load. `speech_head` `[6563, 1024]`,
  `text_head` `[50276, 1024]`, `spkr_enc` `[1024, 256]` standard
  `[out, in]`. `wte` present but never loaded (deleted upstream).
- `s3gen_meanflow.safetensors`: **2,491 keys**; mixer key
  `flow.decoder.estimator.time_embed_mixer.weight` exists with shape
  `[1024, 2048]` (matches `Linear(2048→1024, bias=False)`). The only
  other meanflow-only key vs the standard checkpoint is the
  `tokenizer.window` buffer (ignored by the loader).

### BPE — VERIFIED against the real Turbo vocab

The stage probe encodes `"Hello world."` (after Turbo `punc_norm`)
as `[15496, 995, 13]` — the canonical GPT-2 ids (`Hello` 15496,
` world` 995, `.` 13) — and decodes back. The unit-test fixture
(`"Hello world"` → `[11, 16]` in a mini vocab) covers the merge
machinery without the weights.

### Real-weights Turbo probe — PIPELINE PROVEN END-TO-END

`crates/chatterbox-cli/examples/stage_probe_turbo.rs`, release,
`--weights weights-turbo --voice weights/ref6.wav --text "Hello world"
--max-tokens 8 --out weights-turbo/probe_out.wav`
(log `weights-turbo/probe.log`):

- load OK in **18.05 s** (GPT-2 T3 + meanflow S3Gen + S3Gen + VE +
  BPE tokenizer, all `from_weights` loaders pass against the real
  files)
- prepare_conditionals OK **+42.07 s**: prompt emb `[1, 151, 1024]`,
  prompt tokens 148 (6 s ref → 148 tokens, under the 375 cap)
- BPE: `"Hello world."` → `[15496, 995, 13]`
- T3 generate 9 tokens (1 prefill + 8 steps) **+53.49 s
  (5.94 s/token)**: `[757, 109, 3961, 4540, 4834, 5830, 4372, 3644,
  716]` — all valid (< 6561), no EOS in 8 capped tokens
- S3Gen `tokens_to_mel` (meanflow, 2 steps) OK **+35.79 s**, mel
  `[1, 23, 80]` (23 generated frames)
- vocoder OK **+21.58 s**: 11,056 samples (0.46 s audio),
  finite=true, peak=0.2609, rms=0.0795
- wrote `weights-turbo/probe_out.wav`
- **Total ~2.9 min for 8 capped tokens.**

Comparison vs v0.2 (standard Llama path, same VM, same naive CPU
engine): T3 **5.94 s/token vs 17.1 s/token** — but the v0.2 number
was measured with the KV-cache time/head bug present (see below), so
it is not a clean apples-to-apples speedup; the Turbo number is
post-fix and includes the ~380-token prefill amortized over 9 tokens.
CFM: meanflow **2 steps in 35.79 s** for 23 mel frames vs v0.2's
10-step cosine Euler + CFG (123.5 s for 9 mel frames, batch-doubled
CFG) — again not directly comparable (different token counts and
CFG), but the 2-step path is real and measured.

**No real human voice reference exists in this repo.** The probe
reference `weights/ref6.wav` is a **6 s, 440 Hz sine tone** (24 kHz
mono, created as a probe fixture, gitignored) — the Turbo pipeline
requires > 5 s, and the standard `weights/ref.wav` is only 3 s.
The probe therefore proves the pipeline runs + its timing, NOT
voice quality; EOS/babbling behaviour against a sine tone is
expected to be poor (no EOS in the 8 capped tokens). Nobody has
listened to a real-voice phrase yet.

### KV-cache bug — found by a v0.3 test, fixed, affects v0.2

`nn.rs`: `KvCache` appends store `[seq, batch, heads, head_dim]`,
but `k_tensor()`/`v_tensor()` returned the raw bytes declared as
`[batch, heads, seq, head_dim]` — time and head axes swapped. The
GPT-2 prefill/step equivalence test caught it (layer-0 outputs for
tokens 0..3 differed by 0.0175 between a 5-token and a 4-token
prefill, last token agreed). Fixed by transposing in the accessors;
prefill/step agreement is now exact (diff 0). **This also affected
v0.2's Llama path** — standard generation before v0.3 attended to
mixed head/time keys, so all v0.2 real-weights numbers (17.1 s/token,
the detached `synthesize` babbling) were measured with wrong
attention. The fix is in `nn.rs` (shared by both T3 backends) and is
covered by the prefill/step tests.

### CLI smoke — PASS

```
./target/release/chatterbox-rs --help   # exit 0, 3 subcommands
./target/release/chatterbox-rs info --model turbo --json
#   prints turbo config (text 50276, speech 6563, cond prompt 375, GPT-2 1024/24/16)
./target/release/chatterbox-rs download --model turbo --dry-run
#   "all turbo weights present in weights-turbo"
./target/release/chatterbox-rs download --model nano --dry-run
#   lists 7 files (t3_nano_v1.safetensors 869,899,204 B + turbo meanflow/s3gen/ve/tokenizer)
./target/release/chatterbox-rs synthesize --model turbo --text "Hello world" \
    --voice weights/ref.wav --out weights-turbo/err.wav
#   -> Error: audio error: Audio prompt must be longer than 5 seconds! (got 3.00s)
./target/release/chatterbox-rs synthesize --model turbo --text "Hello" \
    --voice weights/ref6.wav --out weights-turbo/err2.wav --weights /nonexistent
#   -> Error: weights not found: missing 7 in /nonexistent: ... Run `chatterbox-rs download --model turbo`.
```

### Still open (not verified on this VM)

- Nano real-weights run (`t3_nano_v1.safetensors` not downloaded;
  Nano shares the Turbo path and is unit-tested, but has no probe).
- Full CLI Turbo `synthesize` completion + audio quality judgement
  (probe is capped at 8 tokens against a sine tone; see the
  no-real-voice caveat above).
- CUDA runtime (no GPU on this VM).
- WebGPU runtime in a real browser (compile-checked only).

### Coordinator re-verification — v0.3 (Dec 2, 2026, cargo/rustc 1.99.1, independent re-run)

- `cargo test --workspace`: **132 passed, 0 failed, 1 ignored** — matches
  the implementer's report exactly (core lib 107, shapes 12, fixtures 6,
  wav_header 2, cli_help 5 + 1 ignored).
- `cargo fmt --all -- --check`: clean. `cargo clippy --workspace
  --all-targets`: **0 warnings** (grep count 0).
- `cargo check -p chatterbox-core --features cuda`: clean (compile-only).
  `cargo check -p chatterbox-wasm --target wasm32-unknown-unknown`: clean.
- Wasm rebuilt independently with `wasm-pack build crates/chatterbox-wasm
  --target web --out-dir ../../web/pkg --no-opt`: `web/pkg/
  chatterbox_wasm_bg.wasm` **136,683 B raw** (exact match with the
  implementer's number), **57,156 B gzipped** (implementer: 57,279 B;
  trivial gzip variance) — under the <3 MB budget.
- CLI smoke re-run: `--help`, `info --model turbo`, `download --model
  turbo --dry-run` ("all turbo weights present"), `download --model nano
  --dry-run` (7 files) all pass. Turbo synthesize with the 3 s ref errors
  exactly as documented: `Audio prompt must be longer than 5 seconds!
  (got 3.00s)`, no output file written.
- Probe log `weights-turbo/probe.log` read back: load 18.05 s,
  prepare_conditionals +42.07 s, T3 9 tokens +53.49 s (5.94 s/token),
  meanflow tokens_to_mel +35.79 s, vocoder +21.58 s, 11,056 samples,
  finite=true, peak 0.2609 — matches the implementer's report.
- Remote tip re-checked before push: `7d9a74c7`, unchanged since v0.2.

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
