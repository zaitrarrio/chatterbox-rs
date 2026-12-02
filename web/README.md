# web/ — browser demo

Static demo page for the `chatterbox-wasm` build.

## Build the wasm package first

```sh
cargo build -p chatterbox-wasm --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir web/pkg \
  target/wasm32-unknown-unknown/release/chatterbox_wasm.wasm
```

(`wasm-bindgen` CLI 0.2.130; must match the crate version.)

## Serve it

```sh
python3 -m http.server --directory web 8000
# open http://localhost:8000
```

The page loads `pkg/chatterbox_wasm.js`, calls `init()`, shows the default
config + `punc_norm`, decodes a reference WAV, and reports WebGPU status.
`synthesize()` in v0.1 returns a clear `NotImplemented` error — the full
browser synthesis path (fetching the ~3.19 GB weights, async WebGPU
readback) is a v0.2 item; see README.md.
