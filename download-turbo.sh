#!/bin/bash
# Turbo weights download via curl (ureq/rustls does not trust egress proxy MITM CA on this VM).
set -u
cd ~/workspace/chatterbox-rs/weights-turbo || exit 1
BASE="https://huggingface.co/ResembleAI/chatterbox-turbo/resolve/main"
# s3gen.safetensors is the same blob as the standard weights: hardlink if present.
if [ ! -f s3gen.safetensors ]; then
  if [ -f ../weights/s3gen.safetensors ]; then
    ln ../weights/s3gen.safetensors s3gen.safetensors && echo "hardlinked s3gen.safetensors"
  else
    echo "== s3gen.safetensors =="
    curl -L --fail --retry 3 -C - -o s3gen.safetensors.tmp "$BASE/s3gen.safetensors" && mv s3gen.safetensors.tmp s3gen.safetensors && ls -l s3gen.safetensors
  fi
fi
for f in t3_turbo_v1.safetensors s3gen_meanflow.safetensors ve.safetensors vocab.json merges.txt tokenizer_config.json special_tokens_map.json added_tokens.json conds.pt; do
  if [ -f "$f" ]; then echo "skip $f (exists)"; continue; fi
  echo "== $f =="
  curl -L --fail --retry 3 -C - -o "$f.tmp" "$BASE/$f" && mv "$f.tmp" "$f" && ls -l "$f"
done
echo DONE; ls -lh
