#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
dir=assets/clip-tokenizer
mkdir -p "$dir"
base=https://huggingface.co/openai/clip-vit-large-patch14/resolve/e9c2a4fe1a4c98286816d3c7392c89c9c9b4865a
fetch() {
  local file="$1" hash="$2" dest="$dir/$1" part="$dir/$1.part"
  if [ -f "$dest" ]; then
    printf '%s  %s\n' "$hash" "$dest" | shasum -a 256 -c -
    return
  fi
  trap 'rm -f "$part"' EXIT
  curl --fail --location --retry 2 "$base/$file" -o "$part"
  printf '%s  %s\n' "$hash" "$part" | shasum -a 256 -c -
  mv "$part" "$dest"
  trap - EXIT
}
fetch vocab.json 3f0c4f7d2086b61b38487075278ea9ed04edb53a03cbb045b86c27190fa8fb69
fetch merges.txt 9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a
