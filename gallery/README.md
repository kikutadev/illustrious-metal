# Illustration gallery

New original examples generated with Illustrious Metal and individually reviewed for artwork quality. These are standalone native renders; the ComfyUI workflows are documented separately.

| Blue glass | Plum window |
|---|---|
| <img src="blue-glass.png" width="360" alt="Blue-haired woman holding a glass sphere"> | <img src="plum-window.png" width="360" alt="Purple-haired woman seated by a window"> |
| Fine Anime Screencap XL Illustrious V2 | Add Micro Details Illustrious v6 |
| [Prompt](../examples/gallery-blue-glass.json) | [Prompt](../examples/gallery-plum-window.json) |

Both use the original FP16 [WAI-illustrious-SDXL v17](https://civitai.com/models/827184?modelVersionId=2883731), DPM++ 2M / Karras, 24 steps and CFG 5.

| Setting | Blue glass | Plum window |
|---|---|---|
| Resolution | 896 × 1152 | 1024 × 1280 |
| Seed | 4931 | 4242 |
| U-Net strength | 0.35 | 0.5 |
| CLIP strength | 0 | 0.25 |
| Native wall time (M1 Max, individual run) | 63.66 s | 70.41 s |
| Adapter source | [Civitai V2](https://civitai.com/models/345962?modelVersionId=1932613) | [Civitai v6](https://civitai.com/models/1377820?modelVersionId=2832991) |
| Local adapter filename | anime-screencap-illustrious-v2.safetensors | add-micro-details-illustrious-v6.safetensors |

Adapter SHA-256:

- Fine Anime Screencap V2: `787f7c7547b24d0003de7afb5c74c83da960e27e58b97ddd7136e92735359903`.
- Add Micro Details v6: `ce12af9c5e510a745618f76f1197c5776cd283e5dddd707fc0371afd940b4454`.

## Reproduce

Download the corresponding checkpoint and adapter versions separately, review their authors' terms, and follow the repository build instructions. No model weights are distributed in this gallery.

```sh
mkdir -p output
target/release/illustrious-metal render \
  models/wai-v17.safetensors examples/gallery-blue-glass.json 896 1152 output/blue-glass \
  --tokenizer assets/clip-tokenizer --preset stream --direct-weight-read \
  --steps 24 --cfg 5 --seed 4931 --sampler dpmpp_2m --scheduler karras \
  --lora models/anime-screencap-illustrious-v2.safetensors --lora-scale 0.35 --lora-clip-scale 0 \
  --vae-norm-fused --vae-residual-fused --vae-wg-up --vae-wg4 --wg-aligned --latent-checkpoint-every 0

target/release/illustrious-metal render \
  models/wai-v17.safetensors examples/gallery-plum-window.json 1024 1280 output/plum-window \
  --tokenizer assets/clip-tokenizer --preset stream --direct-weight-read \
  --steps 24 --cfg 5 --seed 4242 --sampler dpmpp_2m --scheduler karras \
  --lora models/add-micro-details-illustrious-v6.safetensors --lora-scale 0.5 --lora-clip-scale 0.25 \
  --vae-norm-fused --vae-residual-fused --vae-wg-up --vae-wg4 --wg-aligned --latent-checkpoint-every 0
```

The gallery illustrates two adapter configurations, not an isolated comparison of adapter effects or a benchmark against another engine.
