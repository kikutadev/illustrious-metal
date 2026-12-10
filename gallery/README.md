# Gallery and compatibility experiments

## First portrait: baseline (no LoRA)

![Original portrait with a book, teal hair and circular background](portrait-baseline.png)

WAI v17 FP16, M1 Max 32 GiB, 1024×1280, DPM++ 2M Karras, 12 steps, CFG 6, seed 607312, stream preset and the VAE flags in the root README. [Exact prompt](../examples/gallery-portrait.json). Total 39.494 s; sampled Metal peak allocation 3,132,686,336 B; process lifetime peak physical footprint 3,191,870,960 B. Single run, not a comparative benchmark.

Visual review: coherent overall silhouette, expressive eyes, strong line art and a restrained teal/cream palette. Hair color drifted from navy, the requested jacket is not clear, and the elaborate circular ornament competes with the face. The book-hand contact and fine details merit improvement. This is an initial research baseline, not a curated best-image selection.

## Detail Tweaker XL — strength 0.5

![Same portrait using Detail Tweaker XL](portrait-detail-xl-05.png)

Same prompt, seed, resolution and sampling settings. The rank-16 adapter maps 986 targets; 980 are active and six unused CLIP-L final-layer targets are intentionally skipped. An initial render failed because the unused layer contains NaNs in WAI v17. The corrected native render completed in 65.009 s, with sampled Metal peak 3,132,686,336 B and process lifetime peak physical footprint 9,194,187,624 B (includes the CPU-side weight overlay). This is a historical run before the file-backed overlay optimization below.

Visual review: the adapter changes hair contours, eye expression, book placement, and clothing folds. The hand/book contact looks more coherent in this example, but the overall illustration remains flat and the desired jacket/color details are incomplete. One seed cannot establish improved quality. See the [roadmap](../docs/ROADMAP.md#initial-integration-and-real-adapter-preflight-2026-12-10) for source and SHA256. No weights or private references are distributed here.

## Rainy evening — Illustrious-specific detail adapter

Same WAI v17 checkpoint, seed 391803, 1024×1280, DPM++ 2M Karras, 20 steps, CFG 5. [Prompt](../examples/gallery-rain.json).

| Baseline | Stable Yogi Detail Tweaker Illustrious V3 (0.5) |
|---|---|
| ![Baseline](rain-baseline.png) | ![Detail](rain-detail-illustrious-05.png) |
| 69.15 s / 3.04 GiB | 64.54 s / 3.16 GiB (file-backed overlay) |

The new overlay reproduces the prior adapter PNG **and latent byte-for-byte**. Old in-memory overlay: 69.65 s / 8.60 GiB. The detail adapter adds highlights and folds and gives a more coherent grip, but the requested ivory coat stays teal and the face remains relatively simple. Timing is a single run per configuration, not a general throughput claim.

## Winter letter — two actual LoRAs, independent effects

WAI v17, 768×1024, DPM++ 2M Karras, 16 steps, CFG 5, seed 528119. [Prompt](../examples/gallery-winter.json) / [ComfyUI workflow](../comfyui_illustrious_metal/workflows/generate-loras.json). All images use identical settings except adapter choices.

| Baseline | Smooth Detailer Booster v3 (0.5) |
|---|---|
| ![Baseline](winter-baseline.png) | ![Smooth detail](winter-smooth.png) |
| 25.72 s / 1.86 GiB | 29.05 s / 1.98 GiB |
| FaceLightUp v2.0 (0.5) | Both (0.5 each) |
| ![Face lighting](winter-light.png) | ![Combined](winter-combined.png) |
| 29.71 s / 1.98 GiB | 39.80 s / 2.08 GiB |

Visual review: Smooth Booster adds hair reflections, eye detail, fabric shading and volume. FaceLightUp lifts facial shadows with relatively little compositional change. Combining them gives stronger iris and hair highlights, but may be too glossy. All four images overemphasize large decorative snowflakes instead of the intended quiet negative space. These are comparison images, not four independently curated showcase images. A [shorter revised prompt](../examples/gallery-winter-refined.json) avoided oversized snowflakes but caused red color bleed on the cheek; even a local masked correction did not cleanly remove it. Both outputs were excluded from this gallery.

## Real ComfyUI comparison: two LoRAs

Native Metal node (left) versus standard ComfyUI/PyTorch MPS KSampler (right). WAI v17, 768×1024, DPM++ 2M Karras, 12 steps, CFG 5, seed 391803, Smooth Booster + FaceLightUp, both 0.5, [rain prompt](../examples/gallery-rain.json).

| Rust/Metal | ComfyUI/MPS |
|---|---|
| ![Native ComfyUI](rain-comfy-native.png) | ![Standard ComfyUI](rain-comfy-standard.png) |
| 31.79 s (graph) | 31.57 s (graph) |

Both actual graphs succeeded on ComfyUI 0.37.0. The same numeric seed does not produce the same noise across engines; sampler schedule implementations can differ. Both have plausible faces, lighting and fabric; the native output follows the turned pose more closely, while the standard output shows more front-facing garment detail. This is a visual workflow comparison, not a controlled pixel-parity benchmark or a speed win.

### Adapter sources

- [Detail Tweaker XL, v1.0](https://civitai.com/models/122359?modelVersionId=135867) / [pinned mirror](https://huggingface.co/LarryAIDraw/add-detail-xl/tree/2f6f1f54189cf71abd1870c6ed8ee35903446218); SHA256 `0d9bd1b873a7863e128b4672e3e245838858f71469a3cec58123c16c06f83bd7`.
- [Stable Yogi Detail Tweaker Illustrious V3](https://huggingface.co/Stableyogi/Detail-Tweaker-Illustrious/tree/3e919f2041213255240ea3e46e58aca7a8e82da7); SHA256 `c2e47b1adf8e197abe60965ea7dd328ed24a6033defaf94ee3ccf41125a747cd`.
- [Smooth Detailer Booster v3 (Illustrious)](https://civitai.com/models/1145743?modelVersionId=1784760) / [pinned mirror](https://huggingface.co/LyliaEngine/Smooth_Booster_v3/tree/35fb6aff5b6ccd9473b5b770032e4c53ca151078); SHA256 `3f0101389f85a995bb5672d5b364c32d9f1c96eeb5083fc511c5ccc762f41966` matches the original version API. No trigger words required by the version metadata.
- [FaceLightUp XL v2.0 (Illustrious)](https://huggingface.co/JujoHotaru/lora/blob/9e51c3d49a291408c00f15a04d903948b819cc4d/sdxl/facelightup/README.md); SHA256 `dbf5519e6029612bac7f7c5e5d26c7bb0a91926b3babab859fd31a4c409f71cf`. Consult the source for usage and terms.

Model and adapter terms remain separate from this engine's MIT license. No third-party weights are included. All memory figures here are process lifetime peak physical footprint (GiB), not Metal allocation or total host usage.
