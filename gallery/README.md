# Gallery and compatibility experiments

## First portrait: baseline (no LoRA)

![Original portrait with a book, teal hair and circular background](portrait-baseline.png)

WAI v17 FP16, M1 Max 32 GiB, 1024×1280, DPM++ 2M Karras, 12 steps, CFG 6, seed 607312, stream preset and the VAE flags in the root README. [Exact prompt](../examples/gallery-portrait.json). Total 39.494 s; sampled Metal peak allocation 3,132,686,336 B; process lifetime peak physical footprint 3,191,870,960 B. Single run, not a comparative benchmark.

Visual review: coherent overall silhouette, expressive eyes, strong line art and a restrained teal/cream palette. Hair color drifted from navy, the requested jacket is not clear, and the elaborate circular ornament competes with the face. The book-hand contact and fine details merit improvement. This is an initial research baseline, not a curated best-image selection.

## Detail Tweaker XL — open compatibility issue

The actual rank-16 adapter passes structural preflight against WAI v17 (986 targets, 2958 tensors), but rendering at strength 0.5 stopped before diffusion with `nonfinite merged weight`. No generated LoRA image is available yet. See the [roadmap](../docs/ROADMAP.md#initial-integration-and-real-adapter-preflight-2026-12-10) for source and SHA256. Do not treat preflight as supported generation. No weights or private references are distributed here.
