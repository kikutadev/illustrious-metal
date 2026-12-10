# Gallery and compatibility experiments

## First portrait: baseline (no LoRA)

![Original portrait with a book, teal hair and circular background](portrait-baseline.png)

WAI v17 FP16, M1 Max 32 GiB, 1024×1280, DPM++ 2M Karras, 12 steps, CFG 6, seed 607312, stream preset and the VAE flags in the root README. [Exact prompt](../examples/gallery-portrait.json). Total 39.494 s; sampled Metal peak allocation 3,132,686,336 B; process lifetime peak physical footprint 3,191,870,960 B. Single run, not a comparative benchmark.

Visual review: coherent overall silhouette, expressive eyes, strong line art and a restrained teal/cream palette. Hair color drifted from navy, the requested jacket is not clear, and the elaborate circular ornament competes with the face. The book-hand contact and fine details merit improvement. This is an initial research baseline, not a curated best-image selection.

## Detail Tweaker XL — strength 0.5

![Same portrait using Detail Tweaker XL](portrait-detail-xl-05.png)

Same prompt, seed, resolution and sampling settings. The rank-16 adapter maps 986 targets; 980 are active and six unused CLIP-L final-layer targets are intentionally skipped. An initial render failed because the unused layer contains NaNs in WAI v17. The corrected native render completed in 65.009 s, with sampled Metal peak 3,132,686,336 B and process lifetime peak physical footprint 9,194,187,624 B (includes the CPU-side weight overlay). Reducing overlay memory and preparation latency is an outstanding engineering goal.

Visual review: the adapter changes hair contours, eye expression, book placement, and clothing folds. The hand/book contact looks more coherent in this example, but the overall illustration remains flat and the desired jacket/color details are incomplete. One seed cannot establish improved quality. See the [roadmap](../docs/ROADMAP.md#initial-integration-and-real-adapter-preflight-2026-12-10) for source and SHA256. No weights or private references are distributed here.
