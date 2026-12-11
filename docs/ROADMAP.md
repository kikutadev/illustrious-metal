# Roadmap / release gates

Goal: create beautiful high-resolution character illustrations with the fastest practical native Apple Silicon workflow. Keep the character central. Optimize quality-preserving latency first, then memory; test approximations separately. Do not trade away the ability to control image composition and details. No MLX dependency in native inference.

## ComfyUI integration and real-art validation

Goal: Mac users can generate through a normal ComfyUI workflow with the native engine, use checkpoint and popular SDXL/Illustrious LoRAs from ComfyUI's model folders, and connect the generated IMAGE to standard preview/save/postprocessing nodes. Preserve the standalone Rust/Metal engine and its low-memory path.

- First deliver a custom generation node and chainable LoRA configuration nodes using the existing CLI, an importable workflow, installation instructions and actual ComfyUI execution validation. Be explicit that this is not a drop-in MODEL/CLIP/KSampler backend; investigate that deeper integration after the first working workflow.
- Test real, widely used compatible LoRAs (style, detail, lighting; separately test unsupported formats), scales 0/0.5/1 and combinations; compare with standard ComfyUI on matching inputs. Record source/version, license, trigger words, adapter hash, settings, timings and visual results.
- Publish original artwork only after the owner has explicitly marked that exact image Like in Stock. AI scores, technical success and absence of a rejection are not approval. Keep all other candidates local. Study highly rated references privately and translate observations into original adult-character compositions. Include no private ratings, reference identities or internal paths.
- Continue exact-output Metal optimization and compare with stock MLX, ComfyUI/MPS and other available native Metal engines. Use identical checkpoint, initial noise, sampler/sigmas and resolution where supported; assess visual quality separately from pixel parity and benchmark speed/memory independently. Test approximations only with multi-scene review.

## Current pass: production conditioning and adapter interoperability

Implement external ControlNet residual injection at the SDXL block boundaries without loading a PyTorch U-Net; validate zero control against native baseline and real ControlNet against ComfyUI. Investigate alternate LoRA formats, actual full-step artwork and regional conditioning, and exact host/GPU data movement reductions. Use Stock feedback and existing prompt design records, keep all new images private unless their exact originals are owner-liked. Distinguish numerical parity, workflow success and artwork quality.

## SDXL control residuals and adapter names — 2026-12-11

- The native predictor accepts validated optional input/middle/output residuals (19 SDXL positions). Fused half-skip concatenation incorporates output residuals; the Python bridge maps ComfyUI pop order, preserves control lists, and handles batch slices and singleton broadcasting. Reject unsupported ControlLoRA construction for native zero-parameter checkpoints. Direct pipe reads/writes avoid redundant tensor byte copies.
- Actual ComfyUI 0.37.0 / M1 Max / WAI v17, 512×768, 12 DPM++ 2M Karras, CFG 5, seed 391803. [Canny Small](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0-small) FP16 SHA256 fde4888a5f0a5648118991cc50e0ac4d60a2356dbaddf5e0649dd69c1119a2f9 and [Canny T2I](https://huggingface.co/TencentARC/t2i-adapter-canny-sdxl-1.0) FP16 SHA256 e3db0d9cb3dd54c116a429a1de067d952780047944dd7dba8be032dd2e737f81 both produce distinct images at strength 0.8; zero-strength graphs match baseline RGB exactly. Initial T2I residual-list length failure fixed by allowing only unused leading None entries.
- Combined Canny 0.7 until 65%, T2I 0.35 until 80%, FaceLightUp model 0.35 / CLIP 0: both native and stock MPS graphs complete. RGB MAE 3.082/255, PSNR 30.36 dB. Seated pose and composition close; no claim of exact stock parity or whole-system speedup. Control network evaluation is ComfyUI/MPS, not native Metal.
- Added standard Canny workflow UI/API templates; validated 14 links against API inputs. Equivalent graph executed on real ComfyUI; browser import of this template not yet verified.
- Native folding accepts dotted unet/text_encoder/text_encoder_2/diffusion_model names, optional base_model.model prefixes, lora_A/B.weight and lora_A/B.default.weight. External adapter_config.json not read, absent alpha defaults to rank. Real BSS v3 and S1 Lighting tensors (1332 targets combined) renamed without altering values; 512×768 two-step latent-only original Kohya vs converted names: identical SHA256 ac7ce4a9fdbb05ad42c06f0f5a25bea9b527591e442acee88c7578a13555d689. This is a format-equivalence test, not a new third-party PEFT model. The native checkpoint CLIP bridge also normalizes dotted text keys; ordinary Kohya compatibility retained.
- [S1 Dramatic Lighting Illustrious V2](https://civitai.com/models/661736?modelVersionId=2209882), 26000 downloads / 3062 thumbs-up at retrieval. [Pinned mirror](https://huggingface.co/LyliaEngine/S1_Dramatic_Lighting_Illustrious_V2/tree/0f83957828f66811e29947e4e9eaf8409223a467), SHA256 492896be0a480ac1a1f937a7ed6841e9e010bf8d317b142b48a33d83a031249c, 986 rank-32 targets (722 U-Net,72 CLIP-L,192 CLIP-G). Same seed 72119, 1024×1280, 24 steps, CFG 5, trigger s1_dram, baseline 65.25 s and model 0.35/CLIP 0.1 67.51 s. Clear lighting change, hard face shadow and unintended reflection/smoke artifacts; no validated art-quality improvement. WatercolorStyle download returned HTTP 401; not qualified.
- Previous sibling-engine artwork comparisons informed the new upward-gaze design and composition-control priority. No new matched Anima/P-Image generation in this pass. All new artwork and ratings remain private.

## Advanced samplers, small regions and exact conditioning reuse — 2026-12-11

- Real ComfyUI 0.37.0, M1 Max, WAI v17, Smooth Booster v4 at model 0.4/CLIP 0.15, 512×768, six DPM++ 2M Karras steps: KSamplerAdvanced full range and SamplerCustomAdvanced (BasicScheduler, KSamplerSelect, RandomNoise, CFGGuider) match standard KSampler RGB bytes exactly. Two-stage KSamplerAdvanced with leftover noise completes; its result differs as expected from restarting multistep solver history. LoraLoaderModelOnly with separate CLIP application matches the native LoRA chain. Batch size two with VAEDecodeTiled produces two distinct images. These short-step outputs were functional QA, not artwork-quality passes.
- Official Illustrious XL 2.0 original FP16 U-Net / BF16 VAE checkpoint, Detail Tweaker IL v3 0.5 model / 0.2 CLIP, 512×768, six Euler Normal steps: ordinary and native LoRA loader outputs match all RGB pixels. Both runs completed. No converted VAE required for ComfyUI.
- Native predictor now accepts latent dimensions 8–256 divisible by four (64–2048 image pixels, multiples of 32). Actual ComfyUI ConditioningSetArea + ConditioningCombine with 128×192 and 64×96 pixel areas on 512×768, BSS Detail Enhancer v3 0.5 model, four steps, completes and changes RGB output. Visual review: the four-step baseline and both region outputs are poor, and intended flowers did not resolve. Functional support only, not proof of useful regional composition; arbitrary 8-pixel region extents remain unsupported.
- Added UI/API examples for two-stage advanced sampling and regional conditioning; all UI/API link endpoints agree. Actual frontend import not yet tested. The reproducible QA runner now waits for real completion or server failure instead of an arbitrary 600-second wall timeout.
- Exact native context upload and ADM projection reuse bounded by existing context slots. ADM changes independently of text and compares every float bit before reuse; slot eviction invalidates both entries. ABBA against d9c343f, 10 requests per process, synthetic 320×384, contexts 77/154 tokens with batch 1/2, changing ADM and eviction. All 40 responses byte-identical, five ADM hits per new trial. Baseline 6.485/6.465 s, candidate 6.510/6.471 s: no measurable speed gain. Direct weight reads 46,586,675,200 → 46,534,246,400 B, 6280 → 6270 reads; sampled Metal peaks 577/590 MB vs 558/557 MB. Reduced redundant work; do not advertise a speedup. Reproduce with `scripts/check-predictor-cache.py CHECKPOINT --baseline-binary OLD_BINARY`. Standalone renderer unchanged.
- [BSS Detail Enhancer Slider v3](https://civitai.com/models/1850267?modelVersionId=2181616), 7207 downloads, 594 thumbs-up at retrieval; SHA256 55bbaae26de484170528fc5efd292f464e5f98aeac5867ca8cd3fe3049d277a6. 346 U-Net-only targets, rank 8, 17,430,004 B. 1024×1280, 24-step WAI v17 actual native render at 0.5 model / 0 CLIP, compared with base at identical seed/settings. Valid output; the adapter did not improve the observed composition and hand detail. Detail Enhancer IL v2 download returned HTTP 401, not validated. No new art published.

- Sibling-engine quality study: new WAI v17 and Anima Base renders at the same prompt, negative prompt, seed and 864×1152 dimensions, using their respective standard samplers. WAI rendered richer cloth detail but unwanted hard face shadows and ornaments; Anima followed hand placement better but had flatter shading and weaker proportions. This compares model/workflow output, not kernel fidelity or speed. P-Image BF16 rerun was unavailable because required local model components are missing. Private artwork and evaluations remain in the artwork library.

## Standard LoRA Loader, editing graphs, and direct overlay writes — 2026-12-11

- Standard ComfyUI LoRA Loader now works with Illustrious Metal Checkpoint. Native MODEL has zero PyTorch U-Net parameters; a narrowly scoped key-discovery extension supplies its checkpoint weight names to ComfyUI without dummy tensors. Ordinary LoRA patches are validated and stored per clone, then serialized into temporary adapters for the native predictor. CLIP remains standard ComfyUI. Unsupported loaded U-Net patch types, offsets, DoRA, mid/reshape and base-strength changes raise errors. As in upstream ComfyUI, unmapped source keys may still produce loader warnings; use the strict native LoRA node when verifying a new format. No ControlNet/IP-Adapter or arbitrary model patch support.
- Actual ComfyUI 0.37.0 / M1 Max / WAI v17 / Detail Tweaker XL and Fine Anime Screencap V3, both model 0.5 and CLIP 0.25, 512×768 / six DPM++ 2M Karras steps / CFG 5 / seed 391803. Initial ordinary loader failed pixel comparison because all original Kohya U-Net keys were absent; corrected key discovery. Repeated native vs standard LoRA chain: all RGB pixels exact, graph times 19.05/18.12 s. Standard LoadImage → VAEEncode → KSampler (denoise 0.6) and LoadImageMask → SetLatentNoiseMask → KSampler both completed, 16.14/15.48 s, distinct outputs. Standard latent mask is not a pixel-exact outside-mask compositor. API execution verified; UI template connections validated, not frontend import.
- Actual ComfyUI CPU mapping check of eight local adapters: Detail Tweaker XL 722/722; Micro Details v6 722/722; Fine Anime Screencap IL v2 788/788 and v3 788/788; Detail Tweaker IL v3 722/722; FaceLightUp v2 788/788; Fine Anime Screencap XL 722/722; Smooth Booster v3 788/788. Shape validation and zero U-Net parameters checked; not eight new end-to-end renders.
- Added native predictor completion diagnostics to ComfyUI log (context cache, Metal allocation, weight I/O and overlay). Real 6-step two-LoRA native and standard paths both reported 701349888 B sampled Metal peak, 5117132800 B file overlay, 5 context hits/1 miss. These are native child metrics, not full ComfyUI peak RAM.
- [Smooth Detailer Booster v4](https://civitai.com/models/1145743?modelVersionId=2196453), 27841 downloads and 3280 thumbs-up in API at retrieval; [pinned mirror](https://huggingface.co/Sleo009/loraillus/tree/a365ca5e6150e20f9c56cfc4d1d981bc71a84202), SHA256 f2d92363839d5f5f53f738d5bb6059c097c62f253be96272aa32c75d80c089f8. 1052 targets (788 U-Net, 72 CLIP-L, 192 CLIP-G), rank 32. Full native WAI v17 render 1024×1280, 24 steps, model 0.4 / CLIP 0.15, 77.35 s. Art remains local unless approved. The gallery includes only a previously owner-liked base-checkpoint original, not a claimed LoRA example.
- Inspired by the sibling P-Image weight-preparation work, write the synchronized merged shared Metal weight bytes directly to the overlay file, avoiding a full per-target CPU Vec copy. Real WAI v17 / Smooth Booster v4 at 0.4/0.15 / 512×768 / two steps / latent-only, baseline vs candidate: 8.174 vs 7.163 s wall (-12.4%), lifetime physical footprint 858593304 vs 734877624 B (-14.4%), same 6531137536 B overlay and exact final latent SHA256 169e93b8bae1b5ac6f7cb1bb7a62a1ba27fb218be071f80e5c81f838ca37b2d5. One sequential pair, not a controlled full-image speedup. GPU merge regressions passed.
- Retain original artifact comparison with our Anima/P-Image engines: illustration-plane vs figurine-like shading, facial expression and framing differ even under same prompt. This informs artwork design, not a claim that their kernels are incorrect. No new matched sibling-engine render in this pass.

## Predictor residency and iterative exact-output qualification — 2026-12-11

P-Image-OSS Metal residency principle applied to the SDXL predictor: retain bounded prepared weights, reuse two exact contexts, and tune direct reads. Added opt-in `resident_mib` on Illustrious Metal Checkpoint (0 = existing streaming behavior, 0–8192 MiB; nonzero uses two context slots and two read threads). Read FP32 input directly into initialized float storage, preserving wire bits; validate parsed predictor option names rather than scanning raw argv.

Actual M1 Max, WAI v17, synthetic 320×384 latent requests (6 per process, alternating 77/154 context tokens). Each cycle measures the current baseline, candidate and repeated baseline, then updates the selected configuration only when exact and timing criteria are met. 30 processes / 180 predictions; all corresponding response hashes match. Timing is sum of six predictor requests, not complete generation. Peak is sampled Metal allocation, not system memory.

| Cycle | Baseline before / after (s) | Candidate (s) | Peak Metal (GiB) | Selection |
|---|---:|---:|---:|---|
| direct-wire-read | 4.626 / 4.055 | 4.060 | 0.440 | retain |
| two-context-slots | 4.017 / 4.058 | 3.699 | 0.478 | retain |
| resident-512 | 3.662 / 3.705 | 3.550 | 0.979 | retain |
| resident-1536 | 3.503 / 3.518 | 3.150 | 1.920 | retain |
| resident-3072 | 3.109 / 3.121 | 2.568 | 3.375 | retain |
| resident-6144 | 2.546 / 2.561 | 1.943 | 5.053 | retain |
| parallel-read2 | 1.938 / 1.929 | 1.821 | 5.053 | retain |
| parallel-read4 | 1.845 / 1.823 | 1.811 | 5.053 | reject |
| prefetch128 | 1.823 / 1.818 | 1.820 | 5.053 | reject |
| prefetch512 | 1.819 / 1.819 | 1.823 | 5.053 | reject |

The direct-wire change was retained for exactness and reduced allocation even though its timing did not beat both adjacent runs. Selection: 6144 MiB requested budget (approximately 4.87 GiB cached prepared weights), two contexts, two read threads. Last selected result 1.821 s vs initial mean 4.341 s; not a controlled full-image speedup. Four read threads and prefetch 128/512 MiB did not meet the acceptance threshold. Reproduce with `scripts/iterate-predictor.py CHECKPOINT PREVIOUS_BINARY OUTPUT_JSON` (previous binary built from bd3986f).

Actual ComfyUI 0.37.0 WAI v17, Fine Anime Screencap Illustrious V3 model 0.5 / CLIP 0, 1024×1280, 24 DPM++ 2M Karras steps, CFG 5, seed 4257: streaming 71.12 s vs resident 69.15 s, all RGB pixels identical. Only one pair, setup/cache state and host load may differ; high-resolution gain is modest and no complete-system memory peak was measured. Keep streaming default. Reproduce with `scripts/check-comfyui.py COMFY CHECKPOINT ADAPTER --mps --native-checkpoint --compare-resident --resident-mib 6144 --native-only` plus resolution, steps, seed and profile.

New adapter: [Fine Anime Screencap Illustrious V3](https://civitai.com/models/345962?modelVersionId=2553688) (25,328 version downloads in Civitai API at retrieval), pinned [mirror](https://huggingface.co/highscoregames12018/lora-collection/tree/9615f54c45f22e2a8bbc0ec51d2aca66298cf2ef), exact upstream SHA256 `98f877ac296f6fbea8ee9d8098d7d2b5f5b4066a47ebec768917d8277490ef86`. 3156 tensors, 1052 targets (788 U-Net, 72 CLIP-L, 192 CLIP-G), rank 8–16; actual full-resolution graph success at model 0.5 / CLIP 0 and model 0.2 / CLIP 0.15 (second 1024×1280, 24-step graph completed in 86.57 s with a different prompt). Add Micro Details v7 source returned HTTP 401; not claimed compatible. New artwork stays private until explicit owner Like.

Reviewed our existing Anima Metal and P-Image Metal outputs with the same prompt, resolution and seed as a WAI output. Differences in face proportions, illustration vs figurine rendering, and composition are model/prompt/precision/sampler effects, not evidence of an implementation defect. Anima progressive high-resolution research supports testing composition before refinement, but its RoPE mechanism is not an SDXL optimization. No public private scores or artworks.

## Unified LoRA loading, cache reuse, and reviewed gallery — 2026-12-11

- The native checkpoint loader applies the same LoRA chain to native U-Net and standard ComfyUI CLIP, with independent strengths. New two-LoRA KSampler workflow and API graph. Actual ComfyUI 0.37.0, WAI v17, 512×768, six steps, CFG 5, seed 391803: DPM++ 2M/Karras with Detail Tweaker XL 0.5/0.25 produced exactly the same pixels as the preceding split-loader graph. Metal/stock MPS PSNR 24.30 dB, MAE 6.204/255; graph wall times 10.46/10.44 s. Detail Tweaker XL and Fine Anime Screencap Illustrious V2, model strength 0.5 each, CLIP strength 0.25 each (the style adapter contains no CLIP tensors), Euler/Normal: both graphs completed; PSNR 31.717 dB, MAE 2.090/255; wall times 19.07/12.11 s. Times are separate graph runs, not isolated GPU timings. Neither comparison image is a gallery illustration.
- Added opt-in two-slot exact-context LRU to the predictor (default remains one slot). This adapts the reuse/residency principle from the sibling P-Image engine, not its DiT kernels. Deterministic alternating context test with mixed batch size and 77/154 tokens, 384×512, ABBA order, 10 requests per process: all 40 responses byte-identical. One-slot times 7.693 and 13.176 s, two-slot 7.264 and 7.240 s; hits 0 vs 4 per sequence. Sampled Metal peak 545357824/536477696 vs 559398912/564641792 bytes. Variable host load, synthetic conditioning, no broad throughput claim. Two slots remain optional because residency costs memory.
- New adapter Add Micro Details Illustrious v6: 986 mapped targets (722 U-Net, 72 CLIP-L, 192 CLIP-G), rank 32, actual 1024×1280 24-step WAI v17 render with model 0.5 and CLIP 0.25 completed in 70.41 s. Adapter provenance: [Civitai v6](https://civitai.com/models/1377820?modelVersionId=2832991), SHA256 ce12af9c5e510a745618f76f1197c5776cd283e5dddd707fc0371afd940b4454. Reviewed originals also include Fine Anime Screencap XL Illustrious V2 (896×1152, 24 steps, model 0.35/CLIP 0, 63.66 s). Both illustrations were withdrawn because owner Like was absent.
- Anima/P-Image composition and material studies inform original prompt design; the render revision changes prompt, resolution and adapter together, so it is not a causal quality benchmark between engines.

## Native-only checkpoint loading — 2026-12-11

- Added Illustrious Metal Checkpoint, returning standard MODEL/CLIP/VAE. Native diffusion weights are represented only by meta tensor shapes during ComfyUI detection, not by materialized PyTorch tensors. Reject non-FP16, non-SDXL EPS, quantized and non-original checkpoint layouts. CPU checks using WAI v17 and Illustrious XL v2.0 (FP16 VAE variant) both found zero diffusion parameters and 40,000 bytes of remaining model buffers. Normal CLIP/VAE load succeeds.
- A metadata-only MODEL otherwise risks silently ignoring standard model LoRA patches: reject nonzero model patch strength, confirm standard LoRA CLIP-only application maps 264 Detail Tweaker XL targets on both checkpoints. Reject other model wrappers and injected/additional models. Standard CLIP-only LoRA loader can emit unused U-Net warnings; use native LoRA nodes for U-Net.
- Native predictor now skips the unused BF16 VAE conversion/overlay; the standalone renderer still performs it as before. This is a component-scope optimization inspired by the sibling engines' separation of diffusion and decode memory, not a DiT kernel port.
- Actual ComfyUI 0.37.0 M1 Max / WAI v17 / Detail Tweaker XL model 0.5, CLIP 0.25 / 512×768 / six DPM++ 2M Karras steps / CFG 5 / seed 391803: native checkpoint and previous native MODEL wrapper produced pixel-identical RGB output; stock MPS reference also matched its previous pixels. ComfyUI reports 0.00 MB loaded for the new MODEL versus 4897.05 MB for the ordinary U-Net. New graph 25.67 s versus previous wrapper 23.71 s across separate sessions; do not infer speed or whole-machine peak memory savings. The new API and UI workflow wiring are checked; frontend import not tested.
- Detail Tweaker Illustrious V3 was also exercised in a standalone WAI v17 768×1152, 20-step image render (model 0.5 / CLIP 0.25, 43.85 s). Private original reviewed and retained locally only. No new public artwork.
- The sibling P-Image Q4 fusion/residency experiments remain architecture-specific; Anima's high-resolution position control is not directly transferable to SDXL. No new kernel performance qualification in this pass. Remaining: additional sampler paths, end-to-end memory profiling, broader adapter coverage and repeated targeted GPU optimization loops.

## Experimental standard KSampler and exact-output tuning — 2026-12-11

Implemented a persistent stdio native U-Net predictor and experimental MODEL wrapper for standard ComfyUI KSampler. Accept normalized FP32 NHWC latent, context and fully embedded SDXL ADM; reuse one native session per sample, validate finite tensors and dimensions, bound cross-attention KV cache to the current context and close the child on completion/interruption. Real ComfyUI 0.37.0 WAI v17 / Detail Tweaker XL 0.5 model, 0.25 upstream CLIP, 512×768 / 6 steps / DPM++ 2M Karras / CFG 5 / seed 391803: standard KSampler on native MODEL and stock MODEL both produced images, RGB MAE 6.204/255, PSNR 24.30 dB. Similar composition, neither image suitable for publication. Native graph 23.71 s and stock graph 10.59 s in successive submissions with different cache/setup states; no controlled speed comparison. Stock U-Net still loaded (reported 4897 MB), so no memory-saving claim. Next: avoid redundant stock weight loading and qualify more samplers/LoRAs. UI workflow structure supplied; actual frontend import not verified.

Ten isolated GPU settings screened on WAI v17, 768×1152, 3 steps, CFG 5, seed 42, DPM++ 2M Karras, direct reads, latent-only; 11 interleaved baseline runs, all baseline hashes identical (17c91a353a4e7e06c6c89fe6b36ff86094fa7bfea7006c557fae81dbd7aa39d3). Times are diffusion seconds, candidate vs mean of adjacent baselines:

| Candidate | Baseline | Candidate | Exact latent |
|---|---:|---:|---|
| FFN tile 3 | 5.083 | 5.004 | yes |
| FFN down tile 5 | 5.029 | 5.027 | yes |
| Attention j-major | 5.017 | 5.039 | yes |
| Exact cross96 | 4.974 | 4.943 | yes |
| Prefetch 256 MiB | 4.948 | 4.937 | yes |
| Four read threads | 4.945 | 4.948 | yes |
| Attention K64 | 4.939 | 5.009 | no |
| Arena 256 MiB | 4.948 | 5.044 | yes |
| GPU sampler | 4.955 | 4.903 | yes |
| Winograd tile4 | 4.957 | 4.966 | no |

No compelling speed gain; retain baseline. Arena candidate lowered sampled Metal peak 1.035→0.997 GB but increased lifetime footprint from roughly 1.045→1.097 GB. Winograd tile4 also increased sampled Metal peak to 1.351 GB. These are short existing-kernel setting screens, not ten novel kernel implementations. Reproduce with `scripts/benchmark-metal.py CHECKPOINT examples/gallery-rain.json OUTPUT --screen --width 768 --height 1152 --steps 3 --cfg 5 --seed 42`. Longer qualification and targeted new kernels remain. Private original-image evaluations saved separately; no public artwork.

## Sibling Metal engines and standard SDXL conditioning — 2026-12-11

- Read the in-house Anima Metal 4K research and P-Image-OSS Metal research-history. P-Image's shared FP32 staging + identity-rescale skip had exact matched DiT-layer evidence, but SDXL already has a different vector attention implementation. Tested the identity rescale skip alone in flash_vec32_out with matched WAI v17 / DPM++ 2M Karras / 3 steps / latent-only / seed 42, two ABBA pairs. At 512×768 the modified kernel was not selected (not a valid candidate speed test). At 768×1152 the kernel executed 30 times per run; baseline diffusion 6.287 / 5.234 s, skip 16.016 / 5.180 s; GPU duration for that kernel 0.298 / 0.169 vs 0.500 / 0.167 s. All four latent hashes identical. Load varied and no stable speed gain; removed the candidate. Do not extrapolate the P-Image DiT result to SDXL. P-Image's Q4 affine packing and Anima's DiT RoPE position scaling require separate architectures; neither is directly an SDXL U-Net optimization.
- Added Illustrious Metal Conditioned Sample: standard SDXL CONDITIONING inputs, external FP32 context and pooled data, explicit common ADM dimensions, standard LATENT output, no native CLIP or intermediate VAE. Reject unsupported conditioning metadata and native CLIP LoRA scales other than zero. For different positive/negative token counts, use separate UNet evaluations. No standard MODEL patches imported.
- Exact native text-conditioning export/reimport test at 512×768, three steps: final latent SHA256 14bb0cc1762a2338f7fa77f3df1959ddb0941d2f9cf420fb61b3197dc5ed9f9d identical, native text time 0.493 s vs zero for the external-conditioning render (upstream encoding cost not included). Changed ADM size changes latent. Unequal 77/154 token branches completed. Initial diagnostic invocation rejected render-only preset; corrected with the same explicit kernel flags.
- Real ComfyUI 0.37.0 shared standard CLIPTextEncodeSDXL, NOISE, SIGMAS and VAE Decode, WAI v17, Detail Tweaker XL model 0.5 / CLIP 0.25, 768×1152, 16 DPM++ 2M Karras steps, CFG 5: native vs MPS RGB MAE 1.107/255, PSNR 38.46 dB, close visual result. Native CLIP scale zero; upstream Comfy CLIP receives the adapter. No claim of speed or visual superiority. Real API graph execution and template structure checked, frontend import not tested.
- Reviewed private existing sibling-engine outputs and independently evaluated newly generated samples in the local artwork library. Model-specific style and prompt interpretation are not evidence of engine numerical quality. Anima's progressive composition-first strategy motivated an SDXL experiment: 896×1152 base / 20 steps, then bicubic latent expansion to 1152×1472 and the last eight Karras steps (53.19 + 45.88 s), versus direct 1152×1472 / 20 steps (101.37 s). Both completed and retained coherent anatomy; the staged version preserved the original pose and existing flaws, while direct generation changed the pose and was visually preferred in this one scene. Peak sampled Metal allocation for final passes was 4.032 GB in both. Different sampling trajectories and counts, variable host load; no equal-output speed or universal quality claim. This does not implement Anima's spectral RoPE. All prior gallery artwork remains withdrawn; no private images, scores, prompts or identities are published.

## Independent adapter strengths and latent-only sampling — 2026-12-11

- Independent U-Net / CLIP-L+G adapter scales implemented in native CLI, library and ComfyUI node. Real Detail Tweaker XL on WAI v17, 256×256, two DPM++ 2M Karras steps, seed 42, CFG 5: no adapter and model/CLIP 0/0 produced byte-identical PNG and latent; legacy 0.5 and explicit 0.5/0.5 were also byte-identical. Model-only 0.5/0 and CLIP-only 0/0.5 each changed the output. Overlay sizes: both 5,829,492,736 B, model-only 4,415,488,000 B, CLIP-only 1,414,004,736 B, zero 0 B. These are different output conditions, not equivalent-output speedups.
- Real ComfyUI 0.37.0 shared NOISE/SIGMAS graph, WAI v17, Detail Tweaker XL at model 0.5 and CLIP 0.25, 768×1152 / 16 steps / CFG 5: native vs standard VAE decode of same latent RGB MAE 0.774/255, PSNR 47.43 dB; native vs standard MPS sampler MAE 4.179/255, PSNR 27.33 dB. Close composition and detail; no general quality advantage established.
- Added Illustrious Metal Latent node and CLI --latent-only to skip the unnecessary VAE decode/PNG when the next graph stage takes a LATENT. WAI v17, M1 Max, 1024×1536, 8 DPM++ 2M Karras steps, CFG 5, seed 42, stream/direct reads, fused VAE options: decoded vs latent-only final latent SHA256 identical (b29a4adda3c4d9cb5b4c7e8bdfaf7f60a5d85d1d92df35bf19f3f6bd8ac15085). One sequential pair: 27.38 vs 24.96 s total, sampled Metal peak 3,745,185,792 vs 1,254,113,280 B, physical footprint peak 3,892,893,120 vs 1,358,468,568 B. No approximation and no PNG written in latent-only mode. This is a first-pass measurement, not a full final-image memory claim.
- Real latent-only → standard LatentUpscale → partial SIGMAS → native Sample → SaveImage graph with Fine Anime Screencap IL V2 at 0.5/0.5, 512×768 / 8 steps then 768×1152 / 4 steps, succeeded. The short-pass artwork had overexposed highlights and eye-detail artifacts and was rejected for publication. Added a structurally checked UI workflow and matching API template; the frontend import interaction itself was not tested.
- Private artwork studies compared different lighting, compositions and fabric treatments, with iterative revisions and independent original-image review. No new public artwork or reference identities. Rust 49 tests and Python 11 tests passed.
- Remaining: full MODEL/CLIP/KSampler integration, explicit conditioning interoperability, ControlNet/IP-Adapter, more matched scenes and high-resolution repeat benchmarks. Keep the unmodified output path available; the new node saves the intermediate decode only, and final image generation still needs a VAE.

## Next integration acceptance

Keep examples private until independently reviewed and approved. Prioritize standard ComfyUI empty LATENT, NOISE, SIGMAS and LATENT output interoperability, with explicit SDXL layout/scaling checks and actual standard VAE Decode execution. Compare native and MPS with shared noise and schedule, not just seed. Validate artwork separately and continue exact-output performance experiments.

## Iterative validation — 2026-12-11

Completed real ComfyUI 0.37.0 (`6d9d95e4515c243c4e81d3cde99164c8bd866056`, PyTorch 2.15.0) API execution of the native generation node, two chained real LoRAs, ordinary SaveImage, and masked editing. The 512×512 masked graph preserves all 196,608 unmasked pixels exactly and changes the masked region. The bridge is whole-image based, not a KSampler drop-in. See [ComfyUI instructions](../comfyui_illustrious_metal/README.md) and [gallery](../gallery/README.md).

| Iteration | Observation → change → checked result |
|---|---|
| 1 | Prior 4-step real ComfyUI smoke succeeded but art was unusable; moved to 768×1024 / 12-step real graphs and visually reviewed the outputs. |
| 2 | Real rank-32 detail adapter raised process peak from 3.04 to 8.60 GiB; folded only targeted weights into an anonymous temporary file and streamed the overlay. Same PNG and latent hashes, 3.02 GiB peak. |
| 3 | First file overlay took 79.31 s; removed unnecessary durable sync for unlinked scratch file. Exact same outputs, 64.54 s / 3.16 GiB. |
| 4 | FaceLightUp v2 failed structural validation (`unsupported alpha dtype`); actual metadata had 788 I64 scalar alphas. Support integer scalar alpha (and F64), regression test, real render completed. |
| 5 | Bridge had no step progress or file replacement invalidation; forwarded native progress and added stat signatures for model/adapter/binary/tokenizer, unit tests and real graphs succeeded. |
| 6 | Smooth Booster v3 and FaceLightUp v2 both map 788 U-Net targets; validate single, paired and varied strengths. Real matrix at 256×256 / 2 steps: zero adapters byte-identical to no adapter; 0.5, 1.0 and paired outputs distinct. |
| 7 | Standard MPS comparison needed actual graph, not stubs; native and KSampler both succeeded with two adapters, 31.79/31.57 s. Seed-matched, not initial-noise-matched; visual comparison only. |
| 8 | Need useful standard Comfy image integration; add IMAGE/MASK edit node, verify actual LoadImage/LoadImageMask → Edit → SaveImage graph and exact outside-mask pixels. |
| 9 | Overlay direct reader ignored configured read threads; honor existing parallel reader. Four-thread run 65.10 s / 3.02 GiB, PNG and latent exactly equal; no demonstrated speed improvement, keep one-thread default. |
| 10 | Winter composition with actual single/dual adapters reviewed. Smooth improves material definition; face lighting lifts shadows. Large snowflake motifs dominate; revised prompt reduces them, but introduces red color bleed on the cheek. A native 256×256 crop edit (9 active steps, 6.82 s) preserved all 780,678 black-mask pixels, but did not remove the color artifact; rejected both refined outputs from the public gallery. Keep matched gallery examples and distinguish quality from compatibility. |

The original rain adapter PNG SHA256 is `030c5fd890eada7d6f017296cc30c5d8a1cc5683f071b3cc96f1cece077e4346`, latent SHA256 `99d297c21c3e4eede002c54843ea222973ebc0a803dc723c25799019f0969a5c`; identical with both file-backed variants and four read threads. Results are single runs; host load can vary. Temporary disk footprint is about 5.43 GiB for this adapter's folded targets, automatically unlinked; this is a memory/disk trade-off, not elimination of all extra resources. Keep exact FP16 rounding per adapter. Real popular style adapter Couture Craze IL was identified, but its source download returned HTTP 401; no style compatibility claim. Next: style adapter coverage, independent model/CLIP strengths and graph-level sampler compatibility.

## Standard graph interoperability — 2026-12-11

- Added a native Sample node accepting ComfyUI LATENT, NOISE and SIGMAS, with SDXL scale/layout conversion and standard LATENT output. Reject invalid tensor shapes, nonfinite values, unsupported schedules and masked latents; external noise is limited to deterministic samplers.
- Real shared-noise and shared-sigma ComfyUI/MPS graph with WAI v17, Smooth Booster 0.5, 768×1152, 16 DPM++ 2M Karras steps: native image versus standard VAE decode of the same native latent RGB MAE 0.462/255 (PSNR 50.09 dB); native versus standard sampler RGB MAE 6.647/255 (21.42 dB). Composition is closely matched; detail and shading differ. These are numerical checks, not artwork scores or speed comparisons. No demonstrated general quality advantage.
- Verified [Fine Anime Screencap XL Illustrious V2](https://civitai.com/models/345962?modelVersionId=1932613) from [pinned mirror](https://huggingface.co/gsync/IL-LoRAs/tree/2ec710368d9ccf2637d54a0909cfbe76093e3a44); SHA256 `787f7c7547b24d0003de7afb5c74c83da960e27e58b97ddd7136e92735359903` matches upstream. A different mirror had Pony training metadata and a different hash, so was rejected. Verified 2364 tensors, 788 U-Net targets, rank 8–16, real render at scale 0.5. Trigger words: `anime screencap, anime coloring`. This verifies runtime compatibility, not isolated style fidelity or redistribution permission. No adapter weights are published.
- Real LatentUpscale (bislerp) → SplitSigmas → native Sample graph at 512×768 then 768×1152, 12 then 6 steps, style LoRA 0.5, completed in 37.64 s graph time. Detail improved visually but composition and character expression still need work. Single-image partial denoise uses latent-only native input and an explicit schedule; no encode/decode round trip is required.
- Real empty LATENT batch of two 512×512 images, four steps, style LoRA 0.5: two distinct images saved via standard SaveImage. Batch processing reuses one native session and text conditioning; separate explicit initial noise per manifest job is supported. Rust 46 tests and Python nine tests passed. A matched two-image 256×256, two-step DPM++ 2M run with style LoRA 0.5 and distinct explicit initial noise took 11.68 s in two separate processes versus 6.76 s in one batch (42.2% shorter); both PNGs and both final latents were byte-identical, and the second job reported a text cache hit. One small workload, not a general high-resolution speed claim.
- Previously published artwork remains withdrawn. Artwork review is independent of technical acceptance; private examples are not republished. Remaining: standard MODEL/CLIP/KSampler replacement, separate CLIP/U-Net strengths, ControlNet, IP-Adapter, and broader multi-scene quality/performance comparisons.

## Next validation pass

Acceptance for the iterative pass: verify the real graph, review actual gallery images, test additional adapters and strengths, and reduce LoRA overlay memory without changing output bytes. Record successful and failed experiments separately; no unverified quality or speed claims.

- Extend real ComfyUI coverage to graph-level sampler interoperability, separate CLIP/U-Net strengths, repeated queues and additional image workflows.
- Continue gallery with original character studies, focusing on expressive gaze, deliberate negative space, selective texture and directional light; validate popular style adapters and retain comparable settings.
- Compare matched noise/sigmas across external engines on more scenes; continue profiling overlay construction and per-step I/O. Do not claim a quality win from numeric parity alone.

## Initial integration and real adapter preflight (2026-12-10)

- Experimental ComfyUI generation/LoRA nodes and workflow examples implemented; four Python bridge tests pass with stubs. Real ComfyUI execution is not yet verified.
- `inspect-lora CHECKPOINT ADAPTER [STRENGTH]` checks mapping, shapes, dtypes and alpha without GPU allocation. WAI v17 + [Detail Tweaker XL](https://civitai.com/models/122359?modelVersionId=135867) (`add-detail-xl.safetensors`, SHA256 `0d9bd1b873a7863e128b4672e3e245838858f71469a3cec58123c16c06f83bd7`, [download mirror revision](https://huggingface.co/LarryAIDraw/add-detail-xl/tree/2f6f1f54189cf71abd1870c6ed8ee35903446218)): all 2958 adapter tensors mapped to 986 rank-16 targets (722 U-Net, 72 CLIP-L, 192 CLIP-G). This is a structural preflight, not an image-quality or GPU-render result.
- A second adapter, [Stable Yogi Detail Tweaker Illustrious V3](https://huggingface.co/Stableyogi/Detail-Tweaker-Illustrious/tree/3e919f2041213255240ea3e46e58aca7a8e82da7), SHA256 `c2e47b1adf8e197abe60965ea7dd328ed24a6033defaf94ee3ccf41125a747cd`, maps all 2958 tensors to 986 rank-32 targets. Structural preflight only.
- The first real merge failure was traced to WAI v17 CLIP-L layer 11 `mlp.fc1.weight`: all 2,359,296 base values are NaN, while the adapter weights are finite. Native SDXL conditioning uses layers 0–10 only; runtime folding now skips exactly the unused layer 11 and reports the inactive target count. Active weights remain strictly checked; offline merging is unchanged.
- Initial original portrait recipe: `examples/gallery-portrait.json`, WAI v17 FP16, 1024×1280, DPM++ 2M Karras, 12 steps, CFG 6, seed 607312; baseline and adapter scale 0.5. Use the stream and VAE flags from README. The no-LoRA baseline rendered in 39.494 s with 3,132,686,336 B sampled Metal peak. After fixing the inactive CLIP-L issue, Detail Tweaker XL at 0.5 rendered successfully (980 active targets, six inactive, 65.009 s, same sampled Metal peak; lifetime process footprint increased from 3,191,870,960 to 9,194,187,624 B). [Initial paired gallery and visual review](../gallery/README.md). Optimize adapter overlay memory/preparation latency; verify more styles, scales, combinations, actual ComfyUI integration and matched external quality before broad compatibility claims.

## Native LoRA

Implemented 2026-12-10: native session overlays with conventional Kohya U-Net and CLIP-L/G adapters, independent scales, FP32 accumulation and FP16 weight storage. No merged checkpoint required. All 43 Rust tests passed including CPU/Metal merge comparisons. Real WAI v17 checkpoint, 256×256/2 steps, synthetic rank-2 adapters targeting U-Net and CLIP: zero-scale latent byte-identical to baseline; single and combined adapters changed latents. Reproduce with scripts/check-lora-render.py. Real style LoRAs and high-resolution art quality still need evaluation; unsupported formats fail explicitly.

## Performance priorities

- Repeat matched MLX benchmarks at 1024×1536 and 1280×1792 (three or more alternating runs; median and range).
- Improve U-Net FFN and attention throughput using shape-specific GEMM, data reuse and GPU profiling.
- Improve weight prefetch, persistent sessions and GPU command submission while preserving exact output.
- Reduce high-resolution VAE memory traffic and pipeline startup latency.
- Evaluate adaptive computation and mixed precision against multi-image quality checks; keep unmodified WAI v17 as the baseline.

## Unmodified MLX baseline

2026-12-08, M1 Max 32 GiB, WAI v17 original weights, 1024×1536, Euler leading, 10 steps, CFG 6, seed 607312. MLX 0.32.2 / mlx-diffuser `a26b42aee4e31999dbb4429226b66d896d49e1d8` clean checkout. The stock `StableDiffusionXLPipeline.from_diffusers` and `__call__` are used without monkey-patches, quantization, DeepCache, tiling, custom cache limit or model-release controls. Only input configuration is set. Convert the LDM checkpoint to the expected component format (renaming, reshape, QKV split and projection transpose, no weight-value change) before timing; SDXL config revision `462165984030d82259a11f4367a4eed129e94a7b`. Extract the upstream Euler schedule and deterministic noise separately for the Rust input; do not modify MLX inference. Same model, prompt, dimensions, timesteps, sigmas and CFG; numerical policies and output pixels differ.

| Metric | Rust / Metal | MLX stock |
|---|---:|---:|
| End-to-end | 32.851 s | 49.717 s |
| Process peak footprint (macOS time -l) | 3803370968 B | 25617307600 B |
| Peak RSS | 431308800 B | 6927843328 B |
| Metal allocated / MLX active peak (different APIs) | 3745185792 B | 28470950663 B |

Both include checkpoint loading and output PNG. MLX load 1.709 s, generation 47.796 s, save 0.207 s. Rust diffusion 29.925 s, VAE 2.046 s. Single run per engine; RGB MAE 14.686/255 is an output difference, not an art quality score. Repeat alternating runs at higher resolution before generalizing the result.

## Illustrious XL v2.0 performance screen

2026-12-09, M1 Max 32 GiB; official v2.0 with numerically identical FP16 VAE conversion, DPM++ 2M Karras, 10 steps, CFG 4.5, seed 931277, single CLIP frame. Identical inputs within each resolution. All candidates matched the baseline PNG and latent byte-for-byte.

| Resolution | Configuration | Total seconds | Sampled Metal peak |
|---|---|---:|---:|
| 1024×1536 | Stream | 44.15 | 3.745 GB |
| 1024×1536 | 8192 MiB resident | 43.59 | 6.871 GB |
| 1024×1536 | Prefetch 256 MiB + four read threads | 43.40 | 3.745 GB |
| 1024×1536 | GPU sampler | 43.68 | 3.745 GB |
| 1024×1536 | Stream repeat | 43.83 | 3.745 GB |
| 1280×1792 | Stream | 74.42 | 5.430 GB |
| 1280×1792 | Tuned | 69.30 | 5.430 GB |

The tuned configuration adds `--ffn-tile 3 --ffn-down-tile 5 --attn-jmajor --cross-exact --weight-read-threads 4 --weight-prefetch-mib 256` to the same Stream flags. One matched pair at high resolution showed 6.9% less elapsed time, not yet a statistically established speedup. The 1024×1536 cache/IO/sampler differences are small; retain the Stream default. Do not apply the tuned configuration universally without alternating repetitions and longer/multi-frame prompt checks. Use `scripts/benchmark-metal.py CHECKPOINT PROFILE OUTPUT_JSON --width 1280 --height 1792 --repeats 3` to reproduce the Stream/tuned comparison; it records checkpoint and engine hashes, actual render metrics and exact output comparisons, and removes temporary image/latent artifacts. v2.0 versus stock MLX has not yet been measured.

## Artistic control

| Work | Status / experiment |
|---|---|
| Masked crop refinement / latent reuse | Implemented; test more poses, hands, eyes and clothing, preserve pixels outside mask. |
| LoRA support | Native U-Net/CLIP multi-adapter overlays implemented; validate real adapters and extend supported formats based on observed failures. |
| Weighted prompts and spatial conditions | Explicit numeric token weights implemented (empty-context interpolation, dual CLIP, unweighted pooled output); unit-weight identity and positive/negative interpolation verified on real WAI v17; image effects are not monotonic and require visual checks. Word-safe CLIP framing and explicit BREAK are implemented; compare frame order and style/subject separation in matched image tests. Region and step controls remain future work. |
| ControlNet / IP-Adapter | Independently implement residual and image-attention conditioning for matching SDXL weights; pose, depth, line art, identity. |
| High-resolution finishing | Preview, selective refinement, high-res pass; compare against native full-size baseline, protect eyes/hair/line art. |
| VFX | Separate Metal compositing for bloom, rim lights, emissive particles, depth-aware haze and lens effects; keep character silhouette and face readable, compare actual illustrations. |
| Model weakness evaluation | Diverse adult character scenes: hands interacting with objects, foreshortening, overlapping subjects, complex clothing, precise lighting, text. Distinguish observed failure from hypotheses. |
| External workflow | ComfyUI custom generation and adapter nodes first; deeper graph-level integration after practical workflow validation. |

## Benchmark method

For each candidate record exact checkpoint hash, adapter hash/strength, seed and initial noise, sampler/sigmas/CFG, resolution, CLI options, software/hardware version, cold vs warm run, total and stage latency, sampled Metal allocation, RSS and lifetime footprint. Record MLX active allocator peaks separately. Compare bit-identical PNG/latent for equivalent optimizations; for approximations also review anatomy, eyes, composition, line art, lighting and prompt adherence across diverse scenes. PSNR is a regression metric, not an art quality score. Do not compare different step counts as a kernel speedup. Keep failures visible. Use hardware counters to distinguish bandwidth, compute saturation and dispatch stalls.

References:
- [MLX source, pinned revision](https://github.com/ml-explore/mlx/tree/1f8e74e3f12f31365464a6867c6579f0e9b29d85): Metal device.cpp/eval.cpp (operation/byte limits, hazard tracking), matmul.cpp (shape-dependent tiles), io/load.cpp (parallel reads). Reference only, no MLX runtime linking.
- [MLX unified memory](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html).
- [Apple GPU workload analysis](https://developer.apple.com/documentation/xcode/analyzing-your-metal-workload) and [hardware counters](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics).

## Development

One Cargo package, one executable, shared inference and diagnostics. Test with `cargo test --locked`; build with `cargo build --release --locked`. Current tested hardware: M1 Max. Next: public benchmark harness, more high-resolution model-quality checks, and wider Apple GPU coverage.
