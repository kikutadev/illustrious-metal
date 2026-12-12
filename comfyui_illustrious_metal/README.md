# ComfyUI integration (native generation and editing)

The custom nodes invoke the standalone Rust/Metal renderer. Standalone native nodes run SDXL without PyTorch or MPS inference. The standard KSampler path uses ComfyUI for CLIP, VAE, samplers and supported external ControlNet models; the U-Net runs in native Metal. Tested against real ComfyUI 0.37.0. Standard IMAGE, MASK, LATENT, NOISE and SIGMAS interoperate. The experimental native checkpoint loader also works with standard KSampler for FP16 SDXL EPS checkpoints.

## Install

1. Install [ComfyUI](https://github.com/Comfy-Org/ComfyUI) normally on Apple Silicon, then clone and build in its custom_nodes directory:

   ```sh
   cd /path/to/ComfyUI/custom_nodes
   git clone https://github.com/kikutadev/illustrious-metal.git
   cd illustrious-metal
   cargo build --release --locked
   ```

   Run `bash scripts/fetch-tokenizer.sh` if using standalone Generate/Edit/Sample nodes; standard KSampler with ComfyUI CLIP does not need this tokenizer.
2. For an existing checkout outside ComfyUI, link its `comfyui_illustrious_metal` subdirectory into custom_nodes instead. Use only one installation. The package finds the executable and tokenizer relative to the repository; `ILLUSTRIOUS_METAL_BIN` and `ILLUSTRIOUS_METAL_TOKENIZER` override the paths.
3. Put your FP16 SDXL checkpoint in ComfyUI's `models/checkpoints` and compatible SDXL LoRAs in `models/loras` (or the corresponding configured extra model folders). Check model-specific license terms.
4. Restart ComfyUI. Load [generate.json](workflows/generate.json) into the workflow editor, select your actual checkpoint filename, and queue a generation. [generate-api.json](workflows/generate-api.json) is the API-format equivalent for use with `/prompt`. For two LoRAs, import [generate-loras.json](workflows/generate-loras.json) ([API graph](workflows/generate-loras-api.json)) and select your downloaded files. See the roadmap for adapter validation. See the [gallery](../gallery/README.md) for publication status.

## LoRA

Add one **Illustrious Metal LoRA** node per adapter. Connect its output to the next LoRA node's `previous` input, then connect the last output to **Illustrious Metal Generate**'s `loras` input. Enter trigger words in the positive prompt where the adapter requires them.

Conventional Kohya SDXL U-Net and CLIP-L/G adapters are supported. Native folding also accepts equivalent PEFT/Diffusers A/B and legacy up/down names, flattened convolution factors with the same matrix dimensions, and U-Net Tucker/LoCon convolution factors with `lora_mid.weight`. Embedded alpha is optional (if absent, alpha defaults to rank; external adapter_config.json is not read); `strength` controls U-Net and `strength_clip` controls CLIP-L/G independently. Set either to zero to leave that target family unchanged by this adapter. API graphs that omit `strength_clip` inherit `strength`; in the UI set both widgets explicitly. See [adapter formats](#adapter-formats) for additional supported U-Net formats. Use one generation node for all sampling/decoding, then wire its IMAGE output to ordinary Preview Image, Save Image, image scaling or other IMAGE-processing nodes. The second output contains native timing and memory metrics as JSON.

The renderer starts one process per request, uses the low-memory streaming preset and releases unused ComfyUI model caches before launching. An unlinked, file-backed overlay stores folded LoRA weights for the session, avoiding a second full anonymous-memory copy; allow several GiB of temporary disk space for full-network adapters. Temporary PNG, latent and logs are removed after completion or cancellation. Step progress is forwarded to ComfyUI, and changes to selected weight/tokenizer files invalidate cached nodes. The experimental standard KSampler path below has different memory behavior; live image previews for standalone native nodes remain future work. Do not expect pixel-identical output to ComfyUI's samplers merely from the same seed.

For standard KSampler, import [native-checkpoint-standard-loras.json](workflows/native-checkpoint-standard-loras.json) ([API](workflows/native-checkpoint-standard-loras-api.json)) to use ordinary **LoRA Loader** nodes and native VAE decoding. Alternatively, [native-checkpoint-loras.json](workflows/native-checkpoint-loras.json) connects native LoRA nodes to the checkpoint loader. Both paths apply the U-Net adapter in Metal and CLIP adapter in ComfyUI. Do not apply the same adapter twice. Select the actual adapter files in your own model folders.

## Standard latent workflows

Use **Illustrious Metal Sample** instead of Generate when connecting a standard `EmptyLatentImage`, `RandomNoise` (optional), or `KarrasScheduler` / `BasicScheduler` (optional). See [sample-api.json](workflows/sample-api.json) for a `/prompt` graph. The node returns IMAGE, metrics JSON and SDXL LATENT, compatible with ordinary `VAEDecode` and `LatentUpscale`. Explicit SIGMAS override the step count and scheduler widget; external NOISE overrides the initial noise from the seed widget. The latent is converted between native NHWC scaled values and ComfyUI BCHW unscaled values (SDXL factor 0.13025).

For a second sampling pass, wire the LATENT through LatentUpscale and use the low-sigma output of SplitSigmas with explicit SIGMAS. Nonempty latents require an explicit schedule, and only a single unmasked latent is supported for refinement. Schedules must strictly decrease to zero, within the standard SDXL training range, with 2–100 steps. External noise requires Euler or DPM++ 2M, not ancestral sampling. Empty full-denoise batches of 1–16 images are supported; one native session reuses folded LoRAs and text conditioning across the batch. Without an external noise node, each image uses the next seed. Batch metrics are a JSON array; single-image metrics are an object. Images are generated sequentially within the native session, not in parallel on GPU.

For a latent-only first pass, use **Illustrious Metal Latent**. It has the same sampling inputs and returns LATENT and metrics without decoding an intermediate image. Connect its LATENT to LatentUpscale, then Sample for the final native decode (or standard VAEDecode). Import [latent-refine.json](workflows/latent-refine.json), or use the [API graph](workflows/latent-refine-api.json). This avoids an unnecessary VAE allocation and PNG round trip. A matched 1024×1536 test produced a byte-identical latent with decoding enabled or skipped; see the roadmap for measurements.

## Standard CLIP conditioning

**Illustrious Metal Conditioned Sample** accepts positive and negative standard SDXL CONDITIONING, plus the same LATENT, NOISE and SIGMAS inputs as Sample. Connect a standard Checkpoint Loader → CLIP Text Encode (SDXL) pair → Conditioned Sample → VAE Decode → Save Image. Select the same checkpoint in the native node. See [conditioned-api.json](workflows/conditioned-api.json).

The native sampler bypasses its text encoder. ComfyUI's normal CLIP text encoder and text embeddings can supply the conditioning; with a standard upstream LoRA Loader, apply CLIP strength there, and use a native LoRA node for U-Net strength with `strength_clip=0`. Do not apply the model LoRA twice on either sampling path.

Supported: single global, finite SDXL condition per branch, context [1,77×N,2048] (N=1–8), pooled [1,1280], matching positive/negative SDXL size/crop metadata, and one unmasked latent. Different token counts are sampled separately. Standard CLIP Text Encode without size metadata uses 768×768, matching ComfyUI's SDXL default. Regional, masked, time-scheduled, ControlNet, hook and multi-entry conditioning are rejected, not silently ignored. Standard MODEL patches are not imported by the native sampler.

## Standard KSampler (experimental)

Import [native-checkpoint.json](workflows/native-checkpoint.json) ([API graph](workflows/native-checkpoint-api.json)). **Illustrious Metal Checkpoint (Experimental)** replaces CheckpointLoaderSimple and outputs MODEL, CLIP and VAE. Connect these to the ordinary KSampler, CLIP Text Encode and VAE Decode nodes. CLIP encoding, noise, CFG, schedules, sampler updates and VAE decoding remain in ComfyUI; native Metal evaluates the U-Net in a reusable process for the duration of sampling.

Use an unquantized FP16 SDXL EPS checkpoint with bundled CLIP and VAE. The separate [MODEL wrapper workflow](workflows/ksampler.json) is also available for an unmodified MODEL from CheckpointLoaderSimple, but loads redundant U-Net weights. Connect one or more **Illustrious Metal LoRA** nodes to the native checkpoint loader. Each node sets U-Net `strength` and `strength_clip` independently; the loader applies the U-Net adapter in Metal and the CLIP adapter through ComfyUI. For the older MODEL wrapper, use native strength_clip=0 and apply CLIP strength separately. Full SDXL ControlNet and T2I-Adapter residuals are supported as described below. IP-Adapter and other arbitrary MODEL patches or altered diffusion inputs are not supported. DPM++ 2M Karras and Euler Normal have been tested end to end.

**Weight cache:** the optional `resident_mib` widget is a budget for prepared native U-Net weights. Leave it at 0 for the low-memory streaming default; 6144 MiB enables a larger cache with two context slots and two direct-read threads. The 1024×1280 / 24-step comparison was pixel-exact and measured 71.12 vs 69.15 s; smaller predictor diagnostics benefited more. This is not a total RAM limit. The optional `prefetch_mib` widget (0–2048 MiB, default 0) enables asynchronous reading of checkpoint and folded LoRA weights. A 384×512 predictor test reduced synchronous reads by 66.1% without changing output; elapsed times varied, so it is not enabled by default. See the [measurements](../docs/ROADMAP.md#predictor-residency-and-iterative-exact-output-qualification--2026-12-11).

**Memory:** the native checkpoint loader has zero PyTorch U-Net parameters; the ComfyUI model-load log reports 0.00 MB rather than 4897.05 MB for the ordinary WAI v17 MODEL. CLIP, VAE and native streaming still need memory. At 512×768 / six steps, Detail Tweaker XL (model 0.5 / CLIP 0.25), the image pixels matched the previous native MODEL wrapper exactly. No whole-system peak-memory or speed advantage is established. Ordinary LoRA Loader is supported on Illustrious Metal Checkpoint; two real adapters produced pixel-identical output to the native LoRA chain. Standard loading uses a scoped ComfyUI key-discovery extension and clone-local LoRA patches, including validated U-Net Tucker/LoCon mid factors. DoRA, matrix-factor LoHa and direct-factor LoKr are supported for native U-Net patches (see [adapter formats](#adapter-formats)). Reshape and arbitrary model modifications remain unsupported. Review upstream loader warnings for unmapped keys; native LoRA nodes strictly validate the entire adapter.

## Adapter formats

Use the ordinary ComfyUI LoRA Loader with **Illustrious Metal Checkpoint**, or the native LoRA nodes. The U-Net supports:

| Format | Supported factors |
|---|---|
| LoRA | Down/up matrices or convolution factors; up spatial kernel 1×1 |
| LoCon | Down/up plus square-rank `lora_mid.weight` convolution |
| DoRA | LoRA/LoCon plus `dora_scale`, shape [out,1] or [1,in] for matrices, [out,1,1,1] or [1,in,1,1] for convolutions |
| LoHa | Four 2D matrix factors (`hada_w1_a/b`, `hada_w2_a/b`); both products match flattened base shape |
| LoKr | Direct `lokr_w1` (2D) and `lokr_w2` (matching base rank); Kronecker shape matches the base |

The new forms were qualified with synthetic factors on real WAI v17 weights against installed ComfyUI. The bridge supports ordinary CLIP-L/G LoRA pairs; advanced text-encoder adapters, Tucker LoHa, decomposed LoKr, and DoRA combined with LoHa/LoKr are not qualified. Unsupported combinations fail explicitly in the bridge. `inspect-lora BASE ADAPTER` validates native target shapes and lists format counts before a GPU run. See [validation and measurements](../docs/ROADMAP.md#current-pass-composable-adapter-deltas-and-vae-qualification).

## ControlNet and T2I-Adapter (experimental)

Import [native-checkpoint-control.json](workflows/native-checkpoint-control.json) ([API graph](workflows/native-checkpoint-control-api.json)). Select your own reference image in Load Image and a full SDXL-compatible ControlNet in ControlNet Loader; the example uses [SDXL Canny Small](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0-small). Standard Canny and Apply ControlNet Advanced connect to KSampler's positive and negative conditioning. The reference file placeholder is not shipped. A compatible SDXL T2I-Adapter can be selected in the same loader.

ComfyUI runs the control network and supplies residuals to the native U-Net at the input, middle and output skip blocks. No duplicate PyTorch U-Net is needed. Strength, start/end percentage, chains of controls and ordinary LoRA loaders can be used together. Full SDXL Canny Small and TencentARC SDXL Canny T2I-Adapter were tested individually and together on ComfyUI 0.37.0 / M1 Max. Stability AI ControlLoRA Canny rank128 also works with ordinary U-Net LoRAs. The control network reads shared down/middle weights directly from the checkpoint and uses the exact native folded weights for modified tensors. These weights need additional memory and a temporary file for the modified shared tensors. Import [ControlLoRA + standard LoRA](workflows/native-checkpoint-control-lora.json) ([API graph](workflows/native-checkpoint-control-lora-api.json)) and select your own reference image. Full ControlNet and T2I-Adapter can still be combined with ordinary U-Net LoRAs. The standalone Generate/Sample/Conditioned Sample nodes do not accept control residuals. IP-Adapter, arbitrary transformer patches and non-SDXL control architectures remain unsupported.

## Advanced sampling and regional prompts

Standard KSamplerAdvanced and SamplerCustomAdvanced work with Illustrious Metal Checkpoint. Standard ModelSamplingDiscrete can override the discrete sampling schedule on an EPS checkpoint. Default EPS produces identical pixels to the unpatched graph; a v_prediction + zsnr override has been checked against stock ComfyUI on an EPS checkpoint as a functional test. Select a prediction type appropriate to the checkpoint. Native loading of actual v-prediction checkpoints remains unqualified. For a two-stage graph, import [advanced split](workflows/native-checkpoint-advanced-split.json) ([API](workflows/native-checkpoint-advanced-split-api.json)). The full-range advanced sampler and custom sampler matched KSampler exactly in the six-step validation; splitting a multistep sampler resets its solver history. Standard LoraLoaderModelOnly also works, and batches can use VAEDecodeTiled.

[Regional workflow](workflows/native-checkpoint-regional.json) ([API](workflows/native-checkpoint-regional-api.json)) uses ConditioningSetArea and ConditioningCombine. Use region dimensions of 64–2048 pixels in multiples of 32; offsets are handled by ComfyUI. Small 128×192 and 64×96 regions completed in real graphs, but composition quality remains experimental.

Original Illustrious XL 2.0 (FP16 U-Net, BF16 bundled VAE) is also tested with the native checkpoint and ordinary LoRA Loader.

## Image-to-image and masked editing

With Illustrious Metal Checkpoint, standard Load Image → VAE Encode → KSampler (denoise below 1) and Set Latent Noise Mask → KSampler are supported and tested. The standard latent mask does not guarantee unchanged RGB pixels outside its boundary; use the Edit node below for exact pixel preservation.

Use **Illustrious Metal Edit** with a single standard `IMAGE` input (for example Load Image or the output of Generate), optional standard `MASK`, and denoise strength. Dimensions come from the image and must be at least 256 and divisible by 32. The mask uses white to repaint and black to preserve; outside-mask pixels remain exact at 8-bit PNG precision. The edit node returns IMAGE and metrics JSON. Batch inputs are not yet supported. A real 512×512 ComfyUI LoadImage/LoadImageMask/Edit/SaveImage graph verified all 196,608 outside-mask pixels unchanged and changes inside.

## Validation

`python -m unittest discover -s comfyui_illustrious_metal/tests` tests adapter chaining, CLI argument mapping, IMAGE format, failure propagation and workflow shape with lightweight ComfyUI stubs. Real ComfyUI validation is reproducible with `python scripts/check-comfyui.py /path/to/ComfyUI CHECKPOINT LORA --extra-adapter SECOND_LORA --output output/comfy-test --mps --edit` (use ComfyUI's Python environment; omit options not needed). The script starts an isolated server, submits actual graphs, checks history and output pixels, then stops the server. The default MPS comparison matches seeds/settings; `--mps --shared` instead shares standard NOISE and SIGMAS and verifies standard VAE Decode of the native LATENT. Add `--conditioned` to share actual standard CLIP CONDITIONING and VAE decode in both branches. `--refine` exercises LatentUpscale and SplitSigmas; add `--latent-only` to skip the first native decode. Set `--strength-model` and `--strength-clip` for independent strengths. `--batch-count 2` checks two distinct outputs from the standard empty LATENT batch. Add `--mps --native-checkpoint` for the native checkpoint/KSampler comparison (supports `--extra-adapter`, `--sampler euler --scheduler normal`), or `--mps --native-model` for the older wrapper. These are separate modes; run each independently. Add `--standard-lora --standard-edit --native-only` with `--mps --native-checkpoint` to compare ordinary and native LoRA chains and exercise standard editing graphs. Use `--advanced-workflows` or `--regional` with `--mps --native-checkpoint --native-only` for the new workflow tests. See the [roadmap](../docs/ROADMAP.md).

### Native VAE (experimental)

Enable `native_vae` on Illustrious Metal Checkpoint, or connect Illustrious Metal VAE Loader to ordinary VAEEncode and VAEDecode. [Workflow](workflows/native-checkpoint-vae.json) / [API](workflows/native-checkpoint-vae-api.json). The checkpoint option avoids loading the Torch VAE. Encode uses the posterior mean; decode uses the unnormalized SDXL latent. Both use float32 transport without a PNG round-trip. Encode dimensions are 256–2048 pixels, decode 64–2048, multiples of 32. Batches support up to 32 images and 16 Mi pixels, with 256 MiB of native prepared weight residency for multi-image operations. Tiled nodes are not supported by this native VAE. CPU integration with WAI v17 verified the socket and checkpoint loading; Real WAI v17 768×1024 two-image decode matches prior native PNGs and separate float outputs exactly; 256×256 mean encode batch/single exact. Actual 384×512 standard USNR LoRA, img2img and masked graphs completed with native VAE.
