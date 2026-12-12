# Illustrious Metal

Native SDXL / Illustrious image generation for Apple Silicon. Rust orchestration and custom Metal compute kernels; no Python, MLX, PyTorch or ComfyUI in the inference runtime.

High-resolution character illustration, batch generation and masked refinement from local FP16 SDXL checkpoints.

## Performance on M1 Max (32-core GPU, 32 GiB)

<img src="assets/benchmark.png" alt="Illustrious Metal vs stock MLX: 32.85 vs 49.72 seconds; 3.54 vs 23.86 GiB peak physical memory." width="880">

[Benchmark conditions and measurements](docs/ROADMAP.md#unmodified-mlx-baseline)

## ComfyUI (native generation and editing)

Use the [ComfyUI custom nodes](comfyui_illustrious_metal/README.md) to run native Metal generation, chain LoRAs, and edit standard IMAGE/MASK inputs. Actual ComfyUI 0.37.0 graphs verified generation, two real LoRAs, SaveImage, and exact outside-mask pixels. [Import a two-LoRA workflow](comfyui_illustrious_metal/workflows/generate-loras.json). The Sample node additionally accepts standard LATENT, NOISE and SIGMAS, returns a standard SDXL LATENT, supports full-denoise batches, and interoperates with LatentUpscale and VAE Decode. [Sample API workflow](comfyui_illustrious_metal/workflows/sample-api.json). For high-resolution refinement, import [Latent-only first pass](comfyui_illustrious_metal/workflows/latent-refine.json) to skip intermediate decoding. LoRA model and CLIP strengths can be set independently. The Conditioned Sample node also accepts standard SDXL CLIP CONDITIONING, bypassing native text encoding: [API graph](comfyui_illustrious_metal/workflows/conditioned-api.json). The experimental **Illustrious Metal Checkpoint** node outputs standard MODEL, CLIP and VAE for KSampler without instantiating a PyTorch U-Net, with an optional bounded native weight cache. Standard advanced/custom samplers, MODEL-only LoRA, tiled VAE decode and small regional prompts have been tested: [workflow](comfyui_illustrious_metal/workflows/native-checkpoint.json) · [standard KSampler with two ordinary LoRA Loaders](comfyui_illustrious_metal/workflows/native-checkpoint-standard-loras.json).

Before rendering a real adapter, optionally check tensor compatibility with `target/release/illustrious-metal inspect-lora CHECKPOINT ADAPTER 0.5`. See the [gallery](gallery/README.md) for publication status. Technical comparisons are documented separately in the roadmap. The file-backed LoRA overlay reduced peak physical footprint from 8.60 to 3.16 GiB on a matched 1024×1280, 20-step render, with identical PNG and latent hashes. [Validation details](docs/ROADMAP.md#iterative-validation--2026-12-11).

Standard SDXL ControlNet, T2I-Adapter, and ControlLoRA with ordinary LoRAs also work with the experimental checkpoint loader. See the [Canny workflow](comfyui_illustrious_metal/workflows/native-checkpoint-control.json) and [integration guide](comfyui_illustrious_metal/README.md#controlnet-and-t2i-adapter-experimental).

## Build and generate

Requires macOS on Apple Silicon, Rust/Cargo and the macOS command-line developer tools. Tested on M1 Max.

### 1. Build

```sh
git clone https://github.com/kikutadev/illustrious-metal.git
cd illustrious-metal
cargo build --release --locked
bash scripts/fetch-tokenizer.sh
```

### 2. Get a checkpoint

The benchmark uses the original FP16 **WAI-illustrious-SDXL v17** (6.46 GiB).
The engine reads its existing safetensors file directly; no model conversion is required.

[WAI v17 on Hugging Face (third-party mirror)](https://huggingface.co/frankjoshua/waiIllustriousSDXL_v170/tree/9303ce49345822823717889e3677b6ffd43fc6a9).
Review the model author's terms before downloading or using the checkpoint; the engine's MIT license does not cover model weights.

If you do not already have the checkpoint, download the exact revision used in the benchmark:

```sh
mkdir -p models
curl --fail --location --retry 2 \
  'https://huggingface.co/frankjoshua/waiIllustriousSDXL_v170/resolve/9303ce49345822823717889e3677b6ffd43fc6a9/waiIllustriousSDXL_v170.safetensors' \
  -o models/wai-v17.safetensors.part
printf '%s  %s\n' \
  f116b0c78ff441467b0cdc8f1936e1ed18ea31e9997c7b132b1b8db533f0bd04 \
  models/wai-v17.safetensors.part | shasum -a 256 -c - &&
mv models/wai-v17.safetensors.part models/wai-v17.safetensors
```

If you already have a compatible FP16 SDXL checkpoint, use its path instead.

### 3. Generate

```sh
mkdir -p output
target/release/illustrious-metal render \
  models/wai-v17.safetensors profile.json 1024 1536 output/portrait \
  --tokenizer assets/clip-tokenizer --preset stream --direct-weight-read \
  --steps 10 --sampler dpmpp_2m --scheduler karras --cfg 6 --seed 607312 \
  --vae-norm-fused --vae-residual-fused --vae-wg-up --vae-wg4 --wg-aligned
```

Edit the prompt in `profile.json`. The CLI saves the image to `output/portrait.png`, alongside latent data and timing metrics.

### Prompt emphasis

Use explicit `(phrase:1.3)` weights in positive and negative prompts, through either the CLI or Rust library. A weight of 1 keeps the original conditioning; 0 moves the specified token rows to the empty-text conditioning; values above 1 amplify their difference from empty text. The method follows [ComfyUI's empty-context interpolation](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/sd1_clip.py), with both SDXL CLIP streams combined per token. Pooled CLIP-G conditioning remains unweighted. Nested explicit weights multiply; finite weights and products must be within 0–10.

Bare parentheses are literal, so `watercolor (medium)` and artist aliases are not interpreted as implicit emphasis. Escape parentheses or colons with a backslash if needed. This is explicit emphasis, not a complete WebUI/ComfyUI prompt grammar (no implicit bracket weighting, prompt schedules or textual inversion). CLIP frames contain at most 75 content tokens each, up to 8 frames. Lexical BPE groups stay together across frame boundaries unless a group itself exceeds 75 tokens. Put uppercase `BREAK` on a line by itself to start a new frame (between complete weighted groups). Empty sections are ignored. Both CFG branches are padded to the same frame count. All frames reach cross-attention, while CLIP-G pooled output comes from the first frame; BREAK does not isolate spatial regions. Long prompts may differ from older versions because token boundaries are now preserved. Weighting does not guarantee adherence to a phrase or exact artist style. The optional real-checkpoint regression check is `python3 scripts/check-prompt-weights.py models/wai-v17.safetensors`; it verifies both CLIP streams, unit weights, unchanged pooled output, positive/negative interpolation, and exact concatenation of explicit BREAK frames.

### Batch generation

A batch shares a checkpoint and GPU pipelines, while each image has its own profile, resolution, output prefix and optional seed. Example `jobs.json`:

```json
[
  {"profile":"profile.json","width":1024,"height":1536,"prefix":"output/first","seed":607312},
  {"profile":"profile.json","width":1280,"height":1792,"prefix":"output/second","seed":607313}
]
```

```sh
target/release/illustrious-metal render-batch \
  /path/to/model.safetensors jobs.json --tokenizer assets/clip-tokenizer \
  --preset stream --direct-weight-read --steps 10 --sampler dpmpp_2m --scheduler karras --cfg 6
```

External SDXL conditioning: supply `--conditioning POS.f32 --conditioning-negative NEG.f32`, each a little-endian FP32 concatenation of [77×N,2048] context (N=1–8) and 1280 pooled values. Optional `--conditioning-size H,W,CROP_H,CROP_W,TARGET_H,TARGET_W` sets common ADM size/crop metadata; omitted uses render size. Native CLIP adapter strength must be zero. External conditioning bypasses text encoding and rejects experimental reuse/crop-region modes.

Use `--latent-only` with `render` or `render-batch` to write final latent and metrics without decoding or writing a PNG. Pixel masks and crop regions require decoding. Use a fresh output prefix.

Use `--preset resident --keep-weights` to retain cached weights across images within the resident budget. This increases peak memory; speed benefits are workload-dependent. The batch shares common CLI controls; explicit job seeds override the common seed, and profile text can vary unless overridden by a common CLI prompt. Per-image metrics reset except process-lifetime RSS/footprint. Invalid request options stop the batch before model setup. A failure during generation stops the batch; completed outputs remain.

For a hybrid memory budget, use `--preset stream --resident-mib 1024 --weight-prefetch-mib 256 --direct-weight-read`. Cached weights are omitted from subsequent prefetch traces. This can reduce checkpoint reads but is not consistently faster than streaming.

For repeated prompts, add `--reuse-text` to a batch to retain the last exact CLIP condition pair on the CPU. Changing the positive prompt, active negative prompt or tokenizer path invalidates it. The checkpoint and tokenizer assets must remain unchanged during a batch.

### Controls

| Option | Purpose |
|---|---|
| `--preset stream\|resident` | Lower GPU allocation or retain more weights |
| `--steps N --cfg N --seed N` | Sampling and reproducibility |
| `--prompt TEXT --negative TEXT` | Override profile text |
| `--init-image PNG --strength 0.4` | Image-to-image |
| `--mask PNG --region x,y,w,h` | Local masked refinement |
| `--init-latent F32` | Reuse matching full-canvas latent |
| `--weight-read-threads 4` | Experimental parallel checkpoint reads; requires direct reads |
| `--weight-prefetch-mib 256` | Experimental next-step weight prefetch; direct reads, optional phase-local resident budget (no keep-weights) |
| `--ffn-down-tile 5` | Experimental shape-selected FFN down kernels |
| `--qkv-shared` | Experimental shared-input head-major QKV projection |
| `--attn-jmajor` | Experimental reordered value accumulation (same per-output accumulation order) |
| `--cross-exact` | Experimental single-chunk 77-token K/V preload |
| `--gpu-sampler` | Experimental GPU FP32 latent/CFG/scheduler updates (txt2img only, no CFG skip or fast-math) |
| `--latent-checkpoint-every N` | Save latent every N steps; 0 saves only the final latent (default 1) |
| `--batch-mib N` | Experimental resource-aware command batching; soft threshold at run boundaries, not a memory cap |
| `--dependency-barriers` | Experimental whole-buffer hazard tracking; shared encoder only |

BF16 VAE checkpoint tensors are converted to finite FP16 once at load time for the existing FP16 Metal kernels; the original checkpoint is unchanged. Other BF16 checkpoint tensors remain unsupported. Native rendering supports one or more conventional Kohya SDXL LoRAs. Pass `--lora style.safetensors --lora-scale 0.8 --lora detail.safetensors --lora-scale 0.35` to `render` or `render-batch` (scale defaults to 1). Add `--lora-clip-scale 0.25` after the relevant `--lora` to set CLIP-L/G strength independently; otherwise it inherits `--lora-scale`. U-Net linear and convolution down/up pairs (up kernel 1×1), Tucker/LoCon convolution factors (`lora_mid.weight` with square rank axes and matching spatial kernel), CLIP-L attention/MLP and CLIP-G attention/MLP, including split Q/K/V, are supported; adapters may be FP16, BF16 or FP32. Each adapter is folded with FP32 accumulation and FP16 rounding in argument order into a private, file-backed overlay of only the targeted weights; no permanent merged checkpoint is written, and the original weights remain immutable. The unlinked scratch file is automatically released on exit; full-network adapters may require several GiB of temporary disk space. Scalar alpha accepts floating-point and I32/I64 formats. Batch jobs share the adapters. The JSON `loras` array records paths, scales and target counts. U-Net also accepts DoRA (`dora_scale`, broadcast output/input-axis magnitude, with LoRA or LoCon), matrix-factor LoHa (`hada_w1_a/b`, `hada_w2_a/b`), and direct-factor LoKr (`lokr_w1`, `lokr_w2`). These use the same ordered FP16 overlay without materializing a full FP32 delta. See the [adapter guide](comfyui_illustrious_metal/README.md#adapter-formats) for supported subsets. `merge-lora BASE ADAPTER OUTPUT STRENGTH` remains available for an explicit offline checkpoint. See `--help-kernels` for experimental kernel controls. Explicit options override preset defaults. Unknown or duplicate options and missing values are rejected; use `--prompt=VALUE` for a value beginning with `--`. All batch requests are validated before checkpoint/GPU setup. Benchmarks and diagnostic commands use the same executable. Operand capture is opt-in through the `ILLUSTRIOUS_*_CAPTURE_DIR` environment variables; normal rendering does not write these dumps.

## Rust library

Use the same native inference engine from another Rust application without launching a CLI process. A checkpoint mapping is shared by the session; each generation creates independent inference state. The session reuses its Metal pipelines and optionally retains weights or text conditions.

```rust
use illustrious_metal::{Checkpoint, Generation, Preset, Session, SessionConfig,
                        Sampler, Scheduler};

fn main() -> anyhow::Result<()> {
    // SAFETY: the checkpoint file remains immutable while mapped.
    let checkpoint = unsafe { Checkpoint::open("model.safetensors")? };
    let config = SessionConfig::new(Preset::Stream)?.direct_reads(4, 256)?;
    let mut session = Session::new(&checkpoint, config)?;
    let mut request = Generation::new(
        "adult woman, silver hair, moonlit garden, detailed illustration",
        "assets/clip-tokenizer", 1024, 1536,
    );
    request.steps = 10;
    request.cfg = 6.0;
    request.sampler = Sampler::Dpmpp2m;
    request.scheduler = Scheduler::Karras;
    request.seed = 607312;
    let image = session.generate(&request)?;
    image.write_png(std::fs::File::create("portrait.png")?)?;
    Ok(())
}
```

The returned image includes RGB8 pixels, scaled FP32 NHWC latent with its own dimensions, initial noise, and metrics. Generation does not create output files; the caller decides how to consume or save the result. Use `generate_with` for progress events and `Edit` for source-image, mask and crop inputs. The library's current typed API exposes the main generation controls, not every experimental CLI switch. A session is single-threaded and must be recreated after an inference error. Checkpoint and tokenizer files must remain unchanged during its use.

A compilable example is available in [examples/generate.rs](examples/generate.rs). Add adapters with `SessionConfig::with_lora(path, scale)?` before creating a session. The offline adapter merge is also available as `merge_lora`.

## Architecture

- `src/lib.rs`, `session.rs`: reusable inference API, checkpoint and session lifetime.
- `src/main.rs`, `cli.rs`, `args.rs`, `output.rs`: executable, dispatch, strict parsing and CLI artifact output.
- `src/metrics.rs`: shared runtime telemetry.
- `src/request.rs`: common CLI/library request validation, batch metadata and active sampling schedules.
- `src/config.rs`: validated, immutable settings grouped by compute, attention, FFN, convolution, VAE, inference and weight policy.
- `src/model.rs`: per-image execution with borrowed GPU, settings and checkpoint store.
- `src/weights.rs`, `weight_io.rs`: validated checkpoint shapes, layout-specific resident cache, prefetch and I/O metrics.
- `src/dispatch.rs`: shape-based GEMM/FFN and attention kernel selection, layout and launch geometry.
- `src/state.rs`: image-local feature and attention caches; constructed anew for every batch job.
- `src/convolution.rs`, `projection.rs`, `normalization.rs`: shared operators.
- `src/unet.rs`: SDXL network traversal and residual/skip connections.
- `src/attention.rs`, `transformer.rs`: attention kernels, projections and spatial transformer blocks.
- `src/text.rs`, `vae.rs`, `render.rs`: text, latent/image model stages and generation orchestration.
- `src/sampling.rs`, `editing.rs`: typed CPU/GPU sampling, schedules, region crops and mask composition.
- `src/gpu.rs`, `src/kernels/`, `winograd.rs`: Metal execution, checked activation shapes/precision and operation-specific kernels.
- `src/lora.rs`: native load-time overlay and explicit offline adapter folding.
- `src/diagnostics.rs`, `microbench.rs`: raw tensor diagnostics and kernel benchmarks using the same engine.

## Development status

See the [roadmap](docs/ROADMAP.md) for performance and artistic-control work.

## License

[MIT](LICENSE). [Third-party notices](third-party/NOTICE.md). Model weights and tokenizer assets are acquired separately under their own terms.
