# Illustrious Metal

Native SDXL / Illustrious image generation for Apple Silicon. Rust orchestration and custom Metal compute kernels; no Python, MLX, PyTorch or ComfyUI in the inference runtime.

High-resolution character illustration, batch generation and masked refinement from local FP16 SDXL checkpoints.

## Performance on M1 Max (32-core GPU, 32 GiB)

<img src="assets/benchmark.png" alt="Illustrious Metal vs stock MLX: 32.85 vs 49.72 seconds; 3.54 vs 23.86 GiB peak physical memory." width="880">

[Benchmark conditions and measurements](docs/ROADMAP.md#unmodified-mlx-baseline)

## Build and generate

Tested on M1 Max. Requires macOS on Apple Silicon, Rust/Cargo, and a local compatible FP16 SDXL checkpoint. Other hardware and checkpoint families have not been validated. Xcode Command Line Tools may be needed for Rust linking.

```sh
cargo build --release --locked
bash scripts/fetch-tokenizer.sh
mkdir -p output
target/release/illustrious-metal render \
  /path/to/model.safetensors profile.json 1024 1536 output/portrait \
  --tokenizer assets/clip-tokenizer --preset stream --direct-weight-read \
  --steps 10 --sampler dpmpp_2m --scheduler karras --cfg 6 --seed 607312 \
  --vae-norm-fused --vae-residual-fused --vae-wg-up --vae-wg4 --wg-aligned
```

The tokenizer script downloads two pinned CLIP tokenizer files, verifies SHA-256 and does not install Python. Obtain checkpoint files separately under their own terms. The CLI writes PNG, float32 latent, initial noise and JSON measurements.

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

Kohya FP16 U-Net LoRA weights can be merged offline using `merge-lora BASE ADAPTER OUTPUT STRENGTH`. The source checkpoint remains unchanged; unsupported tensor formats fail rather than silently disappearing. See `--help-kernels` for experimental kernel controls. Explicit options override preset defaults. Unknown or duplicate options and missing values are rejected; use `--prompt=VALUE` for a value beginning with `--`. All batch requests are validated before checkpoint/GPU setup. Benchmarks and diagnostic commands use the same executable. Operand capture is opt-in through the `ILLUSTRIOUS_*_CAPTURE_DIR` environment variables; normal rendering does not write these dumps.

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

A compilable example is available in [examples/generate.rs](examples/generate.rs). The offline adapter merge is also available as `merge_lora`.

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
- `src/lora.rs`: offline adapter merging.
- `src/diagnostics.rs`, `microbench.rs`: raw tensor diagnostics and kernel benchmarks using the same engine.

## Development status

See the [roadmap](docs/ROADMAP.md) for performance and artistic-control work.

## License

[MIT](LICENSE). [Third-party notices](third-party/NOTICE.md). Model weights and tokenizer assets are acquired separately under their own terms.
