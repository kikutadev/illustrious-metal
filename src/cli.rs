//! Command-line option parsing and measured presets.
use crate::args::Options;
use crate::output::FileOutput;
use crate::request::{parse_render_jobs, RenderJob, RenderRequest};
use crate::util::{bytes, footprint, rss};
use crate::{merge_lora, vae, Checkpoint, Session, SessionConfig};
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::fs;
use std::time::Instant;
pub(super) fn run() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() <= 3 && a.last().is_some_and(|x| x == "--help" || x == "-h") {
        println!("Illustrious Metal — local SDXL inference on Apple Silicon\n\nCommands:\n  render CHECKPOINT PROFILE WIDTH HEIGHT OUTPUT_PREFIX --tokenizer DIR\n  render-batch CHECKPOINT JOBS.json --tokenizer DIR\n  encode CHECKPOINT INPUT.png WIDTH HEIGHT OUTPUT_PREFIX\n  vae-io CHECKPOINT encode|decode INPUT_F32 WIDTH HEIGHT COUNT OUTPUT_F32\n  merge-lora BASE ADAPTER OUTPUT STRENGTH\n  inspect-lora BASE ADAPTER [STRENGTH]\n\nGeneration: --preset stream|resident --steps N --sampler euler|euler_ancestral|dpmpp_2m --scheduler normal|karras|ays|trailing --cfg N --seed N --prompt TEXT --negative TEXT\nLoRA: repeat --lora FILE --lora-scale N (default 1) --lora-clip-scale N (defaults to model scale)\nEditing: --init-image PNG --init-latent F32 --strength N --mask PNG --region x,y,w,h\nBatch: --keep-weights --reuse-text\\nLatent output: --latent-only (skip VAE decode and PNG output)\\nExternal SDXL: --conditioning POS.f32 --conditioning-negative NEG.f32 [--conditioning-size H,W,CROP_H,CROP_W,TARGET_H,TARGET_W]\nAdvanced kernel and experimental controls: --help-kernels");

        println!("Diagnostics and benchmarks: microbench, clip, conv, unet, vae");
        return Ok(());
    }
    if a.len() <= 3 && a.last().is_some_and(|x| x == "--help-kernels") {
        println!("Optimization switches: --cfg-batch --batch-grid --fuse-qkv --direct-qkv --half-linear --half-skips --half-norm --half-attention --narrow-gemv --vae-lowmem --gpu-pack --direct-weight-read --weight-read-threads 1..8 --weight-prefetch-mib N --winograd --wg-batch --wg-rows N --wg-tile 2|4 --vae-wg-up --vae-wg4 --vae-residual-fused --vae-norm-fused --wg-aligned --ff-half --gemm-k N --gemm-aligned --attn-half-out --attn-exp2 --qkv-half --qkv-head --qkv-shared --gemm-shape --cross80 --cross-exact --attn-aligned --attn-k 0|32|64 --attn-head --attn-float --attn-vector --attn-jmajor --attn-q 32|64 --ffn-fused --ffn-tile 0..9 --ffn-budget N --ffn-residual --ffn-swizzle 1|2|4 --ffn-split 0|16|32|64 --ffn-down-n 0|32|64 --ffn-down-k 16|32|64 --ffn-down-tile 0|1|2|4|5 --proj-half-norm --proj-residual --half-spatial-residual --spatial-out-fused --proj-n 32|64 --proj-budget N --deep-cache N --arena-mib N --scratch-reuse --vae-compact --flash --flash-fragments --specialized --fragments --kv-cache --resident | --resident-mib N --queue-depth N --batch-commands N --batch-mib N --shared-encoder --dependency-barriers --gpu-timing --kernel-timing --fast-math --attn-rows N. Experimental switches are opt-in; benchmark before choosing defaults.\nSampling experiments: --gpu-sampler --latent-checkpoint-every N --schedule JSON --cfg-skip 6,8 --ffn-reuse 6,8 --ffn-merge-group 4|8 --ffn-merge-steps 7,8 --ffn-merge-fused --ffn-merge-ranked --spatial-reuse 8 --spatial-threshold N");
        return Ok(());
    }
    if a.get(1).map(String::as_str) == Some("inspect-lora") {
        ensure!(
            a.len() == 4 || a.len() == 5,
            "inspect-lora BASE ADAPTER [STRENGTH]"
        );
        let strength = a.get(4).map(|x| x.parse()).transpose()?.unwrap_or(1.0);
        let report = crate::lora::inspect_lora(&a[2], &a[3], strength)?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    if a.get(1).map(String::as_str) == Some("merge-lora") {
        ensure!(a.len() == 6, "merge-lora BASE ADAPTER OUTPUT STRENGTH");
        // SAFETY: user-supplied input checkpoints must remain unchanged during the merge.
        let metrics = unsafe { merge_lora(&a[2], &a[3], &a[4], a[5].parse()?)? };
        println!("{}", serde_json::to_string_pretty(&metrics)?);
        return Ok(());
    }
    let command = a.get(1).context("missing command; see --help")?;

    if command == "vae-io" {
        return crate::vae::io_batch(&a[2..]);
    }
    if command == "unet-server" {
        return crate::unet_server::run(&a[2..]);
    }
    if command == "microbench" {
        return crate::microbench::run(&a);
    }
    let is_batch = command == "render-batch";
    let mode = if is_batch { "render" } else { command.as_str() };
    let product = matches!(mode, "render" | "encode");
    let diagnostic = matches!(mode, "clip" | "conv" | "unet" | "vae");
    ensure!(product || diagnostic, "unknown command {mode}; see --help");
    let positional = if is_batch {
        4
    } else if mode == "clip" {
        6
    } else {
        7
    };
    ensure!(
        a.len() >= positional,
        "missing command arguments; see --help"
    );
    let mut args = Options::parse(&a[positional..])?;
    args.apply_preset(mode)?;
    ensure!(
        args.loras.is_empty() || mode == "render",
        "LoRA requires render or render-batch"
    );
    ensure!(
        !args.has("--latent-only") || mode == "render",
        "latent-only requires render or render-batch"
    );
    ensure!(
        mode == "render"
            || [
                "--conditioning",
                "--conditioning-negative",
                "--conditioning-size"
            ]
            .iter()
            .all(|k| !args.has(k)),
        "external conditioning requires render or render-batch"
    );
    let jobs = if is_batch {
        parse_render_jobs(&fs::read_to_string(&a[3])?)?
    } else if mode == "render" {
        vec![RenderJob::single(&a)?]
    } else {
        Vec::new()
    };
    ensure!(
        !args.has("--reuse-text") || is_batch,
        "--reuse-text requires render-batch"
    );
    let config = SessionConfig::parse(&args, mode, is_batch)?;
    let requests = jobs
        .iter()
        .map(|job| RenderRequest::parse(job, &args, &config.model, config.gpu.fast_math))
        .collect::<Result<Vec<_>>>()?;
    let start = Instant::now();
    // Inference assumes the user-supplied checkpoint remains unchanged.
    let checkpoint = unsafe { Checkpoint::open(&a[2])? };

    let read_threads = config.weights.read_threads;
    let mut session = Session::new(&checkpoint, config)?;
    if mode == "render" {
        let setup_seconds = start.elapsed().as_secs_f64();
        for (i, request) in requests.iter().enumerate() {
            let job_start = if i == 0 { start } else { Instant::now() };
            let output = FileOutput::new(&jobs[i].prefix);
            let image = session.run(
                request,
                job_start,
                is_batch.then_some((i + 1, jobs.len(), if i == 0 { setup_seconds } else { 0. })),
                &mut |event| output.event(event),
            )?;
            output.finish(image, job_start)?;
        }
        return Ok(());
    }
    let model = session.model();
    let g = model.g;
    if mode == "encode" {
        ensure!(
            a.len() >= 7,
            "encode CHECKPOINT INPUT.png WIDTH HEIGHT OUTPUT_PREFIX"
        );
        let w: usize = a[4].parse()?;
        let h: usize = a[5].parse()?;
        ensure!(
            w >= 256 && h >= 256 && w <= 2048 && h <= 2048 && w % 32 == 0 && h % 32 == 0,
            "encode image dimensions"
        );
        let rgb = vae::read_png(&a[3], w, h)?;
        let t = Instant::now();
        let latent = model.encode_mean(&rgb, h, w)?;
        fs::write(format!("{}.f32", a[6]), bytes(&latent))?;
        let r = json!({"mode":"encode","size":[w,h],"latent_size":[w/8,h/8,4],"compute_seconds":t.elapsed().as_secs_f64(),"total_seconds":start.elapsed().as_secs_f64(),"sampled_metal_allocated_peak_bytes":g.peak_bytes(),"physical_footprint_lifetime_peak_bytes":footprint(),"rss_peak_bytes":rss(),"posterior":"mean","scale":0.13025});
        fs::write(format!("{}.json", a[6]), serde_json::to_vec_pretty(&r)?)?;
        println!("{r}");
        return Ok(());
    }
    crate::diagnostics::run(&model, &a, &args, start, read_threads)
}
