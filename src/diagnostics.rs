//! Raw tensor and per-stage benchmarks.
use crate::args::Options;
use crate::model::Model;
use crate::text;
use crate::util::{bytes, footprint, raw, rss};
use anyhow::{bail, ensure, Context, Result};
use serde_json::json;
use std::{fs, time::Instant};

pub(crate) fn run(
    model: &Model<'_>,
    a: &[String],
    args: &Options,
    start: Instant,
    read_threads: usize,
) -> Result<()> {
    let g = model.g;
    let mode = &a[1];
    if mode == "clip" {
        let profile: serde_json::Value = serde_json::from_slice(&fs::read(&a[3])?)?;
        let tok = text::Tokenizer::new(&a[4])?;
        let t = Instant::now();
        for (name, key) in [("positive", "prompt"), ("negative", "negative_prompt")] {
            let cond = model.text(&tok, profile[key].as_str().context("prompt")?)?;
            fs::write(format!("{}-{name}-context.f32", a[5]), bytes(&cond.context))?;
            fs::write(format!("{}-{name}-pooled.f32", a[5]), bytes(&cond.pooled))?;
            fs::write(
                format!("{}-{name}-ids.json", a[5]),
                serde_json::to_vec(&json!({"l":cond.ids_l,"g":cond.ids_g}))?,
            )?;
        }
        let r = json!({"mode":"clip","compute_seconds":t.elapsed().as_secs_f64(),"total_seconds":start.elapsed().as_secs_f64(),"sampled_metal_allocated_peak_bytes":g.peak_bytes(),"rss_peak_bytes":rss(),"physical_footprint_lifetime_peak_bytes":footprint(),"resident":model.weights.options.resident});
        fs::write(format!("{}.json", a[5]), serde_json::to_vec_pretty(&r)?)?;
        println!("{r}");
        return Ok(());
    }
    ensure!(a.len() >= 7, "missing arguments");
    let w: usize = a[4].parse()?;
    let h: usize = a[5].parse()?;
    ensure!(w > 0 && h > 0 && w <= 256 && h <= 256, "latent dimensions");
    let mut input = raw(&a[3])?;
    ensure!(input.len() == h * w * 4, "input dimensions");
    if mode == "vae" {
        for x in &mut input {
            *x /= 0.13025;
        }
    }
    let x = g.upload(&input, h, w, 4)?;
    drop(input);
    let setup = start.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut repeat_seconds = Vec::new();
    let mut merge_trials = Vec::new();
    let y = match mode.as_str() {
        "unet" => {
            let ctx = raw(args.required("--context")?)?;
            let pool = raw(args.required("--pooled")?)?;
            let time = args.required("--timestep")?.parse()?;
            {
                let repeat = args.num("--repeat", 1)?;
                ensure!(repeat > 0 && repeat <= 10, "repeat");
                let mut output = None;
                let paired: Vec<usize> = args
                    .get("--ffn-merge-trials")
                    .map(|v| {
                        v.split(',')
                            .map(|v| v.parse::<usize>().map_err(anyhow::Error::from))
                            .collect::<Result<Vec<_>>>()
                    })
                    .transpose()?
                    .unwrap_or_default();
                ensure!(
                    paired.is_empty()
                        || (paired.len() == repeat
                            && paired.iter().all(|v| [0, 4, 8].contains(v))
                            && model.options.ffn.ff_half
                            && model.options.ffn.ffn_fused
                            && model.options.inference.cfg_batch),
                    "merge trials require repeat count and fused half CFG"
                );
                for trial in 0..repeat {
                    model
                        .state
                        .ffn_merge_group
                        .set(paired.get(trial).copied().unwrap_or(0));
                    model.state.ffn_merge_rows.set(0);
                    let t = Instant::now();
                    output = Some(if model.options.inference.cfg_batch {
                        let neg = raw(args.required("--context-negative")?)?;
                        let np = raw(args.required("--pooled-negative")?)?;
                        model.unet_pair(
                            &x,
                            &ctx,
                            &pool,
                            &neg,
                            &np,
                            time,
                            args.num("--stop-after", 0)?,
                        )?
                    } else {
                        model.unet(x.clone(), &ctx, &pool, time, args.num("--stop-after", 0)?)?
                    });
                    g.flush()?;
                    repeat_seconds.push(t.elapsed().as_secs_f64());
                    if !paired.is_empty() {
                        let z = output.as_ref().unwrap();
                        let raw = g.read_tensor(z)?;
                        ensure!(raw.iter().all(|v| v.is_finite()), "nonfinite merge trial");
                        fs::write(format!("{}-trial{trial}.f32", a[6]), bytes(&raw))?;
                        merge_trials.push(json!({"group":paired[trial],"seconds":repeat_seconds.last().unwrap(),"removed_rows":model.state. ffn_merge_rows.get()}));
                    }
                    eprintln!("U-Net elapsed {:.3}s", repeat_seconds.last().unwrap());
                }
                output.unwrap()
            }
        }
        "conv" => model.conv(&x, "model.diffusion_model.input_blocks.0.0", 1, 1, 1)?,
        "vae" => model.decode(x)?,
        _ => bail!("unknown mode"),
    };
    g.flush()?;
    let seconds = t.elapsed().as_secs_f64();
    let out = g.read_tensor(&y)?;
    ensure!(out.iter().all(|x| x.is_finite()), "nonfinite result");
    fs::write(format!("{}.f32", a[6]), bytes(&out))?;
    if mode == "vae" {
        let pix: Vec<u8> = out
            .iter()
            .map(|v| ((v / 2. + 0.5).clamp(0., 1.) * 255.).round() as u8)
            .collect();
        let f = fs::File::create(format!("{}.png", a[6]))?;
        let mut e = png::Encoder::new(f, y.w as u32, y.h as u32);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        e.write_header()?.write_image_data(&pix)?;
    }
    let io = model.weights.metrics();
    let r = json!({"mode":mode,"direct_weight_read":model.weights.options.direct,"direct_read_bytes":io["direct_read_bytes"],"direct_read_calls":io["direct_read_calls"],"direct_read_seconds":io["direct_read_seconds"],"weight_copy_seconds":io["weight_copy_seconds"],"weight_copy_bytes":io["weight_copy_bytes"],"device":g.device().name(),"size":[y.w,y.h/(if mode=="unet"&&model.options.inference.cfg_batch{2}else{1}),y.c],"output_batch":if mode=="unet"&&model.options.inference.cfg_batch{2}else{1},"setup_seconds":setup,"compute_seconds":seconds,"host_wait_seconds":g.gpu_seconds.get(),"gpu_command_elapsed_sum_seconds":if g.gpu_timing{Some(g.gpu_elapsed.get())}else{None},"gpu_timed_buffers":g.gpu_timed.get(),"kernel_gpu_seconds":*g.kernel_gpu.borrow(),"fast_math":g.fast_math,"queue_depth":g.queue_depth,"command_buffers":g.dispatch_count.get(),"compute_encoders":g.encoder_count.get(),"shared_encoder":g.shared_encoder,"batch_commands":g.batch_commands,"scratch_reuse":g.reuse_scratch,"run_calls":g.run_count.get(),"total_seconds":start.elapsed().as_secs_f64(),"sampled_metal_allocated_peak_bytes":g.peak_bytes(),"rss_peak_bytes":rss(),"physical_footprint_lifetime_peak_bytes":footprint(),"direct":model.options.compute.direct,"resident":model.weights.options.resident,"resident_limit_bytes":model.weights.options.resident_limit,"cached_weight_bytes":model.weights.cached_bytes(),"flash":model.options.attention.flash,"specialized":model.options.compute.specialized,"fragments":model.options.compute.fragments,"wide":model.options.compute.wide,"packed":model.options.compute.packed,"flash_fragments":model.options.attention.flash_fragments,"vae_compact":model.options.vae.vae_compact,"cfg_batch":model.options.inference.cfg_batch,"fuse_qkv":model.options.attention.fuse_qkv,"half_linear":model.options.compute.half_linear,"direct_qkv":model.options.attention.direct_qkv,"batch_grid":model.options.compute.batch_grid,"half_skips":model.options.inference.half_skips,"half_norm":model.options.inference.half_norm,"half_attention":model.options.attention.half_attention,"narrow_gemv":model.options.compute.narrow_gemv,"vae_lowmem":model.options.vae.vae_lowmem,"gpu_pack":model.options.compute.gpu_pack,"winograd":model.options.conv.winograd,"wg_batch":model.options.conv.wg_batch,"wg_rows":model.options.conv.wg_rows,"wg_tile":model.options.conv.wg_tile,"ff_half":model.options.ffn.ff_half,"gemm_k":model.options.compute.gemm_k,"gemm_aligned":model.options.compute.gemm_aligned,"attn_half_out":model.options.attention.attn_half_out,"attn_exp2":model.options.attention.attn_exp2,"qkv_half":model.options.attention.qkv_half,"gemm_shape":model.options.compute.gemm_shape,"cross80":model.options.attention.cross80,"attn_aligned":model.options.attention.attn_aligned,"attn_k":model.options.attention.attn_k,"attn_head":model.options.attention.attn_head,"attn_float":model.options.attention.attn_float,"attn_vector":model.options.attention.attn_vector,"attn_q":model.options.attention.attn_q,"ffn_fused":model.options.ffn.ffn_fused,"ffn_tile":model.options.ffn.ffn_tile,"ffn_budget":model.options.ffn.ffn_budget,"ffn_residual":model.options.ffn.ffn_residual,"ffn_swizzle":model.options.ffn.ffn_swizzle,"ffn_split":model.options.ffn.ffn_split,"ffn_down_n":model.options.ffn.ffn_down_n,"ffn_down_k":model.options.ffn.ffn_down_k,"proj_half_norm":model.options.ffn.proj_half_norm,"proj_residual":model.options.ffn.proj_residual,"proj_n":model.options.ffn.proj_n,"qkv_head":model.options.attention.qkv_head,"proj_budget":model.options.ffn.proj_budget,"arena_limit_bytes":g.arena_limit(),"arena_hits":g.arena_hits(),"arena_misses":g.arena_misses(),"kv_cache":model.options.attention.kv,"repeat_seconds":repeat_seconds,"tile":model.options.compute.tile,"chunk":model.options.compute.chunk,"mac_budget":model.options.compute.mac_budget,"attention_rows":model.options.attention.attn_rows,"profile":*g.profile.borrow(),"activation_precision":if model.options.inference.half_skips{"f16 saved skips; otherwise f32 storage except optional half-norm; f16 tiled operands, f32 accumulation"}else if model.options.inference.half_norm{"f16 norm-to-conv edges; otherwise f32 storage; f16 tiled operands, f32 accumulation"}else{"f32 storage, f16 operands for tiled GEMM, f32 accumulation"}});
    let mut r = r;
    r["ffn_merge_trials"] = json!(merge_trials);
    r["ffn_merge_fused"] = json!(model.options.ffn.ffn_merge_fused);
    r["ffn_merge_ranked"] = json!(model.options.ffn.ffn_merge_ranked);
    r["half_spatial_residual"] = json!(model.options.ffn.half_spatial_residual);
    r["vae_wg_up"] = json!(model.options.vae.vae_wg_up);
    r["vae_wg4"] = json!(model.options.vae.vae_wg4);
    r["vae_residual_fused"] = json!(model.options.vae.vae_residual_fused);
    r["vae_norm_fused"] = json!(model.options.vae.vae_norm_fused);
    r["weight_read_threads"] = json!(read_threads);
    r["ffn_down_tile"] = json!(model.options.ffn.ffn_down_tile);
    r["wg_aligned"] = json!(model.options.conv.wg_aligned);
    r["spatial_out_fused"] = json!(model.options.ffn.spatial_out_fused);
    fs::write(format!("{}.json", a[6]), serde_json::to_vec_pretty(&r)?)?;
    println!("{r}");
    Ok(())
}
