// Independent native txt2img orchestration. Scaled SDXL latent, Euler ancestral.
// Explicit noise files permit comparison without assuming equal backend RNG.
use crate::editing::Mask;
use crate::model::Model;
use crate::request::RenderRequest;
use crate::sampling::{dpmpp_update, Rng, Sampler, Scheduler};
use crate::util::raw;
use crate::{sampling, text, vae};
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::collections::HashMap;
use std::time::Instant;
/// Generated RGB8 image and scaled NHWC latent, with the actual initial noise.
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    /// Scaled NHWC latent, at inference (crop) resolution divided by eight.
    pub latent: Vec<f32>,
    pub latent_width: usize,
    pub latent_height: usize,
    pub initial_noise: Vec<f32>,
    pub metrics: serde_json::Value,
}

/// Progress from a generation. The slices are valid for the duration of the callback.
pub enum RenderEvent<'a> {
    InitialNoise(&'a [f32]),
    Latent {
        step: usize,
        values: &'a [f32],
    },
    Progress {
        step: usize,
        total: usize,
        seconds: f64,
        submitted_only: bool,
        metrics: &'a serde_json::Value,
    },
}
fn reuse_deep(step: usize, steps: usize, interval: usize) -> bool {
    interval > 1 && step >= 2 && step + 2 < steps && (step - 2) % interval != 0
}
pub fn run(
    model: &Model,
    request: &RenderRequest,
    checkpoint: &str,
    start: Instant,
    batch: Option<(usize, usize, f64)>,
    mut condition_cache: Option<&mut text::ConditionCache>,
    emit: &mut impl FnMut(RenderEvent<'_>) -> Result<()>,
) -> Result<Image> {
    let cached_before = model.weights.cached_bytes();
    let (canvas_w, canvas_h) = (request.width, request.height);
    let region = request.region;
    let (w, h) = region.map(|r| (r.w, r.h)).unwrap_or((canvas_w, canvas_h));
    let n = w / 8 * h / 8 * 4;
    let steps = request.steps;
    let seed = request.seed;
    let cfg = request.cfg;
    let cfg_end = request.cfg_end;
    let prompt = request.prompt.as_str();
    let negative = request.negative.as_str();
    let tokenizer = request.tokenizer.as_str();
    model.g.begin_phase()?;
    let text_start = Instant::now();
    let guided = cfg != 1. || cfg_end != 1.;
    let negative_key = guided.then_some(negative);
    let cached = condition_cache
        .as_ref()
        .and_then(|c| c.get(tokenizer, prompt, negative_key));
    let text_cache_hit = request.conditioning.is_none() && cached.is_some();
    model.state.conditioning_size.set(request.conditioning_size);
    let (encoded, tokenizer_time, text_time) = if let Some(c) = &request.conditioning {
        (c.clone(), 0., 0.)
    } else if let Some(c) = cached {
        (c, 0., text_start.elapsed().as_secs_f64())
    } else {
        let tok = text::Tokenizer::new(tokenizer)?;
        let tokenizer_time = text_start.elapsed().as_secs_f64();
        let t = Instant::now();
        let c = text::EncodedConditions::encode(model, &tok, prompt, negative_key)?;
        let text_time = t.elapsed().as_secs_f64();
        if let Some(cache) = condition_cache.as_mut() {
            cache.put(tokenizer, prompt, negative_key, c.clone());
        }
        (c, tokenizer_time, text_time)
    };
    let text_total = text_start.elapsed().as_secs_f64();
    let text::EncodedConditions { pos, neg, chunks } = encoded;
    let text_peak = model.g.phase_peak_bytes();
    model.weights.clear_weights();
    model.g.clear_scratch()?;
    let sampler = request.sampler;
    let scheduler = request.scheduler;
    let schedule_path = request.schedule_path.as_deref();
    let (sigmas, times) = (&request.sigmas, &request.times);
    let init = request.init.as_deref();
    let mask_path = request.mask_path.as_deref();
    let mask = if let (Some(p), Some(r)) = (mask_path, region) {
        let src = vae::read_png(p, canvas_w, canvas_h)?;
        r.validate_mask(&src, canvas_w)?;
        Some(Mask::from_rgb(&r.crop(&src, canvas_w), w, h))
    } else {
        mask_path.map(|p| Mask::load(p, w, h)).transpose()?
    };

    let strength = request.strength;
    model.g.begin_phase()?;
    let encode_start = Instant::now();
    let mut full_canvas = None;
    let original = if let Some(path) = init {
        let src = vae::read_png(path, canvas_w, canvas_h)?;
        if let Some(r) = region {
            let crop = r.crop(&src, canvas_w);
            full_canvas = Some(
                src.into_iter()
                    .map(|v| ((v * 0.5 + 0.5) * 255.).round() as u8)
                    .collect::<Vec<_>>(),
            );
            Some(crop)
        } else {
            Some(src)
        }
    } else {
        None
    };
    let init_latent = request.init_latent.as_deref();
    let clean = if original.is_some() || init_latent.is_some() {
        let latent = if let Some(path) = init_latent {
            let src = raw(path)?;
            ensure!(
                src.len() == canvas_w / 8 * (canvas_h / 8) * 4 && src.iter().all(|v| v.is_finite()),
                "init latent full canvas NHWC f32 shape/finite"
            );
            if let Some(r) = region {
                let stride = canvas_w / 8 * 4;
                let mut dst = Vec::with_capacity(n);
                for y in r.y / 8..(r.y + r.h) / 8 {
                    let i = y * stride + r.x / 8 * 4;
                    dst.extend_from_slice(&src[i..i + r.w / 8 * 4]);
                }
                dst
            } else {
                src
            }
        } else {
            model.encode_mean(original.as_ref().context("init image")?, h, w)?
        };
        model.weights.clear_weights();
        model.g.clear_scratch()?;
        Some(latent)
    } else {
        None
    };
    let encode_seconds = if clean.is_some() {
        encode_start.elapsed().as_secs_f64()
    } else {
        0.
    };
    let encode_peak = if clean.is_some() {
        model.g.phase_peak_bytes()
    } else {
        0
    };
    let requested_steps = steps;
    let steps = times.len();
    let cache_interval = request.cache_interval;
    let cfg_skip = &request.cfg_skip;
    let spatial_steps = &request.spatial_steps;
    let ffn_steps = &request.ffn_steps;
    let merge_group = request.merge_group;
    let merge_steps = &request.merge_steps;
    let spatial_threshold = request.spatial_threshold;
    let mut ffn_blocks_reused = 0;
    model.state.deep_enabled.set(cache_interval > 1);
    model.state.deep_feature.borrow_mut().take();
    model.state.ffn_merge_rows.set(0);
    model.state.spatial_threshold.set(spatial_threshold);
    model.state.spatial_inputs.borrow_mut().clear();
    model.state.spatial_cache.borrow_mut().clear();
    let mut spatial_log = Vec::new();
    let mut spatial_hits = 0;
    let mut spatial_blocks_reused = 0;
    let mut cfg_delta: Option<Vec<f32>> = None;
    let mut cfg_reused = 0;
    let mut cache_hits = 0;

    let mut rng = Rng(seed);
    let noise = if let Some(p) = request.initial_noise.as_deref() {
        raw(p)?
    } else {
        rng.noise(n)
    };
    ensure!(
        noise.len() == n && noise.iter().all(|v| v.is_finite()),
        "initial noise shape/finite"
    );
    let additional = request.ancestral_noise.as_deref().map(raw).transpose()?;
    if let Some(ref z) = additional {
        ensure!(
            z.len() == n * (steps - 1) && z.iter().all(|v| v.is_finite()),
            "ancestral noise shape/finite"
        );
    }
    let mut x: Vec<f32> = if let Some(ref clean) = clean {
        // ComfyUI EPS full-denoise convention for standalone latent input;
        // preserve the original image-edit convention and partial schedules.
        let noise_scale = if init.is_none() && sigmas[0] >= 14.61464 * 0.999 {
            (1. + sigmas[0] * sigmas[0]).sqrt()
        } else {
            sigmas[0]
        };
        clean
            .iter()
            .zip(&noise)
            .map(|(v, z)| v + z * noise_scale)
            .collect()
    } else {
        noise
            .iter()
            .map(|v| {
                v * if schedule_path.is_none()
                    && scheduler == Scheduler::Trailing
                    && sampler == Sampler::Euler
                {
                    sigmas[0]
                } else {
                    (1. + sigmas[0] * sigmas[0]).sqrt()
                }
            })
            .collect()
    };
    let gpu_sampling = request.gpu_sampling;
    let checkpoint_every = request.checkpoint_every;
    let mut gpu_sampler = gpu_sampling
        .then(|| sampling::GpuSampler::new(model.g, &x, h / 8, w / 8))
        .transpose()?;
    emit(RenderEvent::InitialNoise(&noise))?;
    let mut step_seconds = Vec::new();
    let mut r = json!({"checkpoint":checkpoint,"size":[w,h],"steps":steps,"requested_steps":requested_steps,"img2img":clean.is_some(),"mask":mask_path,"mask_mode":if mask.is_some(){Some("latent pin + pixel composite")}else{None},"strength":if clean.is_some(){Some(strength)}else{None},"vae_encode_seconds":encode_seconds,"text_peak_bytes":text_peak,"clip_chunks":chunks,"context_tokens":chunks*77,"vae_encode_peak_bytes":encode_peak,"scratch_reuse":model.g.reuse_scratch,"cfg":cfg,"cfg_end":cfg_end,"seed":seed,"prompt":prompt,"negative_prompt":negative,"text_seconds_including_load":text_time,"sampler":sampler.name(),"scheduler":if schedule_path.is_some(){"explicit"}else{scheduler.name()},"schedule_path":schedule_path,"sigmas":sigmas,"timesteps":times,"status":"running"});
    crate::metrics::add_config(&mut r, model);
    r["loras"] = model.weights.lora_report.clone();
    r["text_cache_hit"] = json!(text_cache_hit);
    r["external_conditioning"] = json!(request.conditioning.is_some());
    r["conditioning_size"] = json!(request.conditioning_size);
    r["positive_context_tokens"] = json!(pos.context.len() / 2048);
    r["negative_context_tokens"] = json!(neg.as_ref().map(|n| n.context.len() / 2048));
    r["tokenizer_seconds"] = json!(tokenizer_time);
    r["text_total_seconds"] = json!(text_total);
    r["size"] = json!([canvas_w, canvas_h]);
    r["inference_size"] = json!([w, h]);
    r["region"] = json!(region.map(|r| [r.x, r.y, r.w, r.h]));
    r["init_image"] = json!(init);
    r["init_latent"] = json!(init_latent);
    r["vae_encode_skipped"] = json!(init_latent.is_some());
    model.g.begin_phase()?;
    let t = Instant::now();
    let kernel_before_diffusion = model.g.kernel_gpu.borrow().clone();
    let mut previous_denoised = None;
    for i in 0..steps {
        let spatial_mode = if spatial_steps.contains(&(i + 1)) {
            2
        } else if spatial_steps.contains(&(i + 2)) {
            1
        } else {
            0
        };
        let ffn_mode = if ffn_steps.contains(&(i + 1)) {
            2
        } else if ffn_steps.contains(&(i + 2)) {
            1
        } else {
            0
        };
        model
            .state
            .ffn_merge_group
            .set(if merge_steps.contains(&(i + 1)) {
                merge_group
            } else {
                0
            });
        model.state.ffn_cache_mode.set(ffn_mode);
        model.state.spatial_cache_mode.set(spatial_mode);
        model.state.spatial_decisions.borrow_mut().clear();
        if spatial_mode == 0 && ffn_mode == 0 {
            model.state.spatial_cache.borrow_mut().clear();
            model.state.spatial_inputs.borrow_mut().clear();
        }
        let reuse = reuse_deep(i, steps, cache_interval);
        model.state.deep_reuse.set(reuse);
        if reuse {
            cache_hits += 1;
        }
        let now = Instant::now();
        model.weights.begin_step()?;
        let s = sigmas[i];
        let target = sigmas[i + 1];
        let inv = 1. / (1. + s * s).sqrt();
        let scale = cfg + (cfg_end - cfg) * i as f32 / (steps - 1).max(1) as f32;
        if let Some(ref mut gs) = gpu_sampler {
            let input = gs.normalized(inv)?;
            let (pos_out, neg_out, neg_offset) = if let Some(ref neg) =
                neg.as_ref().filter(|_| scale != 1.)
            {
                if model.options.inference.cfg_batch && pos.context.len() == neg.context.len() {
                    let y = model.unet_pair(
                        &input,
                        &pos.context,
                        &pos.pooled,
                        &neg.context,
                        &neg.pooled,
                        times[i],
                        0,
                    )?;
                    (y.clone(), Some(y), n)
                } else {
                    let p = model.unet(input.clone(), &pos.context, &pos.pooled, times[i], 0)?;
                    let y = model.unet(input, &neg.context, &neg.pooled, times[i], 0)?;
                    (p, Some(y), 0)
                }
            } else {
                (
                    model.unet(input, &pos.context, &pos.pooled, times[i], 0)?,
                    None,
                    0,
                )
            };
            let random = if sampler == Sampler::EulerAncestral && target > 0. {
                Some(if let Some(ref z) = additional {
                    z[i * n..(i + 1) * n].to_vec()
                } else {
                    rng.noise(n)
                })
            } else {
                None
            };
            gs.update(
                &pos_out,
                neg_out.as_ref().map(|v| (v, neg_offset)),
                scale,
                sampler,
                s,
                target,
                if i > 0 { Some(sigmas[i - 1]) } else { None },
                random.as_deref(),
            )?;
        } else {
            let normalized: Vec<f32> = x.iter().map(|v| v * inv).collect();
            let input = model.from_vec(&normalized, h / 8, w / 8, 4)?;
            let eps: Vec<f32> = if cfg_skip.contains(&(i + 1)) {
                let p = model.unet(input, &pos.context, &pos.pooled, times[i], 0)?;
                let p = model.g.read_tensor(&p)?;
                let delta = cfg_delta.as_ref().context("missing exact CFG difference")?;
                cfg_reused += 1;
                p.iter()
                    .zip(delta)
                    .map(|(p, d)| p + (scale - 1.) * d)
                    .collect()
            } else if let Some(ref neg) = neg.as_ref().filter(|_| scale != 1.) {
                if model.options.inference.cfg_batch && pos.context.len() == neg.context.len() {
                    let y = model.unet_pair(
                        &input,
                        &pos.context,
                        &pos.pooled,
                        &neg.context,
                        &neg.pooled,
                        times[i],
                        0,
                    )?;
                    let y = model.g.read_tensor(&y)?;
                    ensure!(y.len() == n * 2, "batched UNet prediction shape");
                    if !cfg_skip.is_empty() {
                        cfg_delta = Some(y[..n].iter().zip(&y[n..]).map(|(p, u)| p - u).collect());
                    }
                    y[..n]
                        .iter()
                        .zip(&y[n..])
                        .map(|(p, y)| y + scale * (p - y))
                        .collect()
                } else {
                    let p = model.unet(input.clone(), &pos.context, &pos.pooled, times[i], 0)?;
                    let p = model.g.read_tensor(&p)?;
                    let y = model.unet(input, &neg.context, &neg.pooled, times[i], 0)?;
                    let y = model.g.read_tensor(&y)?;
                    p.iter().zip(y).map(|(p, y)| y + scale * (p - y)).collect()
                }
            } else {
                let p = model.unet(input, &pos.context, &pos.pooled, times[i], 0)?;
                model.g.read_tensor(&p)?
            };
            ensure!(eps.len() == n, "UNet prediction shape");
            if sampler == Sampler::Dpmpp2m {
                dpmpp_update(
                    &mut x,
                    &eps,
                    s,
                    target,
                    if i > 0 { Some(sigmas[i - 1]) } else { None },
                    &mut previous_denoised,
                );
            } else if sampler == Sampler::Euler {
                for (v, e) in x.iter_mut().zip(&eps) {
                    *v += e * (target - s);
                }
            } else {
                let up = target
                    .min((target * target * (s * s - target * target).max(0.) / (s * s)).sqrt());
                let down = (target * target - up * up).max(0.).sqrt();
                let random = if target > 0. {
                    if let Some(ref z) = additional {
                        z[i * n..(i + 1) * n].to_vec()
                    } else {
                        rng.noise(n)
                    }
                } else {
                    vec![0.; n]
                };
                for j in 0..n {
                    x[j] += eps[j] * (down - s) + random[j] * up;
                }
            }
        }
        model.weights.finish_step()?;
        if let Some(ref m) = mask {
            m.pin(
                &mut x,
                clean.as_ref().context("mask source latent")?,
                &noise,
                target,
            );
        }
        let save_latent =
            i + 1 == steps || (checkpoint_every > 0 && (i + 1) % checkpoint_every == 0);
        if let Some(ref gs) = gpu_sampler {
            if save_latent {
                let values = gs.check()?;
                step_seconds.push(now.elapsed().as_secs_f64());
                emit(RenderEvent::Latent {
                    step: i + 1,
                    values,
                })?;
                if i + 1 == steps {
                    x.copy_from_slice(values);
                }
            } else {
                model.g.submit_recording()?;
                step_seconds.push(now.elapsed().as_secs_f64());
            }
        } else {
            ensure!(
                x.iter().all(|v| v.is_finite()),
                "nonfinite latent at step {i}"
            );
            step_seconds.push(now.elapsed().as_secs_f64());
            if save_latent {
                emit(RenderEvent::Latent {
                    step: i + 1,
                    values: &x,
                })?;
            }
        }
        r["gpu_sampler"] = json!(gpu_sampling);
        r["latent_checkpoint_every"] = json!(checkpoint_every);
        if save_latent {
            r["latent_saved_step"] = json!(i + 1);
        }
        if spatial_mode == 2 {
            let count = if spatial_threshold > 0. {
                let decisions = model.state.spatial_decisions.borrow();
                let count = decisions
                    .iter()
                    .filter(|v| v["reuse"].as_bool() == Some(true))
                    .count();
                spatial_log.push(json!({"step":i+1,"blocks":decisions.clone()}));
                count
            } else {
                6
            };
            spatial_blocks_reused += count;
            if count > 0 {
                spatial_hits += 1;
            }
        }
        if ffn_mode == 2 {
            ffn_blocks_reused += model.state.spatial_cache.borrow().len();
        }
        r["ffn_merge_group"] = json!(merge_group);
        r["ffn_merge_fused"] = json!(model.options.ffn.ffn_merge_fused);
        r["ffn_merge_ranked"] = json!(model.options.ffn.ffn_merge_ranked);
        r["half_spatial_residual"] = json!(model.options.ffn.half_spatial_residual);
        r["spatial_out_fused"] = json!(model.options.ffn.spatial_out_fused);
        r["ffn_merge_steps"] = json!(merge_steps);
        r["ffn_merge_removed_rows"] = json!(model.state.ffn_merge_rows.get());
        r["ffn_reuse"] = json!(ffn_steps);
        r["ffn_blocks_reused"] = json!(ffn_blocks_reused);
        r["spatial_blocks_reused"] = json!(spatial_blocks_reused);
        r["spatial_threshold"] = json!(spatial_threshold);
        r["spatial_decisions"] = json!(spatial_log);
        r["spatial_reuse"] = json!(spatial_steps);
        r["spatial_reuse_hits"] = json!(spatial_hits);
        r["deep_cache_interval"] = json!(cache_interval);
        r["deep_cache_hits"] = json!(cache_hits);
        r["cfg_skip"] = json!(cfg_skip);
        r["cfg_reused"] = json!(cfg_reused);
        r["submitted_steps"] = json!(i + 1);
        if !gpu_sampling || save_latent {
            r["completed_steps"] = json!(i + 1);
        }
        r["step_timing"] = json!(if gpu_sampling && checkpoint_every != 1 {
            "submission between checkpoints; checkpoint includes GPU drain"
        } else {
            "synchronized"
        });
        r["step_seconds"] = json!(step_seconds);
        r["diffusion_peak_bytes"] = json!(model.g.phase_peak_bytes());
        emit(RenderEvent::Progress {
            step: i + 1,
            total: steps,
            seconds: step_seconds[i],
            submitted_only: gpu_sampling && !save_latent,
            metrics: &r,
        })?;
    }
    drop(gpu_sampler);
    r["diffusion_seconds"] = json!(t.elapsed().as_secs_f64());
    r["diffusion_cached_weight_bytes"] = json!(model.weights.cached_bytes());
    r["batch_metrics_through_diffusion"] = model.g.batch_metrics();
    if model.g.kernel_timing {
        let timings = model.g.kernel_gpu.borrow();
        let diffusion: HashMap<_, _> = timings
            .iter()
            .filter_map(|(name, &(count, seconds))| {
                let (old_count, old_seconds) = kernel_before_diffusion
                    .get(name)
                    .copied()
                    .unwrap_or_default();
                (count > old_count)
                    .then(|| (name.clone(), (count - old_count, seconds - old_seconds)))
            })
            .collect();
        r["diffusion_kernel_gpu_seconds"] = json!(diffusion);
    }
    model.state.deep_feature.borrow_mut().take();
    model.state.spatial_cache.borrow_mut().clear();
    model.state.spatial_cache_mode.set(0);
    model.state.ffn_cache_mode.set(0);
    model.state.ffn_merge_group.set(0);
    model.state.spatial_inputs.borrow_mut().clear();
    model.state.spatial_threshold.set(0.);
    model.state.deep_enabled.set(false);
    model.state.deep_reuse.set(false);
    model.weights.clear_weights();
    model.state.kv_cache.borrow_mut().clear();
    model.g.clear_scratch()?;
    model.g.begin_phase()?;
    let t = Instant::now();
    let image = if request.latent_only {
        Vec::new()
    } else {
        let unscaled: Vec<f32> = x.iter().map(|x| x / 0.13025).collect();
        let image = model.decode(model.from_vec(&unscaled, h / 8, w / 8, 4)?)?;
        let image = model.g.read_tensor(&image)?;
        ensure!(image.iter().all(|v| v.is_finite()), "nonfinite image");
        image
    };
    r["latent_only"] = json!(request.latent_only);
    r["vae_wg_up"] = json!(model.options.vae.vae_wg_up);
    r["vae_wg4"] = json!(model.options.vae.vae_wg4);
    r["vae_residual_fused"] = json!(model.options.vae.vae_residual_fused);
    r["vae_norm_fused"] = json!(model.options.vae.vae_norm_fused);
    r["ffn_down_tile"] = json!(model.options.ffn.ffn_down_tile);
    r["qkv_shared"] = json!(model.options.attention.qkv_shared);
    r["attn_jmajor"] = json!(model.options.attention.attn_jmajor);
    r["cross_exact"] = json!(model.options.attention.cross_exact);
    r["wg_aligned"] = json!(model.options.conv.wg_aligned);
    r["vae_seconds"] = json!(if request.latent_only {
        0.
    } else {
        t.elapsed().as_secs_f64()
    });
    r["batch_metrics"] = model.g.batch_metrics();
    r["vae_decode_peak_bytes"] = json!(if request.latent_only {
        0
    } else {
        model.g.phase_peak_bytes()
    });
    let t = Instant::now();
    let mut pix: Vec<u8> = image
        .iter()
        .map(|v| ((v * 0.5 + 0.5).clamp(0., 1.) * 255.).round() as u8)
        .collect();
    if let Some(ref m) = mask {
        m.composite(&mut pix, original.as_ref().context("mask source pixels")?);
    }
    if let Some(r) = region {
        let mut full = full_canvas.take().context("region source")?;
        r.paste(&mut full, &pix, canvas_w);
        pix = full;
    }
    r["pixel_conversion_seconds"] = json!(t.elapsed().as_secs_f64());
    r["total_seconds"] = json!(start.elapsed().as_secs_f64());
    if let Some((index, count, setup_seconds)) = batch {
        r["batch_index"] = json!(index);
        r["batch_size"] = json!(count);
        r["batch_setup_seconds"] = json!(setup_seconds);
        r["keep_weights"] = json!(model.weights.options.keep_weights);
        r["cached_weight_bytes_before"] = json!(cached_before);
        r["cached_weight_bytes_after"] = json!(model.weights.cached_bytes());
    }
    crate::metrics::finish(&mut r, model);
    r["status"] = json!("complete");
    Ok(Image {
        width: canvas_w,
        height: canvas_h,
        rgb: pix,
        latent: x,
        latent_width: w / 8,
        latent_height: h / 8,
        initial_noise: noise,
        metrics: r,
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_refresh_schedule() {
        assert_eq!(
            (0..15)
                .filter(|&i| reuse_deep(i, 15, 2))
                .collect::<Vec<_>>(),
            vec![3, 5, 7, 9, 11]
        );
        assert!((0..15).all(|i| !reuse_deep(i, 15, 1)));
        assert!((0..3).all(|i| !reuse_deep(i, 3, 4)));
    }
}
