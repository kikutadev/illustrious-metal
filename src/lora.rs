// Native SDXL Kohya LoRA folding, shared by sessions and explicit offline merge.
use crate::gpu::Gpu;
use crate::util::{footprint, rss};
use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
#[cfg(test)]
use safetensors::tensor::TensorView;
#[cfg(test)]
use safetensors::Dtype;
use safetensors::SafeTensors;
use serde_json::json;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::time::Instant;

mod fold;
mod plan;
#[cfg(test)]
use fold::fold_buffer;
use fold::fold_jobs;
#[cfg(test)]
use fold::fold_weight;
#[cfg(test)]
use plan::{adapter_alias, alias, scale, Delta};
use plan::{adapter_jobs, adapter_jobs_with_aliases, checkpoint_aliases, MergeJob};

/// A private, file-backed overlay. Clean file pages can be reclaimed; only
/// the current merge's working buffers need anonymous memory.
pub(crate) struct AdapterOverlay {
    file: Option<fs::File>,
    mapping: Option<Mmap>,
    ranges: HashMap<String, std::ops::Range<usize>>,
}
impl AdapterOverlay {
    pub(crate) fn get(&self, key: &str) -> Option<&[u8]> {
        self.mapping.as_ref()?.get(self.ranges.get(key)?.clone())
    }
    pub(crate) fn source(&self, data: &[u8]) -> Option<(&fs::File, u64)> {
        let map = self.mapping.as_ref()?;
        let offset = (data.as_ptr() as usize).checked_sub(map.as_ptr() as usize)?;
        if offset.checked_add(data.len())? <= map.len() {
            Some((self.file.as_ref()?, offset as u64))
        } else {
            None
        }
    }
    pub(crate) fn file(&self) -> Option<&fs::File> {
        self.file.as_ref()
    }
    pub(crate) fn bytes(&self) -> usize {
        self.mapping.as_ref().map_or(0, |m| m.len())
    }
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }
}

/// Fold only targeted weights into a session-owned overlay. Each adapter is
/// applied in CLI order with FP32 accumulation and FP16 rounding per adapter.
/// The checkpoint mapping is never written and unchanged weights still stream.
pub(crate) fn fold_adapters(
    g: &Gpu,
    st: &SafeTensors<'_>,
    specs: &[(String, f32, f32)],
    load: impl Fn(&[u8]) -> Result<metal::Buffer>,
) -> Result<(AdapterOverlay, serde_json::Value)> {
    let mut overlay = AdapterOverlay {
        file: None,
        mapping: None,
        ranges: HashMap::new(),
    };
    if specs.is_empty() {
        return Ok((overlay, json!([])));
    }
    let aliases = checkpoint_aliases(st)?;
    // Keep immutable adapter maps alive while plans borrow their slices.
    let maps = specs
        .iter()
        .map(|(path, _, _)| -> Result<Mmap> { Ok(unsafe { Mmap::map(&fs::File::open(path)?)? }) })
        .collect::<Result<Vec<_>>>()?;
    let mut grouped: std::collections::BTreeMap<usize, Vec<MergeJob<'_, '_>>> = Default::default();
    let mut reports = Vec::new();
    for ((path, strength, clip_strength), map) in specs.iter().zip(&maps) {
        let ad = SafeTensors::deserialize(map)?;
        let jobs = adapter_jobs_with_aliases(st, &ad, (*strength, *clip_strength), &aliases)?;
        let count = jobs.len();
        let mut inactive = 0;
        for job in jobs {
            // WAI v17 stores NaNs in the unused final CLIP-L layer.
            if job
                .key
                .starts_with("conditioner.embedders.0.transformer.text_model.encoder.layers.11.")
            {
                inactive += 1;
                continue;
            }
            if job.s == 0. {
                continue;
            }
            let full = st.tensor(&job.key)?;
            grouped
                .entry(full.data().as_ptr() as usize)
                .or_default()
                .push(job);
        }
        reports.push(json!({"path":path,"scale":strength,"clip_scale":clip_strength,"targets":count,"inactive_clip_l_targets":inactive}));
    }
    if !grouped.is_empty() {
        let file = tempfile::tempfile()?;
        let mut end = 0usize;
        for jobs in grouped.into_values() {
            let key = &jobs[0].key;
            let full = st.tensor(key)?;
            let start = end;
            end = end
                .checked_add(full.data().len())
                .context("overlay too large")?;
            objc::rc::autoreleasepool(|| -> Result<()> {
                let buffer = load(full.data())?;
                fold_jobs(g, &buffer, full.data(), &jobs)
                    .with_context(|| format!("fold stacked adapters, target {key}"))?;
                // Only the final rounded tensor is written. Untouched slices
                // still contain the original checkpoint words.
                let raw = unsafe {
                    std::slice::from_raw_parts(buffer.contents().cast::<u8>(), full.data().len())
                };
                file.write_all_at(raw, start as u64)?;
                Ok(())
            })?;
            overlay.ranges.insert(key.clone(), start..end);
        }
        overlay.file = Some(file);
    }
    if let Some(file) = &overlay.file {
        // write_all_at completed synchronously. Mapping observes the same file's
        // coherent page cache; no durability sync is needed for an unlinked cache.
        // Private anonymous temporary file; no writes after the map is created.
        overlay.mapping = Some(unsafe { Mmap::map(file)? });
    }
    Ok((overlay, json!(reports)))
}

/// Validate every adapter tensor against the exact checkpoint without a GPU or merge.
pub(crate) fn inspect_lora(
    base_path: &str,
    adapter_path: &str,
    strength: f32,
) -> Result<serde_json::Value> {
    let base_file = fs::File::open(base_path)?;
    let adapter_file = fs::File::open(adapter_path)?;
    // As with inference, both input files must remain immutable while mapped.
    let base = unsafe { Mmap::map(&base_file)? };
    let adapter = unsafe { Mmap::map(&adapter_file)? };
    let st = SafeTensors::deserialize(&base)?;
    let ad = SafeTensors::deserialize(&adapter)?;
    let jobs = adapter_jobs(&st, &ad, (strength, strength))?;
    let mut unet = 0;
    let mut clip_l = 0;
    let mut clip_g = 0;
    for MergeJob { key: target, .. } in &jobs {
        if target.starts_with("model.diffusion_model.") {
            unet += 1;
        } else if target.starts_with("conditioner.embedders.0.") {
            clip_l += 1;
        } else if target.starts_with("conditioner.embedders.1.") {
            clip_g += 1;
        }
    }
    Ok(json!({
        "adapter_tensors": ad.names().len(),
        "targets": jobs.len(),
        "locon_targets": jobs.iter().filter(|j| j.format()=="locon").count(),
        "formats": jobs.iter().fold(std::collections::BTreeMap::<&str,usize>::new(), |mut m,j| { *m.entry(j.format()).or_default()+=1; m }),
        "unet_targets": unet,
        "clip_l_targets": clip_l,
        "clip_g_targets": clip_g,
        "min_rank": jobs.iter().filter(|j|j.r!=0).map(|j| j.r).min(),
        "max_rank": jobs.iter().filter(|j|j.r!=0).map(|j| j.r).max(),
        "strength": strength,
        "validation": "tensor_mapping_shapes_dtypes_alpha_only"
    }))
}

/// Merge a supported Kohya SDXL LoRA into a new FP16 checkpoint.
/// The destination must not exist. The input files are never modified.
///
/// # Safety
/// The base and adapter files must remain immutable during the merge, including
/// by other processes, because the implementation uses memory-mapped input.
pub unsafe fn merge_lora(
    base_path: &str,
    adapter_path: &str,
    output_path: &str,
    strength: f32,
) -> Result<serde_json::Value> {
    let start = Instant::now();
    ensure!(strength.is_finite(), "nonfinite strength");
    let base_file = fs::File::open(base_path)?;
    let base = unsafe { Mmap::map(&base_file)? };
    let st = SafeTensors::deserialize(&base)?;
    let adapter_file = fs::File::open(adapter_path)?;
    let am = unsafe { Mmap::map(&adapter_file)? };
    let ad = SafeTensors::deserialize(&am)?;
    let jobs = adapter_jobs(&st, &ad, (strength, strength))?;
    let out = std::path::Path::new(output_path);
    ensure!(!out.exists(), "output exists");
    let temp = out.with_extension("safetensors.partial");
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = (|| -> Result<serde_json::Value> {
        // Retain the original safetensors header, all other tensors, and offsets.
        std::io::copy(&mut &base[..], &mut file)?;
        let g = Gpu::new(crate::gpu::GpuConfig::default())?;
        let t = Instant::now();
        let mut patched = 0u64;
        for job in &jobs {
            let data = job.w.data();
            let offset = data.as_ptr() as usize - base.as_ptr() as usize;
            if job.s == 0. {
                continue;
            }
            patched += objc::rc::autoreleasepool(|| -> Result<u64> {
                let buffer = g.data(data);
                fold_jobs(&g, &buffer, data, std::slice::from_ref(job))?;
                let raw = unsafe {
                    std::slice::from_raw_parts(buffer.contents().cast::<u8>(), data.len())
                };
                file.write_all_at(raw, offset as u64)?;
                Ok(raw.len() as u64)
            })
            .with_context(|| format!("fold {}", job.key))?;
        }
        file.flush()?;
        file.sync_all()?;
        Ok(
            json!({"base":base_path,"adapter":adapter_path,"output":output_path,"strength":strength,"merged_tensors":jobs.len(),"patched_bytes":patched,"output_bytes":base.len(),"metal_peak_bytes":g.peak_bytes(),"rss_peak_bytes":rss(),"physical_footprint_lifetime_peak_bytes":footprint(),"merge_seconds":t.elapsed().as_secs_f64(),"total_seconds":start.elapsed().as_secs_f64()}),
        )
    })();
    drop(file);
    match result {
        Ok(r) => {
            if let Err(e) = fs::hard_link(&temp, out) {
                fs::remove_file(&temp)?;
                return Err(e.into());
            }
            fs::remove_file(&temp)?;
            Ok(r)
        }
        Err(e) => {
            fs::remove_file(&temp)?;
            Err(e)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conflicting_checkpoint_aliases_are_rejected() -> Result<()> {
        use safetensors::tensor::serialize;
        let weight = [0u8; 2];
        let view = || TensorView::new(Dtype::F16, vec![1, 1], &weight);
        let valid = serialize(
            [("model.diffusion_model.input_blocks.0.0.weight", view()?)],
            None,
        )?;
        let st = SafeTensors::deserialize(&valid)?;
        let aliases = checkpoint_aliases(&st)?;
        assert_eq!(
            aliases["lora_unet_conv_in"].0,
            "model.diffusion_model.input_blocks.0.0.weight"
        );
        let invalid = serialize(
            [
                ("model.diffusion_model.input_blocks.0.0.weight", view()?),
                ("model.diffusion_model.conv_in.weight", view()?),
            ],
            None,
        )?;
        let st = SafeTensors::deserialize(&invalid)?;
        assert!(checkpoint_aliases(&st)
            .unwrap_err()
            .to_string()
            .contains("ambiguous alias"));
        Ok(())
    }
    #[test]
    fn merge_partial_tiles_matches_cpu_and_preserves_inputs() -> Result<()> {
        use safetensors::tensor::serialize;
        struct Temp(std::path::PathBuf);
        impl Drop for Temp {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let d = Temp(std::env::temp_dir().join(format!(
                "illustrious-lora-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_nanos()
            )));
        fs::create_dir(&d.0)?;
        let (o, i, r) = (65, 67, 3);
        let w: Vec<_> = (0..o * i).map(|v| ((v % 9) as f32 - 4.) / 8.).collect();
        let up: Vec<_> = (0..o * r).map(|v| ((v % 5) as f32 - 2.) / 4.).collect();
        let dn: Vec<_> = (0..r * i).map(|v| ((v % 7) as f32 - 3.) / 4.).collect();
        let half_bytes = |v: &[f32]| {
            v.iter()
                .flat_map(|&x| half::f16::from_f32(x).to_bits().to_le_bytes())
                .collect::<Vec<_>>()
        };
        let (wb, ub, db, unchanged) = (
            half_bytes(&w),
            half_bytes(&up),
            half_bytes(&dn),
            half_bytes(&[0.125, -1.5]),
        );
        let alpha = 1.5f32.to_le_bytes();
        let key = "model.diffusion_model.time_embed.0.weight";
        let base = serialize(
            [
                (key, TensorView::new(Dtype::F16, vec![o, i], &wb)?),
                (
                    "untouched",
                    TensorView::new(Dtype::F16, vec![2], &unchanged)?,
                ),
            ],
            None,
        )?;
        let adapter = serialize(
            [
                (
                    "lora_unet_time_embedding_linear_1.lora_down.weight",
                    TensorView::new(Dtype::F16, vec![r, i], &db)?,
                ),
                (
                    "lora_unet_time_embedding_linear_1.lora_up.weight",
                    TensorView::new(Dtype::F16, vec![o, r], &ub)?,
                ),
                (
                    "lora_unet_time_embedding_linear_1.alpha",
                    TensorView::new(Dtype::F32, vec![], &alpha)?,
                ),
            ],
            None,
        )?;
        let paths = [
            "base.safetensors",
            "adapter.safetensors",
            "merged.safetensors",
        ]
        .map(|n| d.0.join(n));
        fs::write(&paths[0], &base)?;
        fs::write(&paths[1], &adapter)?;
        let paths = paths.map(|p| p.to_string_lossy().into_owned());
        // All input files are owned by this test and left immutable during the merge.
        let metrics = unsafe { merge_lora(&paths[0], &paths[1], &paths[2], 0.5)? };
        assert_eq!(metrics["merged_tensors"], 1);
        let mut expected = Vec::new();
        for row in 0..o {
            for col in 0..i {
                let sum = (0..r)
                    .map(|k| up[row * r + k] * dn[k * i + col])
                    .sum::<f32>();
                expected.push(w[row * i + col] + 0.25 * sum);
            }
        }
        let merged = fs::read(&paths[2])?;
        let actual = SafeTensors::deserialize(&merged)?;
        assert_eq!(actual.tensor(key)?.data(), half_bytes(&expected));
        let g = Gpu::new(crate::gpu::GpuConfig::default())?;
        let base_st = SafeTensors::deserialize(&base)?;
        let (overlay, report) =
            fold_adapters(&g, &base_st, &[(paths[1].clone(), 0.5, 0.5)], |raw| {
                Ok(g.data(raw))
            })?;
        assert_eq!(overlay.get(key).unwrap(), half_bytes(&expected));
        assert_eq!(report[0]["targets"], 1);
        let (zero, _) = fold_adapters(&g, &base_st, &[(paths[1].clone(), 0., 0.)], |raw| {
            Ok(g.data(raw))
        })?;
        assert!(zero.is_empty());
        let (both, _) = fold_adapters(
            &g,
            &base_st,
            &[
                (paths[1].clone(), 0.5, 0.5),
                (paths[1].clone(), -0.25, -0.25),
            ],
            |raw| Ok(g.data(raw)),
        )?;
        let expected_both: Vec<_> = expected
            .iter()
            .enumerate()
            .map(|(j, &x)| {
                let row = j / i;
                let col = j % i;
                let sum = (0..r)
                    .map(|k| up[row * r + k] * dn[k * i + col])
                    .sum::<f32>();
                half::f16::from_f32(x).to_f32() - 0.125 * sum
            })
            .collect();
        assert_eq!(both.get(key).unwrap(), half_bytes(&expected_both));
        assert_eq!(actual.tensor("untouched")?.data(), unchanged);
        let header = 8 + u64::from_le_bytes(base[..8].try_into()?) as usize;
        assert_eq!(&base[..header], &merged[..header]);
        assert_eq!(fs::read(&paths[0])?, base);
        assert_eq!(fs::read(&paths[1])?, adapter);
        assert!(unsafe { merge_lora(&paths[0], &paths[1], &paths[2], 0.5) }.is_err());
        assert!(!d.0.join("merged.safetensors.partial").exists());
        Ok(())
    }
    #[test]
    fn inactive_clip_l_final_layer_is_not_folded() -> Result<()> {
        use safetensors::tensor::serialize;
        let key = "conditioner.embedders.0.transformer.text_model.encoder.layers.11.mlp.fc1.weight";
        let w = [0x00, 0x7e];
        let base = serialize([(key, TensorView::new(Dtype::F16, vec![1, 1], &w)?)], None)?;
        let val = 1.0f32.to_le_bytes();
        let adapter = serialize(
            [
                (
                    "lora_te1_text_model_encoder_layers_11_mlp_fc1.lora_down.weight",
                    TensorView::new(Dtype::F32, vec![1, 1], &val)?,
                ),
                (
                    "lora_te1_text_model_encoder_layers_11_mlp_fc1.lora_up.weight",
                    TensorView::new(Dtype::F32, vec![1, 1], &val)?,
                ),
            ],
            None,
        )?;
        struct Temp(std::path::PathBuf);
        impl Drop for Temp {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }
        let file = Temp(std::env::temp_dir().join(format!(
                "illustrious-inactive-clip-{}-{}.safetensors",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_nanos()
            )));
        fs::write(&file.0, adapter)?;
        let st = SafeTensors::deserialize(&base)?;
        let g = Gpu::new(crate::gpu::GpuConfig::default())?;
        let (overlay, report) = fold_adapters(
            &g,
            &st,
            &[(file.0.to_string_lossy().into_owned(), 1.0, 1.0)],
            |raw| Ok(g.data(raw)),
        )?;
        assert!(overlay.is_empty());
        assert_eq!(report[0]["targets"], 1);
        assert_eq!(report[0]["inactive_clip_l_targets"], 1);
        Ok(())
    }
    #[test]
    fn clip_g_slices_and_float_adapter() -> Result<()> {
        use safetensors::tensor::serialize;
        let key = "conditioner.embedders.1.model.transformer.resblocks.0.attn.in_proj_weight";
        let w = vec![0u8; 3 * 2 * 2 * 2];
        let base = serialize([(key, TensorView::new(Dtype::F16, vec![6, 2], &w)?)], None)?;
        let a = [0.5f32, 0.25];
        let b = [0.25f32, 0.5];
        let adapter = serialize(
            [
                (
                    "lora_te2_text_model_encoder_layers_0_self_attn_k_proj.lora_down.weight",
                    TensorView::new(Dtype::F32, vec![1, 2], crate::util::bytes(&a))?,
                ),
                (
                    "lora_te2_text_model_encoder_layers_0_self_attn_k_proj.lora_up.weight",
                    TensorView::new(Dtype::F32, vec![2, 1], crate::util::bytes(&b))?,
                ),
            ],
            None,
        )?;
        let base = SafeTensors::deserialize(&base)?;
        let ad = SafeTensors::deserialize(&adapter)?;
        let jobs = adapter_jobs(&base, &ad, (1., 1.))?;
        assert_eq!(jobs.len(), 1);
        let MergeJob {
            w,
            delta: Delta::Pair { dn, up, .. },
            o,
            i,
            r,
            s,
            ..
        } = &jobs[0]
        else {
            panic!("expected pair")
        };
        assert_eq!(
            w.data().as_ptr() as usize - base.tensor(key)?.data().as_ptr() as usize,
            8
        );
        let g = Gpu::new(crate::gpu::GpuConfig::default())?;
        let result = fold_weight(&g, w.data(), dn, up, *o, *i, *r, *s, |raw| Ok(raw.to_vec()))?;
        let expected: Vec<u16> = [0.125, 0.0625, 0.25, 0.125]
            .into_iter()
            .map(|v| half::f16::from_f32(v).to_bits())
            .collect();
        assert_eq!(result, crate::util::bytes(&expected));
        let buffer = g.data(base.tensor(key)?.data());
        fold_buffer(&g, &buffer, 8, dn, up, *o, *i, *r, *s)?;
        let raw = unsafe { std::slice::from_raw_parts(buffer.contents().cast::<u8>(), 24) };
        assert_eq!(&raw[..8], &[0; 8]);
        assert_eq!(&raw[8..16], result);
        assert_eq!(&raw[16..], &[0; 8]);
        Ok(())
    }
    #[test]
    fn independent_scales_select_unet_and_both_clip_encoders() -> Result<()> {
        use safetensors::tensor::serialize;
        let u = "model.diffusion_model.input_blocks.0.0.weight";
        let l = "conditioner.embedders.0.transformer.text_model.encoder.layers.0.mlp.fc1.weight";
        let g = "conditioner.embedders.1.model.transformer.resblocks.0.mlp.c_fc.weight";
        let w = [0u8; 2];
        let base = serialize(
            [u, l, g].map(|k| (k, TensorView::new(Dtype::F16, vec![1, 1], &w).unwrap())),
            None,
        )?;
        let one = 1.0f32.to_le_bytes();
        let names = [
            "lora_unet_conv_in",
            "lora_te1_text_model_encoder_layers_0_mlp_fc1",
            "lora_te2_text_model_encoder_layers_0_mlp_fc1",
        ];
        let tensors = names
            .iter()
            .flat_map(|name| {
                ["lora_down.weight", "lora_up.weight"].map(|suffix| {
                    (
                        format!("{name}.{suffix}"),
                        TensorView::new(Dtype::F32, vec![1, 1], &one).unwrap(),
                    )
                })
            })
            .collect::<Vec<_>>();
        let adapter = serialize(tensors, None)?;
        let st = SafeTensors::deserialize(&base)?;
        let ad = SafeTensors::deserialize(&adapter)?;
        for (model, clip) in [(0.5, 0.25), (0., 1.), (1., 0.), (-0.5, -0.25)] {
            let jobs = adapter_jobs(&st, &ad, (model, clip))?;
            assert_eq!(jobs.len(), 3);
            for job in jobs {
                assert_eq!(job.s, if job.key == u { model } else { clip });
            }
        }
        assert!(adapter_jobs(&st, &ad, (0., f32::NAN)).is_err());
        Ok(())
    }
    #[test]
    fn integer_alpha_is_supported() -> Result<()> {
        let raw = 4i64.to_le_bytes();
        assert_eq!(scale(TensorView::new(Dtype::I64, vec![], &raw)?)?, 4.0);
        let raw = 2i32.to_le_bytes();
        assert_eq!(scale(TensorView::new(Dtype::I32, vec![1], &raw)?)?, 2.0);
        Ok(())
    }
    #[test]
    fn flattened_convolutions_and_legacy_keys() -> Result<()> {
        use safetensors::tensor::serialize;
        let key = "model.diffusion_model.input_blocks.0.0.weight";
        let w = [0u8; 2 * 3 * 3 * 3 * 2];
        let base = serialize(
            [(key, TensorView::new(Dtype::F16, vec![2, 3, 3, 3], &w)?)],
            None,
        )?;
        let dn = [0u8; 2 * 27 * 2];
        let up = [0u8; 2 * 2 * 2];
        let base = SafeTensors::deserialize(&base)?;
        for (down_suffix, up_suffix) in [
            (".lora.down.weight", ".lora.up.weight"),
            ("_lora.down.weight", "_lora.up.weight"),
            (".lora_A", ".lora_B"),
            (
                ".lora_linear_layer.down.weight",
                ".lora_linear_layer.up.weight",
            ),
        ] {
            let ad = serialize(
                [
                    (
                        format!("unet.conv_in{down_suffix}"),
                        TensorView::new(Dtype::F16, vec![2, 27], &dn)?,
                    ),
                    (
                        format!("unet.conv_in{up_suffix}"),
                        TensorView::new(Dtype::F16, vec![2, 2], &up)?,
                    ),
                ],
                None,
            )?;
            let ad = SafeTensors::deserialize(&ad)?;
            let jobs = adapter_jobs(&base, &ad, (0.5, 0.0))?;
            assert_eq!(jobs.len(), 1);
            assert_eq!(
                (jobs[0].o, jobs[0].i, jobs[0].r, jobs[0].s),
                (2, 27, 2, 0.5)
            );
        }
        assert_eq!(
            adapter_alias(
                "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.processor.to_out"
            ),
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_out_0"
        );
        Ok(())
    }
    #[test]
    fn names() {
        assert_eq!(
            adapter_alias("base_model.model.unet.down_blocks.0.attentions.0.to_q"),
            "lora_unet_down_blocks_0_attentions_0_to_q"
        );
        assert_eq!(
            adapter_alias("text_encoder_2.base_model.model.text_model.encoder.layers.0.mlp.fc1"),
            "lora_te2_text_model_encoder_layers_0_mlp_fc1"
        );
        for (a, b) in [
            (
                "input_blocks.7.1.transformer_blocks.2.attn1.to_q",
                "down_blocks_2_attentions_0_transformer_blocks_2_attn1_to_q",
            ),
            ("output_blocks.2.2.conv", "up_blocks_0_upsamplers_0_conv"),
            ("middle_block.0.in_layers.2", "mid_block_resnets_0_conv1"),
            ("input_blocks.3.0.op", "down_blocks_0_downsamplers_0_conv"),
        ] {
            assert_eq!(
                alias(&format!("model.diffusion_model.{a}.weight")),
                Some(format!("lora_unet_{b}"))
            );
        }
    }
}
