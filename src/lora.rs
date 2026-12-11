// Native SDXL Kohya LoRA folding, shared by sessions and explicit offline merge.
use crate::gpu::Gpu;
use crate::util::{footprint, rss, size};
use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde_json::json;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::time::Instant;

fn alias(key: &str) -> Option<String> {
    let k = key
        .strip_prefix("model.diffusion_model.")?
        .strip_suffix(".weight")?;
    let p: Vec<_> = k.split('.').collect();
    let basic = [
        ("input_blocks.0.0", "conv_in"),
        ("out.2", "conv_out"),
        ("time_embed.0", "time_embedding.linear_1"),
        ("time_embed.2", "time_embedding.linear_2"),
        ("label_emb.0.0", "add_embedding.linear_1"),
        ("label_emb.0.2", "add_embedding.linear_2"),
    ];
    for (a, b) in basic {
        if k == a {
            return Some(format!("lora_unet_{}", b.replace('.', "_")));
        }
    }
    if p.len() < 3 {
        return None;
    }
    let n: usize = p[1].parse().ok()?;
    let (base, tail) = match p[0] {
        "input_blocks" if n > 0 => {
            if n == 3 || n == 6 {
                if p[2..] == ["0", "op"] {
                    return Some(format!(
                        "lora_unet_down_blocks_{}_downsamplers_0_conv",
                        n / 3 - 1
                    ));
                }
                return None;
            }
            let i = (n - 1) / 3;
            let j = (n - 1) % 3;
            (
                format!(
                    "down_blocks_{i}_{}_{}",
                    if p[2] == "1" { "attentions" } else { "resnets" },
                    j
                ),
                p[3..].join("."),
            )
        }
        "output_blocks" => {
            let i = n / 3;
            let j = n % 3;
            if (n == 2 || n == 5) && p[3..] == ["conv"] {
                return Some(format!("lora_unet_up_blocks_{i}_upsamplers_0_conv"));
            }
            (
                format!(
                    "up_blocks_{i}_{}_{}",
                    if p[2] == "1" { "attentions" } else { "resnets" },
                    j
                ),
                p[3..].join("."),
            )
        }
        "middle_block" => (
            if n == 1 {
                "mid_block_attentions_0".to_string()
            } else {
                format!("mid_block_resnets_{}", n / 2)
            },
            p[2..].join("."),
        ),
        _ => return None,
    };
    let t = if base.contains("_resnets_") {
        match tail.as_str() {
            "in_layers.0" => "norm1",
            "in_layers.2" => "conv1",
            "emb_layers.1" => "time_emb_proj",
            "out_layers.0" => "norm2",
            "out_layers.3" => "conv2",
            "skip_connection" => "conv_shortcut",
            _ => return None,
        }
        .to_string()
    } else {
        tail.replace('.', "_")
    };
    Some(format!("lora_unet_{base}_{t}"))
}
// Map dotted PEFT/Diffusers names to the existing checkpoint alias table.
// Only embedded alpha is available in a single safetensors adapter.
fn adapter_alias(stem: &str) -> String {
    let stem = stem.strip_prefix("base_model.model.").unwrap_or(stem);
    for (prefix, kohya) in [
        ("unet.", "lora_unet_"),
        ("text_encoder.", "lora_te1_"),
        ("text_encoder_2.", "lora_te2_"),
        ("diffusion_model.", "lora_unet_"),
    ] {
        if let Some(rest) = stem.strip_prefix(prefix) {
            let rest = rest.strip_prefix("base_model.model.").unwrap_or(rest);
            let rest = rest.replace(".processor.", ".");
            let rest = if kohya == "lora_unet_" && rest.ends_with(".to_out") {
                format!("{rest}.0")
            } else {
                rest
            };
            return format!("{kohya}{}", rest.replace('.', "_"));
        }
    }
    if stem.starts_with("down_blocks.")
        || stem.starts_with("up_blocks.")
        || stem.starts_with("mid_block.")
        || stem.starts_with("conv_in")
        || stem.starts_with("conv_out")
        || stem.starts_with("time_embedding.")
        || stem.starts_with("add_embedding.")
    {
        let stem = stem.replace(".processor.", ".");
        let stem = if stem.ends_with(".to_out") {
            format!("{stem}.0")
        } else {
            stem
        };
        return format!("lora_unet_{}", stem.replace('.', "_"));
    }
    stem.to_string()
}
fn scale(t: TensorView) -> Result<f32> {
    ensure!(
        t.shape().iter().product::<usize>() == 1,
        "alpha must be scalar"
    );
    let d = t.data();
    let v = match t.dtype() {
        Dtype::F16 => half::f16::from_bits(u16::from_le_bytes(d.try_into()?)).to_f32(),
        Dtype::BF16 => half::bf16::from_bits(u16::from_le_bytes(d.try_into()?)).to_f32(),
        Dtype::F32 => f32::from_le_bytes(d.try_into()?),
        Dtype::F64 => f64::from_le_bytes(d.try_into()?) as f32,
        Dtype::I64 => i64::from_le_bytes(d.try_into()?) as f32,
        Dtype::I32 => i32::from_le_bytes(d.try_into()?) as f32,
        _ => bail!("unsupported alpha dtype"),
    };
    ensure!(v.is_finite(), "nonfinite alpha");
    Ok(v)
}
fn dimensions(
    base: &TensorView,
    down: &TensorView,
    up: &TensorView,
) -> Result<(usize, usize, usize)> {
    ensure!(
        base.dtype() == Dtype::F16
            && [down, up]
                .iter()
                .all(|t| matches!(t.dtype(), Dtype::F16 | Dtype::BF16 | Dtype::F32)),
        "LoRA requires FP16 base and floating point adapters"
    );
    let b = base.shape();
    let d = down.shape();
    let u = up.shape();
    ensure!(b.len() == 2 || b.len() == 4, "base rank");
    let o = b[0];
    let i: usize = b[1..].iter().product();
    ensure!(
        (d.len() == b.len() || d.len() == 2)
            && (u.len() == b.len() || u.len() == 2)
            && (d[1..] == b[1..] || (d.len() == 2 && d[1] == i))
            && u[0] == o
            && u[1] == d[0]
            && u[2..].iter().all(|&v| v == 1),
        "unsupported LoRA shape {b:?} {d:?} {u:?}"
    );
    ensure!(
        d[0] > 0 && o > 0 && i > 0 && [o, i, d[0]].iter().all(|&v| v <= u32::MAX as usize),
        "invalid dimensions"
    );
    Ok((o, i, d[0]))
}
type MergeJob<'a, 'b> = (
    String,
    TensorView<'a>,
    TensorView<'b>,
    TensorView<'b>,
    usize,
    usize,
    usize,
    f32,
);

// The SDXL checkpoint stores CLIP-G attention Q/K/V as a single matrix.
// A Kohya text adapter addresses each projection separately.
fn adapter_jobs<'a, 'b>(
    st: &SafeTensors<'a>,
    ad: &SafeTensors<'b>,
    strengths: (f32, f32),
) -> Result<Vec<MergeJob<'a, 'b>>> {
    ensure!(
        strengths.0.is_finite() && strengths.1.is_finite(),
        "nonfinite strength"
    );
    let mut aliases = HashMap::<String, (&str, Option<usize>)>::new();
    for k in st.names() {
        if let Some(n) = alias(k) {
            ensure!(aliases.insert(n, (k, None)).is_none(), "ambiguous alias");
        }
        if let Some(n) = k
            .strip_prefix("model.diffusion_model.")
            .and_then(|n| n.strip_suffix(".weight"))
        {
            aliases.insert(format!("lora_unet_{}", n.replace('.', "_")), (k, None));
        }
        if let Some(n) = k
            .strip_prefix("conditioner.embedders.0.transformer.text_model.encoder.layers.")
            .and_then(|n| n.strip_suffix(".weight"))
        {
            aliases.insert(
                format!("lora_te1_text_model_encoder_layers_{}", n.replace('.', "_")),
                (k, None),
            );
        }
        if let Some(n) = k.strip_prefix("conditioner.embedders.1.model.transformer.resblocks.") {
            let Some((layer, suffix)) = n.split_once('.') else {
                continue;
            };
            let prefix = format!("lora_te2_text_model_encoder_layers_{layer}_");
            if suffix == "attn.in_proj_weight" {
                for (row, name) in ["q_proj", "k_proj", "v_proj"].into_iter().enumerate() {
                    aliases.insert(format!("{prefix}self_attn_{name}"), (k, Some(row)));
                }
            } else {
                let target = match suffix {
                    "attn.out_proj.weight" => "self_attn_out_proj",
                    "mlp.c_fc.weight" => "mlp_fc1",
                    "mlp.c_proj.weight" => "mlp_fc2",
                    _ => continue,
                };
                aliases.insert(format!("{prefix}{target}"), (k, None));
            }
        }
    }
    let names: std::collections::HashSet<_> = ad.names().into_iter().collect();
    let mut jobs = Vec::new();
    let mut used = std::collections::HashSet::new();
    let mut destinations = std::collections::HashSet::new();
    for k in ad.names() {
        let Some((n, up_suffix)) = [
            (".lora_down.weight", ".lora_up.weight"),
            (".lora_A.weight", ".lora_B.weight"),
            (".lora_A.default.weight", ".lora_B.default.weight"),
            (".lora_A", ".lora_B"),
            (".lora.down.weight", ".lora.up.weight"),
            ("_lora.down.weight", "_lora.up.weight"),
            (
                ".lora_linear_layer.down.weight",
                ".lora_linear_layer.up.weight",
            ),
        ]
        .into_iter()
        .find_map(|(down, up)| k.strip_suffix(down).map(|n| (n, up))) else {
            continue;
        };
        let name = adapter_alias(n);
        let (target, slice) = *aliases
            .get(&name)
            .with_context(|| format!("unmapped LoRA {n}"))?;
        ensure!(
            destinations.insert((target, slice)),
            "duplicate target {target}"
        );
        let dn = ad.tensor(k)?;
        let un = format!("{n}{up_suffix}");
        let up = ad.tensor(&un)?;
        let an = format!("{n}.alpha");
        let alpha = if names.contains(an.as_str()) {
            used.insert(an.clone());
            Some(scale(ad.tensor(&an)?)?)
        } else {
            None
        };
        let full = st.tensor(target)?;
        let w = if let Some(part) = slice {
            let shape = full.shape();
            ensure!(
                full.dtype() == Dtype::F16 && shape.len() == 2 && shape[0] == 3 * shape[1],
                "invalid CLIP-G fused QKV shape"
            );
            let span = shape[1] * shape[1] * 2;
            TensorView::new(
                full.dtype(),
                vec![shape[1], shape[1]],
                &full.data()[part * span..(part + 1) * span],
            )?
        } else {
            full
        };
        let (o, i, r) = dimensions(&w, &dn, &up)?;
        let strength = if target.starts_with("model.diffusion_model.") {
            strengths.0
        } else {
            strengths.1
        };
        let s = strength * alpha.unwrap_or(r as f32) / r as f32;
        ensure!(s.is_finite(), "nonfinite scale");
        used.insert(k.to_string());
        used.insert(un);
        jobs.push((target.to_string(), w, dn, up, o, i, r, s));
    }
    ensure!(
        !jobs.is_empty() && used.len() == names.len(),
        "unsupported or orphan adapter tensors: {} of {}",
        names.len().saturating_sub(used.len()),
        names.len()
    );
    jobs.sort_by_key(|j| j.1.data().as_ptr() as usize);
    Ok(jobs)
}

fn float_data(t: &TensorView) -> Result<Vec<f32>> {
    let v: Vec<f32> = match t.dtype() {
        Dtype::F16 => t
            .data()
            .chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        Dtype::BF16 => t
            .data()
            .chunks_exact(2)
            .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        Dtype::F32 => t
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        _ => bail!("unsupported adapter dtype"),
    };
    ensure!(v.iter().all(|v| v.is_finite()), "nonfinite adapter weights");
    Ok(v)
}
fn fold_weight<T>(
    g: &Gpu,
    base: &[u8],
    dn: &TensorView,
    up: &TensorView,
    o: usize,
    i: usize,
    r: usize,
    s: f32,
    consume: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    if s == 0. {
        return consume(base);
    }
    let wb = g.data(base);
    let half = dn.dtype() == Dtype::F16 && up.dtype() == Dtype::F16;
    let (db, ub) = if half {
        (g.data(dn.data()), g.data(up.data()))
    } else {
        (
            g.data(crate::util::bytes(&float_data(dn)?)),
            g.data(crate::util::bytes(&float_data(up)?)),
        )
    };
    let p = [o as u32, i as u32, r as u32, s.to_bits()];
    let rank_one = half && r == 1;
    let tile = if half { 64 } else { 16 };
    g.run(|c| {
        g.encode(
            c,
            if rank_one {
                "lora_merge_rank1"
            } else if half {
                "lora_merge"
            } else {
                "lora_merge_float"
            },
            &[&ub, &db, &wb],
            &p,
            if rank_one {
                size(i.div_ceil(256), o)
            } else {
                size(i.div_ceil(tile), o.div_ceil(tile))
            },
            if half && !rank_one { 128 } else { 256 },
            true,
        )
    })?;
    g.flush()?;
    let raw = unsafe { std::slice::from_raw_parts(wb.contents().cast::<u8>(), base.len()) };
    ensure!(
        raw.chunks_exact(2)
            .all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00),
        "nonfinite merged weight"
    );
    // Shared Metal storage is coherent after flush. Write or inspect it
    // directly while the buffer is alive, without a full weight-sized copy.
    consume(raw)
}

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
) -> Result<(AdapterOverlay, serde_json::Value)> {
    let mut overlay = AdapterOverlay {
        file: None,
        mapping: None,
        ranges: HashMap::new(),
    };
    let mut end = 0usize;
    let mut reports = Vec::new();
    for (path, strength, clip_strength) in specs {
        let map = unsafe { Mmap::map(&fs::File::open(path)?)? };
        let ad = SafeTensors::deserialize(&map)?;
        let jobs = adapter_jobs(st, &ad, (*strength, *clip_strength))?;
        let count = jobs.len();
        let mut inactive = 0;
        for (key, w, dn, up, o, i, r, s) in jobs {
            // SDXL uses CLIP-L's penultimate hidden state (text.rs: layers 0..11).
            // Some checkpoints, including WAI v17, store NaNs in the unused final layer.
            // Keep those weights untouched; never suppress errors in active layers.
            if key.starts_with("conditioner.embedders.0.transformer.text_model.encoder.layers.11.")
            {
                inactive += 1;
                continue;
            }
            if s == 0.0 {
                continue;
            }
            let full = st.tensor(&key)?;
            let offset = w.data().as_ptr() as usize - full.data().as_ptr() as usize;
            let len = w.data().len();
            if overlay.file.is_none() {
                overlay.file = Some(tempfile::tempfile()?);
            }
            let file = overlay.file.as_ref().unwrap();
            let prior = overlay.ranges.get(&key);
            let mut previous = Vec::new();
            if let Some(range) = prior {
                previous.resize(len, 0);
                file.read_exact_at(&mut previous, (range.start + offset) as u64)?;
            }
            let has_prior = prior.is_some();
            let start = if let Some(range) = prior {
                range.start
            } else {
                let start = end;
                end = end
                    .checked_add(full.data().len())
                    .context("overlay too large")?;
                // Only split CLIP-G QKV needs to retain untouched slices.
                if offset != 0 || len != full.data().len() {
                    file.write_all_at(full.data(), start as u64)?;
                }
                overlay.ranges.insert(key.clone(), start..end);
                start
            };
            objc::rc::autoreleasepool(|| {
                fold_weight(
                    g,
                    if has_prior { &previous } else { w.data() },
                    &dn,
                    &up,
                    o,
                    i,
                    r,
                    s,
                    |raw| {
                        file.write_all_at(raw, (start + offset) as u64)?;
                        Ok(())
                    },
                )
            })
            .with_context(|| {
                format!("fold adapter {path}, target {key}, shape {o}x{i}, rank {r}")
            })?;
        }
        reports.push(json!({"path": path, "scale": strength, "clip_scale": clip_strength, "targets": count, "inactive_clip_l_targets": inactive}));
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
    for (target, ..) in &jobs {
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
        "unet_targets": unet,
        "clip_l_targets": clip_l,
        "clip_g_targets": clip_g,
        "min_rank": jobs.iter().map(|j| j.6).min(),
        "max_rank": jobs.iter().map(|j| j.6).max(),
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
        for (key, w, dn, up, o, i, r, s) in jobs.iter() {
            let offset = w.data().as_ptr() as usize - base.as_ptr() as usize;
            patched += objc::rc::autoreleasepool(|| {
                fold_weight(&g, w.data(), dn, up, *o, *i, *r, *s, |raw| {
                    file.write_all_at(raw, offset as u64)?;
                    Ok(raw.len() as u64)
                })
            })
            .with_context(|| format!("fold {key}"))?;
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
        let (overlay, report) = fold_adapters(&g, &base_st, &[(paths[1].clone(), 0.5, 0.5)])?;
        assert_eq!(overlay.get(key).unwrap(), half_bytes(&expected));
        assert_eq!(report[0]["targets"], 1);
        let (zero, _) = fold_adapters(&g, &base_st, &[(paths[1].clone(), 0., 0.)])?;
        assert!(zero.is_empty());
        let (both, _) = fold_adapters(
            &g,
            &base_st,
            &[
                (paths[1].clone(), 0.5, 0.5),
                (paths[1].clone(), -0.25, -0.25),
            ],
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
        let (_, w, dn, up, o, i, r, s) = &jobs[0];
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
                assert_eq!(job.7, if job.0 == u { model } else { clip });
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
                (jobs[0].4, jobs[0].5, jobs[0].6, jobs[0].7),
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
