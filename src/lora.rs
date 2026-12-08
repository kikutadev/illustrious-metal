// Offline Kohya SDXL U-Net LoRA merge. No inference dependency or base mutation.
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
fn scale(t: TensorView) -> Result<f32> {
    ensure!(t.shape().is_empty(), "alpha must be scalar");
    let d = t.data();
    let v = match t.dtype() {
        Dtype::F16 => half::f16::from_bits(u16::from_le_bytes(d.try_into()?)).to_f32(),
        Dtype::F32 => f32::from_le_bytes(d.try_into()?),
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
        [base, down, up].iter().all(|t| t.dtype() == Dtype::F16),
        "LoRA merge requires FP16 weights"
    );
    let b = base.shape();
    let d = down.shape();
    let u = up.shape();
    ensure!(b.len() == 2 || b.len() == 4, "base rank");
    let o = b[0];
    let i: usize = b[1..].iter().product();
    ensure!(
        d.len() == b.len()
            && u.len() == b.len()
            && d[1..] == b[1..]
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
/// Merge a supported Kohya FP16 U-Net LoRA into a new checkpoint.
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
    let mut aliases = HashMap::new();
    for k in st.names() {
        if let Some(n) = alias(k) {
            ensure!(aliases.insert(n, k).is_none(), "ambiguous alias");
        }
        if let Some(n) = k
            .strip_prefix("model.diffusion_model.")
            .and_then(|n| n.strip_suffix(".weight"))
        {
            aliases.insert(format!("lora_unet_{}", n.replace('.', "_")), k);
        }
    }
    let mut jobs = Vec::new();
    let mut used = std::collections::HashSet::new();
    let mut destinations = std::collections::HashSet::new();
    for k in ad.names() {
        let Some(n) = k.strip_suffix(".lora_down.weight") else {
            continue;
        };
        let target = *aliases
            .get(n)
            .with_context(|| format!("unmapped LoRA {n}"))?;
        ensure!(destinations.insert(target), "duplicate target {target}");
        let dn = ad.tensor(k)?;
        let un = format!("{n}.lora_up.weight");
        let up = ad.tensor(&un)?;
        let an = format!("{n}.alpha");
        let alpha = if ad.names().contains(&an.as_str()) {
            used.insert(an.clone());
            Some(scale(ad.tensor(&an)?)?)
        } else {
            None
        };
        let w = st.tensor(target)?;
        let (o, i, r) = dimensions(&w, &dn, &up)?;
        let s = strength * alpha.unwrap_or(r as f32) / r as f32;
        ensure!(s.is_finite(), "nonfinite scale");
        used.insert(k.to_string());
        used.insert(un);
        jobs.push((target, w, dn, up, o, i, r, s));
    }
    ensure!(
        !jobs.is_empty() && used.len() == ad.names().len(),
        "unsupported or orphan adapter tensors: {} of {}",
        ad.names().len() - used.len(),
        ad.names().len()
    );
    jobs.sort_by_key(|j| j.1.data().as_ptr() as usize);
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
            let wb = g.data(w.data());
            let db = g.data(dn.data());
            let ub = g.data(up.data());
            let p = [*o as u32, *i as u32, *r as u32, s.to_bits()];
            g.run(|c| {
                g.encode(
                    c,
                    "lora_merge",
                    &[&ub, &db, &wb],
                    &p,
                    size(i.div_ceil(64), o.div_ceil(64)),
                    128,
                    true,
                )
            })?;
            g.flush()?;
            let raw =
                unsafe { std::slice::from_raw_parts(wb.contents().cast::<u8>(), w.data().len()) };
            ensure!(
                raw.chunks_exact(2)
                    .all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00),
                "nonfinite merged weight {key}"
            );
            let offset = w.data().as_ptr() as usize - base.as_ptr() as usize;
            file.write_all_at(raw, offset as u64)?;
            patched += raw.len() as u64;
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
    fn names() {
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
