//! CPU-only SDXL adapter mapping and validation.
use anyhow::{bail, ensure, Context, Result};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;

pub(super) fn alias(key: &str) -> Option<String> {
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
pub(super) fn adapter_alias(stem: &str) -> String {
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
pub(super) fn scale(t: TensorView) -> Result<f32> {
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
    mid: Option<&TensorView>,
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
    ensure!(d.len() >= 2 && u.len() >= 2, "invalid factor rank");
    let down_matches = if let Some(mid) = mid {
        ensure!(
            matches!(mid.dtype(), Dtype::F16 | Dtype::BF16 | Dtype::F32),
            "unsupported mid dtype"
        );
        let m = mid.shape();
        ensure!(
            b.len() == 4 && m.len() == 4 && m[0] == d[0] && m[1] == d[0] && m[2..] == b[2..],
            "unsupported LoCon mid shape {b:?} {m:?}"
        );
        d[1] == b[1] && d[2..].iter().all(|&v| v == 1)
    } else {
        d[1..] == b[1..] || (d.len() == 2 && d[1] == i)
    };
    ensure!(
        (d.len() == b.len() || d.len() == 2)
            && (u.len() == b.len() || u.len() == 2)
            && down_matches
            && u[0] == o
            && u[1] == d[0]
            && u[2..].iter().all(|&v| v == 1),
        "unsupported LoRA shape {b:?} {d:?} {u:?}"
    );
    ensure!(
        d[0] > 0
            && o > 0
            && i > 0
            && [o, i, d[0]].iter().all(|&v| v <= u32::MAX as usize)
            && [(o, i), (o, d[0]), (d[0], i)]
                .iter()
                .all(|&(a, b)| a.checked_mul(b).is_some_and(|n| n <= u32::MAX as usize))
            && mid.is_none_or(|m| m.shape().iter().product::<usize>() <= u32::MAX as usize),
        "invalid dimensions"
    );
    Ok((o, i, d[0]))
}
pub(super) enum Delta<'b> {
    Pair {
        dn: TensorView<'b>,
        up: TensorView<'b>,
        mid: Option<TensorView<'b>>,
    },
    Hadamard {
        a: TensorView<'b>,
        b: TensorView<'b>,
        c: TensorView<'b>,
        d: TensorView<'b>,
    },
    Kron {
        a: TensorView<'b>,
        b: TensorView<'b>,
    },
}

pub(super) struct Magnitude<'b> {
    pub(super) values: TensorView<'b>,
    pub(super) alpha: f32,
    pub(super) output_axis: bool,
    pub(super) channels: usize,
}

pub(super) struct MergeJob<'a, 'b> {
    pub(super) key: String,
    pub(super) w: TensorView<'a>,
    pub(super) delta: Delta<'b>,
    pub(super) magnitude: Option<Magnitude<'b>>,
    pub(super) o: usize,
    pub(super) i: usize,
    pub(super) r: usize,
    pub(super) s: f32,
}
impl MergeJob<'_, '_> {
    pub(super) fn format(&self) -> &'static str {
        match &self.delta {
            Delta::Pair { .. } if self.magnitude.is_some() => "dora",
            Delta::Pair { mid: Some(_), .. } => "locon",
            Delta::Pair { .. } => "lora",
            Delta::Hadamard { .. } => "loha",
            Delta::Kron { .. } => "lokr",
        }
    }
}
fn float_tensor(t: &TensorView) -> bool {
    matches!(t.dtype(), Dtype::F16 | Dtype::BF16 | Dtype::F32)
}
fn matrix_pair(a: &TensorView, b: &TensorView, o: usize, i: usize) -> Result<usize> {
    let (a, b) = (a.shape(), b.shape());
    ensure!(
        a.len() == 2 && b.len() == 2 && a[0] == o && b[1] == i && a[1] > 0 && a[1] == b[0],
        "invalid matrix factors"
    );
    let r = a[1];
    ensure!(
        [o, i]
            .iter()
            .all(|&v| v.checked_mul(r).is_some_and(|n| n <= u32::MAX as usize)),
        "factor size overflow"
    );
    Ok(r)
}

// The SDXL checkpoint stores CLIP-G attention Q/K/V as a single matrix.
// A Kohya text adapter addresses each projection separately.
pub(super) type CheckpointAliases<'s> = HashMap<String, (&'s str, Option<usize>)>;

pub(super) fn checkpoint_aliases<'s>(st: &'s SafeTensors<'_>) -> Result<CheckpointAliases<'s>> {
    let mut aliases = HashMap::new();
    let mut insert = |name: String, target: (&'s str, Option<usize>)| -> Result<()> {
        if let Some(previous) = aliases.insert(name.clone(), target) {
            ensure!(
                previous == target,
                "ambiguous alias {name}: {} and {}",
                previous.0,
                target.0
            );
        }
        Ok(())
    };
    for k in st.names() {
        if let Some(n) = alias(k) {
            insert(n, (k, None))?;
        }
        if let Some(n) = k
            .strip_prefix("model.diffusion_model.")
            .and_then(|n| n.strip_suffix(".weight"))
        {
            insert(format!("lora_unet_{}", n.replace('.', "_")), (k, None))?;
        }
        if let Some(n) = k
            .strip_prefix("conditioner.embedders.0.transformer.text_model.encoder.layers.")
            .and_then(|n| n.strip_suffix(".weight"))
        {
            insert(
                format!("lora_te1_text_model_encoder_layers_{}", n.replace('.', "_")),
                (k, None),
            )?;
        }
        if let Some(n) = k.strip_prefix("conditioner.embedders.1.model.transformer.resblocks.") {
            let Some((layer, suffix)) = n.split_once('.') else {
                continue;
            };
            let prefix = format!("lora_te2_text_model_encoder_layers_{layer}_");
            if suffix == "attn.in_proj_weight" {
                for (row, name) in ["q_proj", "k_proj", "v_proj"].into_iter().enumerate() {
                    insert(format!("{prefix}self_attn_{name}"), (k, Some(row)))?;
                }
            } else {
                let target = match suffix {
                    "attn.out_proj.weight" => "self_attn_out_proj",
                    "mlp.c_fc.weight" => "mlp_fc1",
                    "mlp.c_proj.weight" => "mlp_fc2",
                    _ => continue,
                };
                insert(format!("{prefix}{target}"), (k, None))?;
            }
        }
    }
    Ok(aliases)
}

pub(super) fn adapter_jobs<'a, 'b>(
    st: &SafeTensors<'a>,
    ad: &SafeTensors<'b>,
    strengths: (f32, f32),
) -> Result<Vec<MergeJob<'a, 'b>>> {
    adapter_jobs_with_aliases(st, ad, strengths, &checkpoint_aliases(st)?)
}

pub(super) fn adapter_jobs_with_aliases<'a, 'b>(
    st: &SafeTensors<'a>,
    ad: &SafeTensors<'b>,
    strengths: (f32, f32),
    aliases: &CheckpointAliases<'_>,
) -> Result<Vec<MergeJob<'a, 'b>>> {
    ensure!(
        strengths.0.is_finite() && strengths.1.is_finite(),
        "nonfinite strength"
    );
    let names: std::collections::HashSet<_> = ad.names().into_iter().collect();
    let mut jobs = Vec::new();
    let mut used = std::collections::HashSet::new();
    let mut destinations = std::collections::HashSet::new();
    for k in ad.names() {
        let pair = [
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
        .find_map(|(down, up)| k.strip_suffix(down).map(|n| (n, up)));
        let (n, kind, up_suffix) = if let Some((n, up)) = pair {
            (n, 0, up)
        } else if let Some(n) = k.strip_suffix(".hada_w1_a") {
            (n, 1, "")
        } else if let Some(n) = k.strip_suffix(".lokr_w1") {
            (n, 2, "")
        } else {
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
        let mut take = |suffix: &str| -> Result<TensorView<'b>> {
            let key = format!("{n}{suffix}");
            let tensor = ad
                .tensor(&key)
                .with_context(|| format!("missing factor {key}"))?;
            used.insert(key);
            Ok(tensor)
        };
        let has = |suffix: &str| names.contains(format!("{n}{suffix}").as_str());
        let alpha = if has(".alpha") {
            Some(scale(take(".alpha")?)?)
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
        let bshape = w.shape();
        ensure!(
            w.dtype() == Dtype::F16 && matches!(bshape.len(), 2 | 4),
            "unsupported adapter base"
        );
        let o = bshape[0];
        let i = bshape[1..].iter().product::<usize>();
        ensure!(
            o > 0 && i > 0 && o.checked_mul(i).is_some_and(|n| n <= u32::MAX as usize),
            "invalid base dimensions"
        );
        let (delta, r) = match kind {
            0 => {
                let dn = take(&k[n.len()..])?;
                let up = take(up_suffix)?;
                let mid = if has(".lora_mid.weight") {
                    Some(take(".lora_mid.weight")?)
                } else {
                    None
                };
                let (_, _, r) = dimensions(&w, &dn, &up, mid.as_ref())?;
                (Delta::Pair { dn, up, mid }, r)
            }
            1 => {
                let a = take(".hada_w1_a")?;
                let b = take(".hada_w1_b")?;
                let c = take(".hada_w2_a")?;
                let d = take(".hada_w2_b")?;
                ensure!(
                    [&a, &b, &c, &d].into_iter().all(float_tensor),
                    "invalid LoHa dtype"
                );
                let r = matrix_pair(&a, &b, o, i)?;
                matrix_pair(&c, &d, o, i)?;
                (Delta::Hadamard { a, b, c, d }, r)
            }
            _ => {
                let a = take(".lokr_w1")?;
                let b = take(".lokr_w2")?;
                let x = a.shape();
                let y = b.shape();
                ensure!(
                    float_tensor(&a)
                        && float_tensor(&b)
                        && x.len() == 2
                        && y.len() == bshape.len()
                        && x.iter().chain(y).all(|&v| v > 0)
                        && x[0].checked_mul(y[0]) == Some(o)
                        && x[1].checked_mul(y[1]) == Some(bshape[1])
                        && y[2..] == bshape[2..],
                    "invalid direct LoKr factors"
                );
                (Delta::Kron { a, b }, 0)
            }
        };
        let magnitude = if has(".dora_scale") {
            ensure!(
                matches!(delta, Delta::Pair { .. }),
                "DoRA with non-pair delta unsupported"
            );
            let values = take(".dora_scale")?;
            let mut out_shape = vec![1; bshape.len()];
            out_shape[0] = o;
            let mut in_shape = vec![1; bshape.len()];
            in_shape[1] = bshape[1];
            let output_axis = values.shape() == out_shape;
            ensure!(
                float_tensor(&values) && (output_axis || (o != 1 && values.shape() == in_shape)),
                "unsupported DoRA magnitude shape"
            );
            Some(Magnitude {
                values,
                alpha: alpha.unwrap_or(r as f32) / r as f32,
                output_axis,
                channels: bshape[1],
            })
        } else {
            None
        };
        let strength = if target.starts_with("model.diffusion_model.") {
            strengths.0
        } else {
            strengths.1
        };
        let s = if magnitude.is_some() || r == 0 {
            strength
        } else {
            strength * alpha.unwrap_or(r as f32) / r as f32
        };
        ensure!(
            s.is_finite() && magnitude.as_ref().is_none_or(|m| m.alpha.is_finite()),
            "nonfinite scale"
        );
        jobs.push(MergeJob {
            key: target.to_string(),
            w,
            delta,
            magnitude,
            o,
            i,
            r,
            s,
        });
    }
    ensure!(
        !jobs.is_empty() && used.len() == names.len(),
        "unsupported or orphan adapter tensors: {} of {}",
        names.len().saturating_sub(used.len()),
        names.len()
    );
    jobs.sort_by_key(|j| j.w.data().as_ptr() as usize);
    Ok(jobs)
}
