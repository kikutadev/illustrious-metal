//! SDXL VAE encoder and decoder.
use crate::gpu::{Precision, Tensor};
use crate::model::Model;
use crate::util::size;
use anyhow::{bail, ensure, Context, Result};
use std::fs;
use std::time::Instant;

pub fn read_png(path: &str, w: usize, h: usize) -> Result<Vec<f32>> {
    let mut decoder = png::Decoder::new(std::io::BufReader::new(fs::File::open(path)?));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info()?;
    ensure!(
        reader.info().width as usize == w && reader.info().height as usize == h,
        "init image must match output dimensions"
    );
    let mut buf = vec![0; reader.output_buffer_size().context("PNG buffer size")?];
    let info = reader.next_frame(&mut buf)?;
    ensure!(info.bit_depth == png::BitDepth::Eight, "PNG 8 bit");
    let rgb = match info.color_type {
        png::ColorType::Rgb => buf[..info.buffer_size()].to_vec(),
        png::ColorType::Rgba => buf[..info.buffer_size()]
            .chunks_exact(4)
            .flat_map(|p| p[..3].iter().copied())
            .collect(),
        png::ColorType::Grayscale => buf[..info.buffer_size()]
            .iter()
            .flat_map(|&x| [x, x, x])
            .collect(),
        png::ColorType::GrayscaleAlpha => buf[..info.buffer_size()]
            .chunks_exact(2)
            .flat_map(|p| [p[0]; 3])
            .collect(),
        _ => bail!("unsupported PNG color type"),
    };
    ensure!(rgb.len() == w * h * 3, "PNG pixel count");
    Ok(rgb.into_iter().map(|x| x as f32 / 127.5 - 1.).collect())
}
impl Model<'_> {
    fn pad_bottom_right(&self, x: &Tensor) -> Result<Tensor> {
        let y = self.g.activation(x.h + 1, x.w + 1, x.c, Precision::F32)?;
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                "pad_br",
                &[x.buffer(), y.buffer()],
                &[x.h as u32, x.w as u32, x.c as u32],
                size(y.n(), 1),
                256,
                false,
            )
        })?;
        Ok(y)
    }
    pub fn encode_mean(&self, rgb: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        Ok(self
            .encode_mean_unscaled(rgb, h, w)?
            .into_iter()
            .map(|v| v * 0.13025)
            .collect())
    }
    pub(crate) fn encode_mean_unscaled(&self, rgb: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        ensure!(
            self.state.batch.get() == 1 && rgb.len() == h * w * 3 && h % 8 == 0 && w % 8 == 0,
            "VAE input"
        );
        let p = "first_stage_model.encoder";
        let x = self.from_vec(rgb, h, w, 3)?;
        let mut x = self.conv(&x, &format!("{p}.conv_in"), 1, 1, 1)?;
        for i in 0..4 {
            for j in 0..2 {
                x = self.vae_res(x, &format!("{p}.down.{i}.block.{j}"))?;
            }
            if i < 3 {
                let pad = self.pad_bottom_right(&x)?;
                x = self.conv(&pad, &format!("{p}.down.{i}.downsample.conv"), 2, 0, 1)?;
            }
        }
        x = self.vae_res(x, &format!("{p}.mid.block_1"))?;
        x = self.attention(x, &format!("{p}.mid.attn_1"))?;
        x = self.vae_res(x, &format!("{p}.mid.block_2"))?;
        x = self.norm(&x, &format!("{p}.norm_out"), 1e-6, true)?;
        x = self.conv(&x, &format!("{p}.conv_out"), 1, 1, 1)?;
        x = self.conv(&x, "first_stage_model.quant_conv", 1, 0, 1)?;
        ensure!(
            x.h == h / 8 && x.w == w / 8 && x.c == 8,
            "VAE posterior shape"
        );
        let moments = self.g.read_tensor(&x)?;
        ensure!(
            moments.iter().all(|v| v.is_finite()),
            "nonfinite VAE posterior"
        );
        Ok(moments
            .chunks_exact(8)
            .flat_map(|p| p[..4].iter().copied())
            .collect())
    }
}

impl Model<'_> {
    pub(crate) fn vae_res(&self, x: Tensor, k: &str) -> Result<Tensor> {
        let fused = self.options.vae.vae_norm_fused
            && self.options.vae.vae_lowmem
            && self.options.inference.half_norm
            && self.options.conv.winograd
            && !self.options.compute.direct
            && self.state.batch.get() == 1
            && k.starts_with("first_stage_model.decoder.")
            && x.h * x.w >= 65536
            && x.c % 64 == 0;
        let early_skip = if fused
            && self
                .weights
                .convolution(&format!("{k}.conv1.weight"), x.c)?
                .co
                != x.c
        {
            let skip = self.conv(&x, &format!("{k}.nin_shortcut"), 1, 0, 1)?;
            self.g.flush()?;
            // The large pointwise-convolution cast is no longer needed.
            self.g.discard_scratch("half_linear");
            Some(skip)
        } else {
            None
        };
        let b = if fused {
            let key = format!("{k}.conv1");
            let wk = format!("{key}.weight");
            let bk = format!("{key}.bias");
            let co = self.weights.convolution(&wk, x.c)?.co;
            ensure!(
                self.weights.convolution(&wk, x.c)?.k == 3 && co % 64 == 0,
                "VAE norm fused shape"
            );
            let nw = self.weights.vector(&format!("{k}.norm1.weight"), x.c)?;
            let nb = self.weights.vector(&format!("{k}.norm1.bias"), x.c)?;
            let st = self.g.scratch("gn_stats", 32 * 8);
            let parts = (x.n() / 32).div_ceil(4096);
            let partial = self.g.scratch("gn_partial", 32 * parts * 8);
            let p = [
                (x.h * x.w) as u32,
                x.c as u32,
                32,
                1,
                1e-6f32.to_bits(),
                parts as u32,
            ];
            self.g.run(|cmd| {
                self.g.encode(
                    cmd,
                    "gn_partial",
                    &[x.buffer(), &partial],
                    &p,
                    size(32, parts),
                    256,
                    true,
                );
                self.g.encode(
                    cmd,
                    "gn_merge",
                    &[&partial, &st],
                    &p,
                    size(32, 1),
                    32,
                    false,
                );
            })?;
            self.winograd_conv(
                &x,
                &key,
                &wk,
                &bk,
                co,
                false,
                false,
                None,
                Some((&nw, &nb, &st)),
            )?
        } else {
            self.norm_conv(
                &x,
                &format!("{k}.norm1"),
                &format!("{k}.conv1"),
                1e-6,
                true,
                false,
                1,
                1,
                1,
            )?
        };
        let x = if let Some(skip) = early_skip {
            drop(x);
            self.g.flush()?;
            self.g.trim_arena();
            skip
        } else {
            x
        };
        let y = if self.options.vae.vae_lowmem {
            let half = self.options.inference.half_norm
                && !self.options.compute.direct
                && self.options.compute.tile == 64
                && self.options.compute.fragments
                && !self.options.compute.wide
                && !self.options.compute.packed
                && b.c > 4
                && b.c % 4 == 0;
            let norm = self.norm_store(
                &b,
                &format!("{k}.norm2"),
                1e-6,
                true,
                self.options.vae.vae_compact && !half,
                half,
            )?;
            drop(b);
            self.g.flush()?;
            self.g.trim_arena();
            if self.options.vae.vae_residual_fused
                && k.starts_with("first_stage_model.decoder.")
                && self.options.conv.winograd
                && !self.options.compute.direct
                && self.state.batch.get() == 1
                && x.c == norm.c
                && x.c % 64 == 0
                && x.h * x.w >= 256
                && x.buffer().is_unique()
            {
                let key = format!("{k}.conv2");
                let weight = format!("{key}.weight");
                let bias = format!("{key}.bias");
                ensure!(
                    self.weights.exact(&weight, &[x.c, x.c, 3, 3]).is_ok(),
                    "VAE residual convolution"
                );
                let y = self.winograd_conv(
                    &norm,
                    &key,
                    &weight,
                    &bias,
                    x.c,
                    half,
                    false,
                    Some(&x),
                    None,
                )?;
                drop(norm);
                self.g.flush()?;
                self.g.trim_arena();
                return Ok(y);
            }
            self.conv_input(&norm, &format!("{k}.conv2"), 1, 1, 1, half)?
        } else {
            let y = self.norm_conv(
                &b,
                &format!("{k}.norm2"),
                &format!("{k}.conv2"),
                1e-6,
                true,
                self.options.vae.vae_compact,
                1,
                1,
                1,
            )?;
            drop(b);
            y
        };
        let skip = if x.c != y.c {
            self.conv(&x, &format!("{k}.nin_shortcut"), 1, 0, 1)?
        } else {
            x
        };
        self.add(&y, &skip)?;
        drop(skip);
        if self.options.vae.vae_compact || self.options.vae.vae_lowmem {
            self.g.flush()?;
            if self.options.vae.vae_lowmem {
                self.g.trim_arena();
            }
        }
        Ok(y)
    }
    // Dense VAE attention already casts all three operands to half in every
    // tile. Pack each projection once instead, without changing accumulation.
    fn vae_attention_operand(&self, z: &Tensor, k: &str) -> Result<Tensor> {
        let x = self.conv(z, k, 1, 0, 1)?;
        let packed = self.g.activation(x.h, x.w, x.c, Precision::F16)?;
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                "cast_half",
                &[x.buffer(), packed.buffer()],
                &[x.n() as u32],
                size(x.n(), 1),
                256,
                false,
            )
        })?;
        Ok(packed)
    }

    pub(crate) fn attention(&self, x: Tensor, k: &str) -> Result<Tensor> {
        let begin = Instant::now();
        let z = self.norm(&x, &format!("{k}.norm"), 1e-6, false)?;
        let q = self.vae_attention_operand(&z, &format!("{k}.q"))?;
        let key = self.vae_attention_operand(&z, &format!("{k}.k"))?;
        let v = self.vae_attention_operand(&z, &format!("{k}.v"))?;
        drop(z);
        let n = x.h * x.w;
        let d = x.c;
        let out = self.g.activation(x.h, x.w, d, Precision::F32)?;
        let rows = self.options.attention.attn_rows.min(n);
        // The quadratic score tile is local to this attention block. Do not
        // retain it through the much larger full-resolution decoder layers.
        let scores = self.g.alloc(rows * n * 4);
        for base in (0..n).step_by(rows) {
            let r = rows.min(n - base);
            let p = [n, d, base, r].map(|x| x as u32);
            self.g
                .run(|cmd| {
                    self.g.encode(
                        cmd,
                        "scores",
                        &[q.buffer(), key.buffer(), &scores],
                        &p,
                        size(n.div_ceil(32), r.div_ceil(32)),
                        128,
                        true,
                    );
                    self.g
                        .encode(cmd, "softmax_rows", &[&scores], &p, size(r, 1), 256, true);
                    self.g.encode(
                        cmd,
                        "weighted",
                        &[&scores, v.buffer(), out.buffer()],
                        &p,
                        size(d.div_ceil(32), r.div_ceil(32)),
                        128,
                        true,
                    );
                })
                .with_context(|| format!("attention {k} base {base}"))?;
        }
        drop((q, key, v, scores));
        let y = self.conv(&out, &format!("{k}.proj_out"), 1, 0, 1)?;
        self.add(&y, &x)?;
        self.g.record("attention_total_including_projection", begin);
        Ok(y)
    }
    pub(crate) fn decode(&self, x: Tensor) -> Result<Tensor> {
        let p = "first_stage_model";
        let mut x = self.conv(&x, &format!("{p}.post_quant_conv"), 1, 0, 1)?;
        x = self.conv(&x, &format!("{p}.decoder.conv_in"), 1, 1, 1)?;
        x = self.vae_res(x, &format!("{p}.decoder.mid.block_1"))?;

        x = self.attention(x, &format!("{p}.decoder.mid.attn_1"))?;

        x = self.vae_res(x, &format!("{p}.decoder.mid.block_2"))?;
        for i in (0..4).rev() {
            for j in 0..3 {
                x = self.vae_res(x, &format!("{p}.decoder.up.{i}.block.{j}"))?;
            }
            if i > 0 {
                x = self.conv(&x, &format!("{p}.decoder.up.{i}.upsample.conv"), 1, 1, 2)?;
            }
        }
        self.norm_conv(
            &x,
            &format!("{p}.decoder.norm_out"),
            &format!("{p}.decoder.conv_out"),
            1e-6,
            true,
            self.options.vae.vae_compact,
            1,
            1,
            1,
        )
    }
}

fn read_vae_frame(input: &mut impl std::io::Read, row: &mut [f32], encode: bool) -> Result<()> {
    // An exclusive f32 slice can be initialized through its bytes: all
    // bit patterns are valid f32 values. The wire format is little endian.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(row.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(row))
    };
    input.read_exact(bytes)?;
    #[cfg(target_endian = "big")]
    for v in row.iter_mut() {
        *v = f32::from_bits(u32::from_le(v.to_bits()));
    }
    ensure!(
        row.iter()
            .all(|v| v.is_finite() && (!encode || (0. ..=1.).contains(v))),
        "invalid VAE input values"
    );
    Ok(())
}

/// Direct single-frame batch transport for ordinary VAEEncode/VAEDecode.
/// The wire layout is NHWC, with unnormalized SDXL latents and [0,1] RGB.
pub(crate) fn io_batch(args: &[String]) -> Result<()> {
    use crate::{args::Options, Checkpoint, Session, SessionConfig};
    use std::io::{Seek, SeekFrom, Write};
    use std::path::Path;
    ensure!(
        args.len() == 7,
        "vae-io CHECKPOINT encode|decode INPUT_F32 WIDTH HEIGHT COUNT OUTPUT_F32"
    );
    let encode = match args[1].as_str() {
        "encode" => true,
        "decode" => false,
        _ => bail!("expected encode or decode"),
    };
    let (w, h, count): (usize, usize, usize) =
        (args[3].parse()?, args[4].parse()?, args[5].parse()?);
    let minimum = if encode { 256 } else { 64 };
    ensure!(
        (minimum..=2048).contains(&w)
            && (minimum..=2048).contains(&h)
            && w % 32 == 0
            && h % 32 == 0
            && (1..=32).contains(&count)
            && w * h * count <= 16 * 1024 * 1024,
        "invalid VAE geometry or batch"
    );
    let out = Path::new(&args[6]);
    ensure!(!out.exists(), "output already exists");
    let stride = if encode { w * h * 3 } else { w / 8 * h / 8 * 4 };
    let mut input = fs::File::open(&args[2])?;
    ensure!(
        input.metadata()?.len() == (stride * count * 4) as u64,
        "invalid VAE input size"
    );
    // Preflight every frame before opening the checkpoint, but never retain
    // the entire batch in RAM. Revalidate when consuming the input.
    let mut row = vec![0.0f32; stride];
    for _ in 0..count {
        read_vae_frame(&mut input, &mut row, encode)?;
    }
    input.seek(SeekFrom::Start(0))?;
    let mut opts=Options::parse(&"--preset stream --direct-weight-read --vae-norm-fused --vae-residual-fused --vae-wg-up --vae-wg4 --wg-aligned".split_whitespace().map(str::to_owned).collect::<Vec<_>>())?;
    opts.apply_preset("render")?;
    let mut config = SessionConfig::parse(&opts, "render", false)?;
    // Cache only actual prepared VAE weights, not the U-Net. One image's
    // activations at a time; a small resident budget is used only for batches.
    config.weights.resident = count > 1;
    config.weights.resident_limit = 256 * 1048576;
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    let start = Instant::now();
    let checkpoint = unsafe { Checkpoint::open(&args[0])? };
    let session = Session::new(&checkpoint, config)?;
    for i in 0..count {
        read_vae_frame(&mut input, &mut row, encode)?;
        let output = objc::rc::autoreleasepool(|| -> Result<Vec<f32>> {
            let model = session.model();
            let values = if encode {
                for v in &mut row {
                    *v = *v * 2. - 1.;
                }
                model.encode_mean_unscaled(&row, h, w)?
            } else {
                let x = model.from_vec(&row, h / 8, w / 8, 4)?;
                let image = model.decode(x)?;
                let mut rgb = model.g.read_tensor(&image)?;
                ensure!(rgb.iter().all(|v| v.is_finite()), "nonfinite decoded image");
                for v in &mut rgb {
                    *v = (*v * 0.5 + 0.5).clamp(0., 1.);
                }
                rgb
            };
            model.g.flush()?;
            model.g.clear_scratch()?;
            Ok(values)
        })?;
        ensure!(
            output.len() == if encode { w / 8 * h / 8 * 4 } else { w * h * 3 },
            "invalid VAE output shape"
        );
        tmp.write_all(crate::util::bytes(&output))?;
        eprintln!("decoded {}/{}", i + 1, count);
    }
    tmp.persist_noclobber(out)?;
    let model = session.model();
    println!(
        "{}",
        serde_json::json!({"mode":args[1],"images":count,"seconds":start.elapsed().as_secs_f64(),"cached_weight_bytes":model.weights.cached_bytes(),"sampled_metal_peak_bytes":model.g.peak_bytes(),"weight_metrics":model.weights.metrics()})
    );
    Ok(())
}

#[cfg(test)]
mod io_tests {
    use super::*;
    #[test]
    fn invalid_io_never_opens_checkpoint_or_publishes() -> Result<()> {
        let d = tempfile::tempdir()?;
        let src = d.path().join("input.f32");
        let out = d.path().join("output.f32");
        let args = |mode: &str, w: &str, h: &str, n: &str| {
            vec![
                "missing-checkpoint".into(),
                mode.into(),
                src.to_string_lossy().into_owned(),
                w.into(),
                h.into(),
                n.into(),
                out.to_string_lossy().into_owned(),
            ]
        };
        fs::write(&src, crate::util::bytes(&[0f32]))?;
        assert!(io_batch(&args("decode", "64", "64", "1"))
            .unwrap_err()
            .to_string()
            .contains("size"));
        assert!(io_batch(&args("decode", "65", "64", "1"))
            .unwrap_err()
            .to_string()
            .contains("geometry"));
        fs::write(&src, crate::util::bytes(&vec![f32::NAN; 8 * 8 * 4]))?;
        assert!(io_batch(&args("decode", "64", "64", "1"))
            .unwrap_err()
            .to_string()
            .contains("values"));
        fs::write(&src, crate::util::bytes(&vec![1.1f32; 256 * 256 * 3]))?;
        assert!(io_batch(&args("encode", "256", "256", "1"))
            .unwrap_err()
            .to_string()
            .contains("values"));
        let mut batch = vec![0f32; 2 * 8 * 8 * 4];
        *batch.last_mut().unwrap() = f32::INFINITY;
        fs::write(&src, crate::util::bytes(&batch))?;
        assert!(io_batch(&args("decode", "64", "64", "2"))
            .unwrap_err()
            .to_string()
            .contains("values"));
        assert!(!out.exists());
        Ok(())
    }
}
