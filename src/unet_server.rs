//! Persistent local SDXL epsilon predictor, one request at a time over stdio.
//! JSON header line followed by little-endian FP32 NHWC latent, context and ADM.
use crate::{
    args::Options, unet::ControlResiduals, util::bytes, Checkpoint, Session, SessionConfig,
};
use anyhow::{ensure, Context, Result};
use std::io::{self, BufRead, Read, Write};

struct Request {
    batch: usize,
    width: usize,
    height: usize,
    tokens: usize,
    timestep: f32,
}
impl Request {
    fn validate(&self) -> Result<()> {
        ensure!(
            (1..=2).contains(&self.batch)
                && [self.width, self.height]
                    .iter()
                    .all(|&v| (8..=256).contains(&v) && v % 4 == 0),
            "invalid SDXL latent dimensions"
        );
        ensure!(
            (1..=8 * 77).contains(&self.tokens)
                && self.timestep.is_finite()
                && (0.0..=999.0).contains(&self.timestep),
            "invalid SDXL context/timestep"
        );
        Ok(())
    }
}
fn read_f32(input: &mut impl Read, count: usize) -> Result<Vec<f32>> {
    // Read into initialized float storage directly; all IEEE-754 bit patterns
    // are valid f32 values. Decode the little-endian wire format explicitly.
    let mut out = vec![0f32; count];
    let raw = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), count * 4) };
    input.read_exact(raw)?;
    #[cfg(target_endian = "big")]
    for value in &mut out {
        *value = f32::from_bits(value.to_bits().swap_bytes());
    }
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "nonfinite predictor input"
    );
    Ok(out)
}
// The bridge transmits native FP16 residuals without widening them on the
// wire. Decode exactly to the same f32 values used by the Metal addition.
fn read_f16(input: &mut impl Read, count: usize) -> Result<Vec<f32>> {
    let mut raw = [0u8; 65536];
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let n = (count - out.len()).min(raw.len() / 2);
        input.read_exact(&mut raw[..n * 2])?;
        for b in raw[..n * 2].chunks_exact(2) {
            let value = half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32();
            ensure!(value.is_finite(), "nonfinite predictor control input");
            out.push(value);
        }
    }
    Ok(out)
}
// SDXL's nine down blocks have three spatial scales. The output residuals
// are applied to the corresponding saved skip in reverse order.
fn control_shape(req: &Request, index: usize) -> (usize, usize, usize) {
    let block = if index < 9 {
        index
    } else if index == 9 {
        8
    } else {
        18 - index
    };
    let channels = [320, 320, 320, 320, 640, 640, 640, 1280, 1280][block];
    let scale = if block < 3 {
        1
    } else if block < 6 {
        2
    } else {
        4
    };
    (req.height * req.batch / scale, req.width / scale, channels)
}
// Small exact-match LRU. Slot identity is assigned only after comparison,
// never inferred from a potentially colliding hash or a reshaped batch.
struct ContextSlots {
    slots: Vec<Option<(usize, Vec<f32>, u64)>>,
    clock: u64,
}
impl ContextSlots {
    fn new(capacity: usize) -> Self {
        Self {
            slots: vec![None; capacity],
            clock: 0,
        }
    }
    fn select(&mut self, batch: usize, context: &[f32]) -> (u64, bool) {
        self.clock += 1;
        let hit = self.slots.iter().position(|s| {
            s.as_ref().is_some_and(|(b, c, _)| {
                *b == batch
                    && c.len() == context.len()
                    && c.iter()
                        .zip(context)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            })
        });
        let slot = hit.unwrap_or_else(|| {
            self.slots
                .iter()
                .position(Option::is_none)
                .unwrap_or_else(|| {
                    self.slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, s)| s.as_ref().unwrap().2)
                        .unwrap()
                        .0
                })
        });
        if let Some(i) = hit {
            self.slots[i].as_mut().unwrap().2 = self.clock;
        } else {
            self.slots[slot] = Some((batch, context.to_vec(), self.clock));
        }
        (slot as u64, hit.is_some())
    }
}
pub(crate) fn run(args: &[String]) -> Result<()> {
    let path = args
        .first()
        .context("unet-server CHECKPOINT [--lora FILE --lora-scale N --lora-clip-scale 0]")?;
    // Fixed streaming kernel policy; only native U-Net LoRA is accepted.
    let opts = Options::parse(&args[1..])?;
    ensure!(
        opts.only(&[
            "--kv-contexts",
            "--resident-mib",
            "--weight-read-threads",
            "--weight-prefetch-mib",
            "--control-overlay"
        ]),
        "unsupported unet-server option"
    );
    let slots = opts.num("--kv-contexts", 1)?;
    ensure!((1..=2).contains(&slots), "kv-contexts must be 1 or 2");
    let resident = opts.num("--resident-mib", 0)?;
    ensure!(resident <= 8192, "predictor resident-mib must be 0..8192");
    let mut config = SessionConfig::new(crate::Preset::Stream)?.direct_reads(
        opts.num("--weight-read-threads", 1)?,
        opts.num("--weight-prefetch-mib", 0)?,
    )?;
    config.weights.resident_limit = resident as u64 * 1048576;
    config.weights.resident = resident > 0;
    let control_overlay = opts.get("--control-overlay").map(str::to_owned);
    for (p, m, c) in opts.loras {
        let m = m.unwrap_or(1.);
        ensure!(
            c.unwrap_or(m) == 0.,
            "external predictor requires native CLIP scale zero"
        );
        config = config.with_lora_strengths(p, m, 0.)?;
    }
    let ckpt = unsafe { Checkpoint::open(path)? };
    let session = Session::new_scoped(&ckpt, config, false)?;
    let model = session.model();
    if let Some(path) = control_overlay {
        let bytes = model.weights.export_control_overlay(&path)?;
        eprintln!("control_overlay_bytes={bytes}");
    }

    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    output.write_all(b"ready\n")?;
    output.flush()?;
    let mut contexts = ContextSlots::new(slots);
    let mut context_hits = 0u64;
    let mut context_misses = 0u64;
    let mut control_wire_bytes = 0u64;
    let mut control_f32_bytes = 0u64;
    loop {
        let mut line = Vec::new();
        if input.by_ref().take(4096).read_until(b'\n', &mut line)? == 0 {
            break;
        }
        ensure!(line.last() == Some(&b'\n'), "invalid predictor header");
        let v: serde_json::Value = serde_json::from_slice(&line)?;
        ensure!(
            v.as_object().is_some_and(|o| o.len() == 5
                || (o.len() == 6 && o.contains_key("control"))
                || (o.len() == 7 && o.contains_key("control") && o.contains_key("control_half"))),
            "predictor header fields"
        );
        let int = |k: &str| -> Result<usize> {
            Ok(usize::try_from(
                v[k].as_u64().context("predictor integer field")?,
            )?)
        };
        let req = Request {
            batch: int("batch")?,
            width: int("width")?,
            height: int("height")?,
            tokens: int("tokens")?,
            timestep: v["timestep"].as_f64().context("predictor timestep")? as f32,
        };
        req.validate()?;
        let n = req.batch * req.width * req.height * 4;
        let x = read_f32(&mut input, n)?;
        let context = read_f32(&mut input, req.batch * req.tokens * 2048)?;
        let adm = read_f32(&mut input, req.batch * 2816)?;
        let mask = if v.get("control").is_some() {
            int("control")?
        } else {
            0
        };
        ensure!(mask < (1 << 19), "invalid control residual mask");
        let half_mask = if v.get("control_half").is_some() {
            int("control_half")?
        } else {
            0
        };
        ensure!(half_mask & !mask == 0, "invalid control half mask");
        let mut control: ControlResiduals = std::array::from_fn(|_| None);
        for (i, entry) in control.iter_mut().enumerate() {
            if mask & (1 << i) != 0 {
                let (h, w, c) = control_shape(&req, i);
                let residual = if half_mask & (1 << i) != 0 {
                    read_f16(&mut input, h * w * c)?
                } else {
                    read_f32(&mut input, h * w * c)?
                };
                control_wire_bytes +=
                    (h * w * c * if half_mask & (1 << i) != 0 { 2 } else { 4 }) as u64;
                control_f32_bytes += (h * w * c * 4) as u64;
                // Exact zero strength must follow the ordinary predictor path.
                if residual.iter().any(|&v| v != 0.) {
                    *entry = Some(residual);
                }
            }
        }
        let (slot, hit) = contexts.select(req.batch, &context);
        if hit {
            context_hits += 1;
        } else {
            context_misses += 1;
            model.state.external_context.borrow_mut().remove(&slot);
            model.state.external_adm.borrow_mut().remove(&slot);
            model
                .state
                .kv_cache
                .borrow_mut()
                .retain(|(_, id), _| *id != slot);
        }
        model.state.context_id.set(slot);
        let result = objc::rc::autoreleasepool(|| -> Result<Vec<f32>> {
            model.weights.begin_step()?;
            let x = model.g.upload(&x, req.height * req.batch, req.width, 4)?;
            let y = model.unet_adm(
                x,
                &context,
                &adm,
                req.timestep,
                req.batch,
                (mask != 0).then_some(&control),
            )?;
            let result = model.g.read_tensor(&y)?;
            model.weights.finish_step()?;
            ensure!(
                result.len() == n && result.iter().all(|v| v.is_finite()),
                "invalid predictor result"
            );
            Ok(result)
        })?;
        output.write_all(&bytes(&result))?;
        output.flush()?;
    }
    model.g.flush()?;
    eprintln!(
        "predictor context hits={context_hits} misses={context_misses} control_wire_bytes={control_wire_bytes} control_f32_bytes={control_f32_bytes} adm_hits={} sampled_metal_peak_bytes={} resident_bytes={} weight_metrics={}",
        model.state.external_adm_hits.get(), model.g.peak_bytes(), model.weights.cached_bytes(), model.weights.metrics()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn context_slots_compare_bits_batch_and_evict_lru() {
        let mut c = ContextSlots::new(2);
        assert_eq!(c.select(1, &[1., 0.]), (0, false));
        assert_eq!(c.select(1, &[1., -0.]), (1, false));
        assert_eq!(c.select(1, &[1., 0.]), (0, true));
        assert_eq!(c.select(2, &[1., 0.]), (1, false));
        assert_eq!(c.select(1, &[1., 0.]), (0, true));
        assert_eq!(c.select(1, &[1., -0.]), (1, false));
        let mut c = ContextSlots::new(1);
        assert_eq!(c.select(1, &[1.]), (0, false));
        assert_eq!(c.select(1, &[2.]), (0, false));
        assert_eq!(c.select(1, &[1.]), (0, false));
    }
    #[test]
    fn half_control_wire_is_exact() {
        let words = [0u16, 0x8000, 1, 0x3c00, 0x7bff, 0xbc00];
        let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let values = read_f16(&mut raw.as_slice(), words.len()).unwrap();
        for (word, value) in words.into_iter().zip(values) {
            assert_eq!(
                half::f16::from_bits(word).to_f32().to_bits(),
                value.to_bits()
            );
        }
        assert!(read_f16(&mut &[0, 0x7c][..], 1).is_err());
        assert!(read_f16(&mut &[0][..], 1).is_err());
    }
    #[test]
    fn protocol_validation() {
        let mut r = Request {
            batch: 2,
            width: 96,
            height: 144,
            tokens: 77,
            timestep: 999.,
        };
        assert!(r.validate().is_ok());
        r.width = 8;
        r.height = 12;
        assert!(r.validate().is_ok());
        r.width = 7;
        assert!(r.validate().is_err());
        r.width = 8;
        r.batch = 3;
        assert!(r.validate().is_err());
        r.batch = 1;
        r.tokens = 0;
        assert!(r.validate().is_err());
        r.tokens = 77;
        r.timestep = f32::NAN;
        assert!(r.validate().is_err());
        assert!(read_f32(&mut &f32::NAN.to_le_bytes()[..], 1).is_err());
        assert!(read_f32(&mut &[0u8; 3][..], 1).is_err());
        let values = [0f32, -0., 1.25, -73.5];
        let wire = values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>();
        assert_eq!(
            read_f32(&mut wire.as_slice(), values.len())
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
