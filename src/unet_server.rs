//! Persistent local SDXL epsilon predictor, one request at a time over stdio.
//! JSON header line followed by little-endian FP32 NHWC latent, context and ADM.
use crate::{args::Options, util::bytes, Checkpoint, Session, SessionConfig};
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
                    .all(|&v| (32..=256).contains(&v) && v % 4 == 0),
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
    let mut raw = vec![0u8; count * 4];
    input.read_exact(&mut raw)?;
    let out = raw
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect::<Vec<_>>();
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "nonfinite predictor input"
    );
    Ok(out)
}
pub(crate) fn run(args: &[String]) -> Result<()> {
    let path = args
        .first()
        .context("unet-server CHECKPOINT [--lora FILE --lora-scale N --lora-clip-scale 0]")?;
    // Fixed streaming kernel policy; only native U-Net LoRA is accepted.
    let opts = Options::parse(&args[1..])?;
    let mut config = SessionConfig::new(crate::Preset::Stream)?.direct_reads(1, 0)?;
    // Reject all ordinary render options rather than silently ignoring them.
    ensure!(
        args[1..]
            .iter()
            .filter(|s| s.starts_with("--"))
            .all(|s| matches!(s.as_str(), "--lora" | "--lora-scale" | "--lora-clip-scale")),
        "unet-server only supports adapter options"
    );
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
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    output.write_all(b"ready\n")?;
    output.flush()?;
    let mut previous_context: Option<(usize, Vec<f32>)> = None;
    loop {
        let mut line = Vec::new();
        if input.by_ref().take(4096).read_until(b'\n', &mut line)? == 0 {
            break;
        }
        ensure!(line.last() == Some(&b'\n'), "invalid predictor header");
        let v: serde_json::Value = serde_json::from_slice(&line)?;
        ensure!(
            v.as_object().is_some_and(|o| o.len() == 5),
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
        // Bound cached K/V to one exact context layout. In particular, alternating
        // regions, prompts, or batch layouts cannot grow the cache without limit.
        if !previous_context.as_ref().is_some_and(|(b, c)| {
            *b == req.batch
                && c.len() == context.len()
                && c.iter()
                    .zip(&context)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        }) {
            model.state.kv_cache.borrow_mut().clear();
            previous_context = Some((req.batch, context.clone()));
        }
        let result = objc::rc::autoreleasepool(|| -> Result<Vec<f32>> {
            model.weights.begin_step()?;
            let x = model.g.upload(&x, req.height * req.batch, req.width, 4)?;
            let y = model.unet_adm(x, &context, &adm, req.timestep, req.batch)?;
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
    }
}
