// Native SDXL epsilon U-Net. Weight names are the original LDM checkpoint names.
use crate::gpu::{Precision, Tensor};
use crate::model::Model;

use crate::util::bytes;
use crate::util::size;
use anyhow::{ensure, Context, Result};

use std::fs;
use std::time::Instant;

// SDXL control residual order: down blocks 0..8, middle, up skip blocks 0..8.
pub(crate) enum ControlResidual {
    Float(Vec<f32>),
    Half(Vec<u16>),
}
impl ControlResidual {
    pub(crate) fn nonzero(&self) -> bool {
        match self {
            Self::Float(v) => v.iter().any(|&x| x != 0.),
            Self::Half(v) => v.iter().any(|&x| x & 0x7fff != 0),
        }
    }
    fn storage(&self) -> (&[u8], usize, bool) {
        match self {
            Self::Float(v) => (bytes(v), v.len(), false),
            Self::Half(v) => (bytes(v), v.len(), true),
        }
    }
}
pub(crate) type ControlResiduals = [Option<ControlResidual>; 19];
fn sinusoidal(t: f32, d: usize) -> Vec<f32> {
    let a: Vec<f32> = (0..d / 2)
        .map(|i| t * (-10000f32.ln() * i as f32 / (d / 2) as f32).exp())
        .collect();
    a.iter()
        .map(|v| v.cos())
        .chain(a.iter().map(|v| v.sin()))
        .collect()
}
impl Model<'_> {
    fn save_skip(&self, x: &Tensor) -> Result<Tensor> {
        x.require(Precision::F32)?;
        if !self.options.inference.half_skips {
            return Ok(x.clone());
        }
        let z = self.g.activation(x.h, x.w, x.c, Precision::F16)?;
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                "cast_half",
                &[x.buffer(), z.buffer()],
                &[x.n() as u32],
                size(x.n(), 1),
                256,
                false,
            )
        })?;
        Ok(z)
    }

    pub(crate) fn from_vec(&self, v: &[f32], h: usize, w: usize, c: usize) -> Result<Tensor> {
        self.g.upload(v, h, w, c)
    }
    fn silu(&self, x: &Tensor) -> Result<()> {
        x.require(Precision::F32)?;
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                "silu_inplace",
                &[x.buffer()],
                &[x.n() as u32],
                size(x.n(), 1),
                256,
                false,
            )
        })
    }
    pub(crate) fn linear(&self, x: &Tensor, key: &str) -> Result<Tensor> {
        self.conv(x, key, 1, 0, 1)
    }
    fn cat(&self, x: &Tensor, y: &Tensor) -> Result<Tensor> {
        x.require(Precision::F32)?;
        ensure!(x.h == y.h && x.w == y.w, "concat");
        let z = self.g.activation(x.h, x.w, x.c + y.c, Precision::F32)?;
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                if y.precision() == Precision::F16 {
                    "concatenate_half"
                } else {
                    "concatenate"
                },
                &[x.buffer(), y.buffer(), z.buffer()],
                &[(x.h * x.w) as u32, x.c as u32, y.c as u32, 0],
                size(z.n(), 1),
                256,
                false,
            )
        })?;
        Ok(z)
    }
    fn apply_control(&self, h: &Tensor, residual: Option<&ControlResidual>) -> Result<()> {
        if let Some(v) = residual {
            let (data, n, half) = v.storage();
            h.require(Precision::F32)?;
            ensure!(n == h.n(), "control residual shape");
            let r = self.g.data(data);
            self.g.run(|cmd| {
                self.g.encode(
                    cmd,
                    if half {
                        "add_half_inplace"
                    } else {
                        "add_inplace"
                    },
                    &[h.buffer(), &r],
                    &[n as u32],
                    size(n, 1),
                    256,
                    false,
                )
            })?;
        }
        Ok(())
    }
    fn cat_control(
        &self,
        x: &Tensor,
        y: &Tensor,
        residual: Option<&ControlResidual>,
    ) -> Result<Tensor> {
        let Some(v) = residual else {
            return self.cat(x, y);
        };
        if y.precision() == Precision::F32 {
            self.apply_control(y, Some(v))?;
            return self.cat(x, y);
        }
        x.require(Precision::F32)?;
        ensure!(x.h == y.h && x.w == y.w, "control concat");
        let (data, n, half) = v.storage();
        ensure!(n == y.n(), "control residual shape");
        let r = self.g.data(data);
        let z = self.g.activation(x.h, x.w, x.c + y.c, Precision::F32)?;
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                if half {
                    "concatenate_half_control_half"
                } else {
                    "concatenate_half_control"
                },
                &[x.buffer(), y.buffer(), &r, z.buffer()],
                &[(x.h * x.w) as u32, x.c as u32, y.c as u32],
                size(z.n(), 1),
                256,
                false,
            )
        })?;
        Ok(z)
    }
    fn res(&self, x: Tensor, emb: &Tensor, p: &str) -> Result<Tensor> {
        let timing = std::env::var_os("ILLUSTRIOUS_BLOCK_TIMING").is_some();
        if timing {
            self.g.flush()?;
        }
        let start = Instant::now();

        let b = self.norm_conv(
            &x,
            &format!("{p}.in_layers.0"),
            &format!("{p}.in_layers.2"),
            1e-5,
            true,
            false,
            1,
            1,
            1,
        )?;
        let e = self.linear(emb, &format!("{p}.emb_layers.1"))?;
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                "broadcast_batch",
                &[b.buffer(), e.buffer()],
                &[
                    b.n() as u32,
                    b.c as u32,
                    (b.n() / self.state.batch.get()) as u32,
                ],
                size(b.n(), 1),
                256,
                false,
            )
        })?;
        drop(e);
        let y = self.norm_conv(
            &b,
            &format!("{p}.out_layers.0"),
            &format!("{p}.out_layers.3"),
            1e-5,
            true,
            false,
            1,
            1,
            1,
        )?;
        drop(b);
        let skip = if x.c == y.c {
            x
        } else {
            self.linear(&x, &format!("{p}.skip_connection"))?
        };
        self.add(&y, &skip)?;
        if timing {
            self.g.flush()?;
            eprintln!("BLOCK res {p} {:.9}", start.elapsed().as_secs_f64());
        }
        Ok(y)
    }
    fn trace(&self, _x: &Tensor, _name: &str) -> Result<()> {
        if let Ok(dir) = std::env::var("ILLUSTRIOUS_TRACE_DIR") {
            let v = self.g.read_tensor(&_x)?;
            fs::write(format!("{dir}/{_name}.f32"), bytes(&v))?;
        }
        Ok(())
    }
    pub fn unet(
        &self,
        x: Tensor,
        context: &[f32],
        pooled: &[f32],
        t: f32,
        stop: usize,
    ) -> Result<Tensor> {
        self.unet_impl(x, context, pooled, t, stop, None, None)
    }
    // Normalized input, context and fully embedded ADM from an external sampler.
    pub(crate) fn unet_adm(
        &self,
        x: Tensor,
        context: &[f32],
        adm: &[f32],
        t: f32,
        batch: usize,
        control: Option<&ControlResiduals>,
    ) -> Result<Tensor> {
        ensure!(
            (1..=2).contains(&batch) && self.state.batch.get() == 1,
            "external UNet batch"
        );
        self.state.batch.set(batch);
        let result = self.unet_impl(x, context, &[], t, 0, Some(adm), control);
        self.state.batch.set(1);
        result
    }
    pub fn unet_pair(
        &self,
        x: &Tensor,
        pos: &[f32],
        pp: &[f32],
        neg: &[f32],
        np: &[f32],
        t: f32,
        stop: usize,
    ) -> Result<Tensor> {
        ensure!(
            self.state.batch.get() == 1
                && pos.len() == neg.len()
                && pp.len() == 1280
                && np.len() == 1280,
            "CFG batch inputs"
        );
        let joined = self.g.activation(x.h * 2, x.w, x.c, Precision::F32)?;
        // Blit two copies of the input. Queue order retains source until both finish.
        self.g.run(|cmd| {
            self.g.account_resources(&[x.buffer(), joined.buffer()], 2);
            self.g.end_encoder();
            let e = cmd.new_blit_command_encoder();
            for i in 0..2 {
                e.copy_from_buffer(
                    x.buffer(),
                    0,
                    joined.buffer(),
                    (i * x.n() * 4) as u64,
                    (x.n() * 4) as u64,
                );
            }
            e.end_encoding();
        })?;
        let ctx = [pos, neg].concat();
        let pool = [pp, np].concat();
        self.state.batch.set(2);
        let result = self.unet_impl(joined, &ctx, &pool, t, stop, None, None);
        self.state.batch.set(1);
        result
    }
    fn unet_impl(
        &self,
        x: Tensor,
        context: &[f32],
        pooled: &[f32],
        t: f32,
        stop: usize,
        adm_override: Option<&[f32]>,
        control: Option<&ControlResiduals>,
    ) -> Result<Tensor> {
        let batch = self.state.batch.get();
        let p = "model.diffusion_model";
        ensure!(
            context.len() % (2048 * batch) == 0
                && adm_override.map_or(pooled.len() == 1280 * batch, |a| a.len() == 2816 * batch)
                && x.h % (4 * batch) == 0
                && x.w % 4 == 0,
            "SDXL inputs"
        );
        if self.options.attention.kv && adm_override.is_none() {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for v in context {
                v.to_bits().hash(&mut h);
            }
            self.state.context_id.set(h.finish());
        }
        let slot = self.state.context_id.get();
        let ctx = if adm_override.is_some() {
            let hit = self.state.external_context.borrow().get(&slot).cloned();
            match hit {
                Some(ctx) => ctx,
                None => {
                    let ctx =
                        self.from_vec(context, batch, context.len() / (2048 * batch), 2048)?;
                    self.state
                        .external_context
                        .borrow_mut()
                        .insert(slot, ctx.clone());
                    ctx
                }
            }
        } else {
            self.from_vec(context, batch, context.len() / (2048 * batch), 2048)?
        };
        let mut adm = Vec::with_capacity(batch * 2816);
        if let Some(a) = adm_override {
            adm.extend_from_slice(a);
        } else {
            for branch in 0..batch {
                adm.extend_from_slice(&pooled[branch * 1280..(branch + 1) * 1280]);
                for a in self.state.conditioning_size.get().unwrap_or([
                    x.h / batch * 8,
                    x.w * 8,
                    0,
                    0,
                    x.h / batch * 8,
                    x.w * 8,
                ]) {
                    adm.extend(sinusoidal(a as f32, 256));
                }
            }
        }
        let te = self.from_vec(&sinusoidal(t, 320).repeat(batch), batch, 1, 320)?;
        let e = self.linear(&te, &format!("{p}.time_embed.0"))?;
        self.silu(&e)?;
        let emb = self.linear(&e, &format!("{p}.time_embed.2"))?;
        drop(e);
        let cached = if adm_override.is_some() {
            self.state
                .external_adm
                .borrow()
                .get(&slot)
                .and_then(|(key, value)| {
                    (key.len() == adm.len()
                        && key
                            .iter()
                            .zip(&adm)
                            .all(|(x, y)| x.to_bits() == y.to_bits()))
                    .then(|| value.clone())
                })
        } else {
            None
        };
        let a = match cached {
            Some(a) => {
                self.state
                    .external_adm_hits
                    .set(self.state.external_adm_hits.get() + 1);
                a
            }
            None => {
                let te = self.from_vec(&adm, batch, 1, 2816)?;
                let e = self.linear(&te, &format!("{p}.label_emb.0.0"))?;
                self.silu(&e)?;
                let a = self.linear(&e, &format!("{p}.label_emb.0.2"))?;
                if adm_override.is_some() {
                    self.state
                        .external_adm
                        .borrow_mut()
                        .insert(slot, (adm, a.clone()));
                }
                a
            }
        };
        self.add(&emb, &a)?;
        drop(a);
        self.silu(&emb)?;
        let mut h = self.conv(&x, &format!("{p}.input_blocks.0.0"), 1, 1, 1)?;
        self.apply_control(&h, control.and_then(|c| c[0].as_ref()))?;
        self.trace(&h, "down0")?;
        if stop == 1 {
            return Ok(h);
        }
        let mut skip = vec![self.save_skip(&h)?];
        let reuse = self.state.deep_enabled.get() && self.state.deep_reuse.get() && stop == 0;
        for i in 1..if reuse { 6 } else { 9 } {
            let k = format!("{p}.input_blocks.{i}");
            if i == 3 || i == 6 {
                h = self.conv(&h, &format!("{k}.0.op"), 2, 1, 1)?;
            } else {
                h = self.res(h, &emb, &format!("{k}.0"))?;
                if i >= 4 {
                    h = self.spatial(h, &ctx, &format!("{k}.1"), if i >= 7 { 10 } else { 2 })?;
                }
            }

            self.apply_control(&h, control.and_then(|c| c[i].as_ref()))?;
            self.trace(&h, &format!("down{i}"))?;
            if stop == i + 1 {
                return Ok(h);
            }
            skip.push(self.save_skip(&h)?);
        }
        if reuse {
            h = self
                .state
                .deep_feature
                .borrow()
                .as_ref()
                .context("missing deep cache")?
                .clone();
        } else {
            h = self.res(h, &emb, &format!("{p}.middle_block.0"))?;
            h = self.spatial(h, &ctx, &format!("{p}.middle_block.1"), 10)?;
            h = self.res(h, &emb, &format!("{p}.middle_block.2"))?;
            self.apply_control(&h, control.and_then(|c| c[9].as_ref()))?;
            self.trace(&h, "middle")?;
            if stop == 10 {
                return Ok(h);
            }
        }
        for i in if reuse { 3 } else { 0 }..9 {
            let k = format!("{p}.output_blocks.{i}");
            let saved = skip.pop().context("missing skip")?;
            let cat = self.cat_control(&h, &saved, control.and_then(|c| c[10 + i].as_ref()))?;
            drop(saved);
            drop(h);
            h = self.res(cat, &emb, &format!("{k}.0"))?;
            if i < 6 {
                h = self.spatial(h, &ctx, &format!("{k}.1"), if i < 3 { 10 } else { 2 })?;
            }
            if i == 2 || i == 5 {
                h = self.conv(&h, &format!("{k}.2.conv"), 1, 1, 2)?;
            }
            if i == 2 && self.state.deep_enabled.get() && stop == 0 {
                *self.state.deep_feature.borrow_mut() = Some(h.clone());
            }

            self.trace(&h, &format!("up{i}"))?;
            if stop == 11 + i {
                return Ok(h);
            }
        }
        let z = self.norm(&h, &format!("{p}.out.0"), 1e-5, true)?;
        self.conv(&z, &format!("{p}.out.2"), 1, 1, 1)
    }
}
