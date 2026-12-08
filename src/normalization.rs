use crate::gpu::{Precision, Tensor};
use crate::model::Model;
use crate::util::size;
use anyhow::{ensure, Result};
use std::time::Instant;

impl Model<'_> {
    pub(crate) fn norm(&self, x: &Tensor, key: &str, eps: f32, activate: bool) -> Result<Tensor> {
        self.norm_impl(x, key, eps, activate, false)
    }
    // Only opt in for uniquely owned activation buffers, never residual/skip tensors.
    fn norm_impl(
        &self,
        x: &Tensor,
        key: &str,
        eps: f32,
        activate: bool,
        reuse: bool,
    ) -> Result<Tensor> {
        self.norm_store(x, key, eps, activate, reuse, false)
    }
    pub(crate) fn norm_conv(
        &self,
        x: &Tensor,
        norm_key: &str,
        conv_key: &str,
        eps: f32,
        activate: bool,
        reuse: bool,
        stride: usize,
        pad: usize,
        up: usize,
    ) -> Result<Tensor> {
        let half = self.options.inference.half_norm
            && !self.options.compute.direct
            && self.options.compute.tile == 64
            && self.options.compute.fragments
            && !self.options.compute.wide
            && !self.options.compute.packed
            && x.c > 4
            && x.c % 4 == 0;
        let a = self.norm_store(x, norm_key, eps, activate, reuse && !half, half)?;
        self.conv_input(&a, conv_key, stride, pad, up, half)
    }
    pub(crate) fn norm_store(
        &self,
        x: &Tensor,
        key: &str,
        eps: f32,
        activate: bool,
        reuse: bool,
        half: bool,
    ) -> Result<Tensor> {
        x.require(Precision::F32)?;
        ensure!(
            !reuse || !half,
            "in-place normalization cannot change precision"
        );
        ensure!(x.c % 32 == 0, "group norm channels");
        let begin = Instant::now();
        let w = self.weights.vector(&format!("{key}.weight"), x.c)?;
        let b = self.weights.vector(&format!("{key}.bias"), x.c)?;
        let st = self.g.scratch("gn_stats", 32 * 8);
        let y = if reuse {
            x.clone()
        } else {
            self.g
                .activation(x.h, x.w, x.c, Precision::from_half(half))?
        };
        let batch = self.state.batch.get();
        ensure!(x.h % batch == 0, "norm batch shape");
        let count = x.n() / batch;
        let p = [
            (x.h * x.w / batch) as u32,
            x.c as u32,
            32,
            activate as u32,
            eps.to_bits(),
        ];
        let parts = (count / 32).div_ceil(4096);
        let partial = self.g.scratch("gn_partial", 32 * parts * 8);
        let mut sp = p.to_vec();
        sp.push(parts as u32);
        for branch in 0..batch {
            let off = branch * count * 4;
            self.g.run(|cmd| {
                self.g.encode_offsets(
                    cmd,
                    "gn_partial",
                    &[x.buffer(), &partial],
                    &[off, 0],
                    &sp,
                    size(32, parts),
                    256,
                    true,
                );
                self.g.encode_offsets(
                    cmd,
                    "gn_merge",
                    &[&partial, &st],
                    &[0, 0],
                    &sp,
                    size(32, 1),
                    32,
                    false,
                );
                self.g.encode_offsets(
                    cmd,
                    if half { "gn_apply_half" } else { "gn_apply" },
                    &[x.buffer(), &w, &b, &st, y.buffer()],
                    &[off, 0, 0, 0, if half { off / 2 } else { off }],
                    &p,
                    size(count, 1),
                    256,
                    false,
                );
            })?;
        }
        self.g.record("groupnorm", begin);
        Ok(y)
    }
    pub(crate) fn add(&self, x: &Tensor, y: &Tensor) -> Result<()> {
        x.require(Precision::F32)?;
        y.require(Precision::F32)?;
        ensure!(x.h == y.h && x.w == y.w && x.c == y.c, "add shape");
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                "add_inplace",
                &[x.buffer(), y.buffer()],
                &[x.n() as u32],
                size(x.n(), 1),
                256,
                false,
            )
        })
    }
}

impl Model<'_> {
    pub(crate) fn ln(&self, x: &Tensor, key: &str) -> Result<Tensor> {
        self.ln_store(x, key, false)
    }
    fn ln_store(&self, x: &Tensor, key: &str, half: bool) -> Result<Tensor> {
        self.ln_precision(x, key, half, false)
    }
    pub(crate) fn ln_precision(
        &self,
        x: &Tensor,
        key: &str,
        half: bool,
        input_half: bool,
    ) -> Result<Tensor> {
        x.require(Precision::from_half(input_half))?;
        ensure!(
            !input_half || half,
            "half-input layer norm produces half output"
        );
        let w = self.weights.vector(&format!("{key}.weight"), x.c)?;
        let b = self.weights.vector(&format!("{key}.bias"), x.c)?;
        let y = self
            .g
            .activation(x.h, x.w, x.c, Precision::from_half(half))?;
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                if input_half {
                    "layer_norm_half_input"
                } else if half {
                    "layer_norm_half"
                } else {
                    "layer_norm"
                },
                &[x.buffer(), &w, &b, y.buffer()],
                &[(x.h * x.w) as u32, x.c as u32],
                size(x.h * x.w, 1),
                32,
                true,
            )
        })?;
        Ok(y)
    }
}
