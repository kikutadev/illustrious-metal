use crate::dispatch::{half_gemm, Tile};
use crate::gpu::{Precision, Tensor};
use crate::model::Model;
use crate::util::{bytes, size};
use crate::weights::{ConvWeight, Layout};
use anyhow::{ensure, Context, Result};
use metal::{Buffer, MTLSize};
use std::time::Instant;

impl Model<'_> {
    pub(crate) fn conv(
        &self,
        x: &Tensor,
        key: &str,
        stride: usize,
        pad: usize,
        up: usize,
    ) -> Result<Tensor> {
        self.conv_input(x, key, stride, pad, up, false)
    }
    // Half input is local to norm_conv; no other operators consume it.
    pub(crate) fn conv_input(
        &self,
        x: &Tensor,
        key: &str,
        stride: usize,
        pad: usize,
        up: usize,
        input_half: bool,
    ) -> Result<Tensor> {
        x.require(Precision::from_half(input_half))?;
        ensure!(stride > 0 && up > 0, "invalid convolution stride/upsample");
        let begin = Instant::now();
        let weight_key = if key.ends_with(".in_proj") {
            format!("{key}_weight")
        } else {
            format!("{key}.weight")
        };
        let bias_key = if key.ends_with(".in_proj") {
            format!("{key}_bias")
        } else {
            format!("{key}.bias")
        };
        let ConvWeight {
            tensor: t,
            co,
            ci,
            k,
        } = self.weights.convolution(&weight_key, x.c)?;
        let wg_up = self.options.vae.vae_wg_up
            && key.starts_with("first_stage_model.decoder.")
            && up == 2
            && !input_half
            && self.state.batch.get() == 1;
        if self.options.conv.winograd
            && !self.options.compute.direct
            && k == 3
            && stride == 1
            && pad == 1
            && (up == 1 || wg_up)
            && ci % 64 == 0
            && co % 64 == 0
            && x.h * x.w >= 256
        {
            return self.winograd_conv(
                x,
                key,
                &weight_key,
                &bias_key,
                co,
                input_half,
                wg_up,
                None,
                None,
            );
        }
        let wb = self.weights.cache(&weight_key, Layout::Ohwi, || {
            if k == 1 {
                return self.weights.weight_data(t.data());
            }
            if self.options.compute.gpu_pack {
                let source = self.weights.weight_data(t.data())?;
                let packed = self.g.alloc(co * ci * k * k * 2);
                self.g.run(|cmd| {
                    self.g.encode(
                        cmd,
                        "pack_oi_hw",
                        &[&source, &packed],
                        &[ci as u32, co as u32, (k * k) as u32],
                        size(co * ci * k * k, 1),
                        256,
                        false,
                    )
                })?;
                return Ok(packed);
            }
            let mut w = vec![0u16; co * ci * k * k];
            let src = t.data();
            for o in 0..co {
                for i in 0..ci {
                    for p in 0..k * k {
                        let a = 2 * ((o * ci + i) * k * k + p);
                        w[(o * k * k + p) * ci + i] = u16::from_le_bytes([src[a], src[a + 1]]);
                    }
                }
            }
            Ok(self.g.data(bytes(&w)))
        })?;
        let b = self.weights.bias(&bias_key, co)?;
        self.conv_buffers(
            x, key, &wb, &b, co, ci, k, stride, pad, up, begin, input_half,
        )
    }
    pub(crate) fn conv_buffers(
        &self,
        x: &Tensor,
        key: &str,
        wb: &Buffer,
        b: &Buffer,
        co: usize,
        ci: usize,
        k: usize,
        stride: usize,
        pad: usize,
        up: usize,
        begin: Instant,
        input_half: bool,
    ) -> Result<Tensor> {
        ensure!(
            ci == x.c
                && wb.length() == (co * ci * k * k * 2) as u64
                && b.length() == (co * 2) as u64,
            "convolution buffer shape"
        );
        let batch = self.state.batch.get();
        ensure!(x.h % batch == 0, "batched conv shape");
        // Pointwise projections can flatten both branches; spatial kernels must not cross seams.
        let split = if k == 1 && stride == 1 && pad == 0 && up == 1 {
            1
        } else {
            batch
        };
        let ih = x.h / split;
        x.require(Precision::from_half(input_half))?;
        ensure!(
            stride > 0 && up > 0 && ih * up + 2 * pad >= k && x.w * up + 2 * pad >= k,
            "invalid convolution geometry"
        );
        let oh = (ih * up + 2 * pad - k) / stride + 1;
        let ow = (x.w * up + 2 * pad - k) / stride + 1;
        let y = self.g.activation(oh * split, ow, co, Precision::F32)?;
        if self.options.compute.narrow_gemv
            && !input_half
            && !self.options.compute.direct
            && k == 1
            && stride == 1
            && pad == 0
            && up == 1
            && x.h * x.w <= 4
            && ci >= 64
        {
            let p = [x.h, x.w, ci, co, 1, 1, 0, 1, x.h, x.w, 0].map(|v| v as u32);
            self.g.run(|cmd| {
                self.g.encode(
                    cmd,
                    "linear_gemv",
                    &[x.buffer(), wb, b, y.buffer()],
                    &p,
                    size(co.div_ceil(4), x.h * x.w),
                    128,
                    true,
                )
            })?;
            self.g.record("gemv", begin);
            return Ok(y);
        }
        let direct = self.options.compute.direct || ci <= 4;
        let tile = if ci % 4 == 0 {
            self.options.compute.tile
        } else {
            32
        };
        let budget = if k == 1 && stride == 1 && pad == 0 && up == 1 {
            self.options.ffn.proj_budget
        } else {
            self.options.compute.mac_budget
        };
        let rows_per_dispatch = self
            .options
            .compute
            .chunk
            .min(((budget / (co * ci * k * k)).max(64) / 64) * 64);
        let half_input = if !input_half
            && self.options.compute.half_linear
            && !direct
            && tile == 64
            && k == 1
            && stride == 1
            && pad == 0
            && up == 1
            && self.options.compute.specialized
            && self.options.compute.fragments
            && !(self.options.compute.wide && ci % 64 == 0)
        {
            // Pointwise projections use a bounded row tile rather than a
            // retained FP16 copy of the full-resolution activation.
            Some(
                self.g
                    .scratch("half_linear", rows_per_dispatch.min(oh * ow) * ci * 2),
            )
        } else {
            None
        };
        ensure!(
            !input_half
                || (!direct
                    && tile == 64
                    && self.options.compute.fragments
                    && !self.options.compute.wide
                    && !self.options.compute.packed),
            "half norm kernel compatibility"
        );
        let use_pack = !input_half && self.options.compute.packed && !direct && tile == 64 && k > 1;
        let rows_per_dispatch = if use_pack {
            rows_per_dispatch.min((32 * 1024 * 1024 / (ci * k * k * 2) / 64).max(1) * 64)
        } else {
            rows_per_dispatch
        };
        let packed = if use_pack {
            Some(self.g.scratch(
                "packed_conv",
                rows_per_dispatch.min(oh * ow) * ci * k * k * 2,
            ))
        } else {
            None
        };
        let grid_batch = self.options.compute.batch_grid
            && split > 1
            && !direct
            && tile == 64
            && self.options.compute.fragments
            && !self.options.compute.wide
            && !use_pack;
        if grid_batch {
            // Spatial convolution: z selects branch. Each branch has its own padding.
            for base in (0..oh * ow).step_by(rows_per_dispatch) {
                let rows = rows_per_dispatch.min(oh * ow - base);
                let p = [ih, x.w, ci, co, k, stride, pad, up, oh, ow, base].map(|v| v as u32);
                self.g.run(|cmd| {
                    self.g.encode(
                        cmd,
                        if input_half {
                            "conv_half_fragment64"
                        } else {
                            "conv_fragment64"
                        },
                        &[x.buffer(), wb, b, y.buffer()],
                        &p,
                        MTLSize::new(
                            co.div_ceil(64) as u64,
                            rows.div_ceil(64) as u64,
                            split as u64,
                        ),
                        128,
                        true,
                    )
                })?;
            }
            self.g.record("conv", begin);
            self.g.record("spatial_conv", begin);
            return Ok(y);
        }
        for branch in 0..split {
            let xo = branch * ih * x.w * ci * if input_half { 2 } else { 4 };
            let yo = branch * oh * ow * co * 4;
            for base in (0..oh * ow).step_by(rows_per_dispatch) {
                let rows = rows_per_dispatch.min(oh * ow - base);
                let p = [ih, x.w, ci, co, k, stride, pad, up, oh, ow, base].map(|x| x as u32);
                self.g
                    .run(|cmd| {
                        if let Some(ref packed) = packed {
                            let params = [ih, x.w, ci, co, k, stride, pad, up, oh, ow, base, rows]
                                .map(|x| x as u32);
                            self.g.encode_offsets(
                                cmd,
                                "pack_conv",
                                &[x.buffer(), packed],
                                &[xo, 0],
                                &params,
                                size(rows * ci * k * k / 4, 1),
                                128,
                                false,
                            );
                            self.g.encode_offsets(
                                cmd,
                                "packed_fragment64",
                                &[packed, &wb, &b, y.buffer()],
                                &[0, 0, 0, yo],
                                &params,
                                size(co.div_ceil(64), rows.div_ceil(64)),
                                128,
                                true,
                            );
                        } else if let Some(ref half) = half_input {
                            let launch = half_gemm(&self.options.compute, rows, co, ci);
                            let count = rows * ci;
                            self.g.encode_offsets(
                                cmd,
                                "cast_half",
                                &[x.buffer(), half],
                                &[base * ci * 4, 0],
                                &[count as u32],
                                size(count, 1),
                                256,
                                false,
                            );
                            // Tile-local pointwise geometry, global NHWC output.
                            let local = [rows, 1, ci, co, 1, 1, 0, 1, rows, 1, 0].map(|v| v as u32);
                            self.g.encode_offsets(
                                cmd,
                                launch.kernel,
                                &[half, wb, b, y.buffer()],
                                &[0, 0, 0, base * co * 4],
                                &local,
                                launch.grid(rows, co),
                                launch.threads,
                                true,
                            );
                        } else if direct {
                            self.g.encode_offsets(
                                cmd,
                                "conv_direct",
                                &[x.buffer(), &wb, &b, y.buffer()],
                                &[xo, 0, 0, yo],
                                &p,
                                size(rows * co, 1),
                                128,
                                false,
                            );
                        } else {
                            let launch =
                                if input_half && k == 1 && stride == 1 && pad == 0 && up == 1 {
                                    half_gemm(&self.options.compute, rows, co, ci)
                                } else {
                                    Tile::new(
                                        if input_half {
                                            "conv_half_fragment64"
                                        } else if tile == 64
                                            && self.options.compute.fragments
                                            && self.options.compute.wide
                                            && ci % 64 == 0
                                        {
                                            if k == 1 && self.options.compute.specialized {
                                                "linear_fragment_wide"
                                            } else {
                                                "conv_fragment_wide"
                                            }
                                        } else if tile == 64 && self.options.compute.fragments {
                                            if k == 1 && self.options.compute.specialized {
                                                "linear_fragment64"
                                            } else {
                                                "conv_fragment64"
                                            }
                                        } else if tile == 64
                                            && k == 1
                                            && self.options.compute.specialized
                                        {
                                            "linear_tile64"
                                        } else if tile == 64 {
                                            "conv_tile64"
                                        } else {
                                            "conv_tile"
                                        },
                                        tile,
                                        tile,
                                        128,
                                    )
                                };
                            self.g.encode_offsets(
                                cmd,
                                launch.kernel,
                                &[x.buffer(), wb, b, y.buffer()],
                                &[xo, 0, 0, yo],
                                &p,
                                launch.grid(rows, co),
                                launch.threads,
                                true,
                            );
                        }
                    })
                    .with_context(|| format!("conv {key} base {base}"))?;
            }
        }
        self.g.record("conv", begin);
        self.g
            .record(if k == 1 { "linear" } else { "spatial_conv" }, begin);
        Ok(y)
    }
}
