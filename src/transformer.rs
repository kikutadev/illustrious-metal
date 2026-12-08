//! SDXL spatial transformer blocks and optional feature reuse.
use crate::{
    gpu::{Precision, Tensor},
    model::Model,
    util::size,
};
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::time::Instant;

impl Model<'_> {
    pub(crate) fn spatial(&self, x: Tensor, ctx: &Tensor, p: &str, depth: usize) -> Result<Tensor> {
        let timing = std::env::var_os("ILLUSTRIOUS_BLOCK_TIMING").is_some();
        if timing {
            self.g.flush()?;
        }
        let start = Instant::now();

        let cache_mode = if x.c == 1280 {
            self.state.spatial_cache_mode.get()
        } else {
            0
        };
        let threshold = self.state.spatial_threshold.get();
        let mut reuse = cache_mode == 2;
        if reuse && threshold > 0. {
            let reference = self
                .state
                .spatial_inputs
                .borrow()
                .get(p)
                .cloned()
                .context("missing spatial input")?;
            ensure!(reference.n() == x.n(), "spatial input shape");
            let branch = self.state.batch.get();
            let groups = (x.n() / branch).div_ceil(256);
            ensure!(x.n() / branch % 256 == 0, "aligned adaptive spatial input");
            let result = self.g.scratch("spatial_change", groups * branch * 8);
            self.g.run(|cmd| {
                self.g.encode(
                    cmd,
                    "spatial_change",
                    &[x.buffer(), reference.buffer(), &result],
                    &[x.n() as u32],
                    size(groups * branch, 1),
                    256,
                    true,
                )
            })?;
            let stats = self.g.read(&result, groups * branch * 2)?;
            let ratios: Vec<f32> = stats
                .chunks_exact(groups * 2)
                .map(|s| {
                    let (a, b) = s
                        .chunks_exact(2)
                        .fold((0f64, 0f64), |(a, b), p| (a + p[0] as f64, b + p[1] as f64));
                    (a / b.max(1e-12)) as f32
                })
                .collect();
            reuse = ratios.iter().all(|&r| r.is_finite() && r <= threshold);
            self.state
                .spatial_decisions
                .borrow_mut()
                .push(json!({"key":p,"relative_l1":ratios,"reuse":reuse}));
        }
        if cache_mode == 1 && threshold > 0. {
            let d = self.g.activation(x.h, x.w, x.c, Precision::F16)?;
            self.g.run(|cmd| {
                self.g.encode(
                    cmd,
                    "spatial_delta",
                    &[x.buffer(), d.buffer()],
                    &[x.n() as u32],
                    size(x.n(), 1),
                    256,
                    false,
                )
            })?;
            self.state
                .spatial_inputs
                .borrow_mut()
                .insert(p.to_owned(), d);
        }
        if reuse {
            let d = self
                .state
                .spatial_cache
                .borrow()
                .get(p)
                .cloned()
                .context("missing spatial residual")?;
            ensure!((d.h, d.w, d.c) == (x.h, x.w, x.c), "spatial cache shape");
            let y = self.g.activation(x.h, x.w, x.c, Precision::F32)?;
            self.g.run(|cmd| {
                self.g.encode(
                    cmd,
                    "spatial_reuse",
                    &[x.buffer(), d.buffer(), y.buffer()],
                    &[x.n() as u32],
                    size(x.n(), 1),
                    256,
                    false,
                )
            })?;
            return Ok(y);
        }
        let z = self.norm(&x, &format!("{p}.norm"), 1e-6, false)?;
        let hp = self.options.ffn.half_spatial_residual
            && x.c % 64 == 0
            && (x.h * x.w) % 64 == 0
            && cache_mode == 0;
        let y = if hp {
            self.project_half(&z, &format!("{p}.proj_in"), false)?
        } else {
            self.linear(&z, &format!("{p}.proj_in"))?
        };
        drop(z);
        for i in 0..depth {
            let key = format!("{p}.transformer_blocks.{i}");
            let hn = self.options.ffn.proj_half_norm
                && self.options.attention.qkv_half
                && self.options.attention.half_attention
                && self.options.attention.flash
                && self.options.attention.flash_fragments
                && self.options.attention.direct_qkv
                && !self.options.compute.direct
                && self.options.compute.tile == 64
                && y.c % 64 == 0
                && y.h * y.w % 64 == 0;
            let z = self.ln_precision(&y, &format!("{key}.norm1"), hn, hp)?;
            self.multi(&z, &z, &format!("{key}.attn1"), &y, hn, hp)?;
            drop(z);
            let z = self.ln_precision(&y, &format!("{key}.norm2"), hn, hp)?;
            self.multi(&z, ctx, &format!("{key}.attn2"), &y, hn, hp)?;
            drop(z);
            let ffmode = if y.c == 1280 {
                self.state.ffn_cache_mode.get()
            } else {
                0
            };
            if ffmode == 2 {
                let d = self
                    .state
                    .spatial_cache
                    .borrow()
                    .get(&key)
                    .cloned()
                    .context("missing FFN residual")?;
                ensure!((d.h, d.w, d.c) == (y.h, y.w, y.c), "FFN reuse shape");
                self.g.run(|cmd| {
                    self.g.encode(
                        cmd,
                        "spatial_reuse",
                        &[y.buffer(), d.buffer(), y.buffer()],
                        &[y.n() as u32],
                        size(y.n(), 1),
                        256,
                        false,
                    )
                })?;
                continue;
            }
            let delta = if ffmode == 1 {
                Some(self.g.activation(y.h, y.w, y.c, Precision::F16)?)
            } else {
                None
            };
            let z = self.ln_precision(&y, &format!("{key}.norm3"), self.options.ffn.ff_half, hp)?;
            let group = self.state.ffn_merge_group.get();
            let rows = z.h * z.w;
            if group > 0
                && z.c == 1280
                && self.options.ffn.ff_half
                && self.options.ffn.ffn_fused
                && ffmode == 0
                && rows / self.state.batch.get() % group == 0
                && rows % group == 0
                && (!self.options.ffn.ffn_merge_ranked
                    || (rows / self.state.batch.get() % 64 == 0 && z.w % 2 == 0))
                && (rows / group * (group - 1)) % 64 == 0
            {
                let groups = rows / group;
                let compressed = groups * (group - 1);
                if compressed % self.state.batch.get() == 0 {
                    let m = self.g.activation(compressed, 1, z.c, Precision::F16)?;
                    let ranked = self.options.ffn.ffn_merge_ranked;
                    let index =
                        self.g
                            .tensor_alloc(if ranked { compressed * 8 } else { groups * 4 });
                    self.g.run(|cmd| {
                        self.g.encode(
                            cmd,
                            if ranked {
                                "ffn_merge_ranked"
                            } else {
                                "ffn_merge_local"
                            },
                            &[z.buffer(), m.buffer(), &index],
                            &[z.c as u32, if ranked { 64 / group } else { group } as u32],
                            size(if ranked { rows / 64 } else { groups }, 1),
                            128,
                            true,
                        )
                    })?;
                    let gate = self
                        .ffn_gate(&m, &format!("{key}.ff.net.0.proj"))?
                        .context("merged FFN shape")?;
                    if self.options.ffn.ffn_merge_fused {
                        self.ffn_merged_down(&gate, &y, &format!("{key}.ff.net.2"), &index, group)?;
                    } else {
                        let d =
                            self.conv_input(&gate, &format!("{key}.ff.net.2"), 1, 0, 1, true)?;
                        self.g.run(|cmd| {
                            self.g.encode(
                                cmd,
                                "ffn_unmerge_add",
                                &[d.buffer(), &index, y.buffer()],
                                &[y.c as u32, group as u32, y.n() as u32],
                                size(y.n(), 1),
                                256,
                                false,
                            )
                        })?;
                    }
                    self.state
                        .ffn_merge_rows
                        .set(self.state.ffn_merge_rows.get() + groups as u64);
                    continue;
                }
            }
            let gate = if let Some(g) = self.ffn_gate(&z, &format!("{key}.ff.net.0.proj"))? {
                g
            } else {
                let a = self.conv_input(
                    &z,
                    &format!("{key}.ff.net.0.proj"),
                    1,
                    0,
                    1,
                    self.options.ffn.ff_half,
                )?;
                drop(z);
                let gate = self.g.activation(
                    a.h,
                    a.w,
                    a.c / 2,
                    Precision::from_half(self.options.ffn.ff_half),
                )?;
                self.g.run(|cmd| {
                    self.g.encode(
                        cmd,
                        if self.options.ffn.ff_half {
                            "geglu_half"
                        } else {
                            "geglu"
                        },
                        &[a.buffer(), gate.buffer()],
                        &[(a.h * a.w) as u32, gate.c as u32],
                        size(gate.n(), 1),
                        256,
                        false,
                    )
                })?;
                drop(a);
                gate
            };
            if !self.ffn_down_add(&gate, &y, &format!("{key}.ff.net.2"), delta.as_ref(), hp)? {
                ensure!(!hp, "half residual FFN alignment");
                let z = self.conv_input(
                    &gate,
                    &format!("{key}.ff.net.2"),
                    1,
                    0,
                    1,
                    self.options.ffn.ff_half,
                )?;
                if let Some(d) = delta.as_ref() {
                    self.g.run(|cmd| {
                        self.g.encode(
                            cmd,
                            "spatial_delta",
                            &[z.buffer(), d.buffer()],
                            &[z.n() as u32],
                            size(z.n(), 1),
                            256,
                            false,
                        )
                    })?;
                }
                self.add(&y, &z)?;
            }
            if let Some(d) = delta {
                self.state.spatial_cache.borrow_mut().insert(key, d);
            }
            drop(gate);
        }
        // In-place destination is safe only when no retained skip/cache aliases it.
        // The aligned projection uses the same FP16 operands, FP32 accumulators
        // and bias, but writes the sum directly into the original spatial input.
        if self.options.ffn.spatial_out_fused
            && cache_mode == 0
            && !self.options.compute.direct
            && !self.options.compute.wide
            && !self.options.compute.packed
            && self.options.compute.half_linear
            && self.options.compute.fragments
            && self.options.compute.specialized
            && self.options.compute.tile == 64
            && x.c % 64 == 0
            && x.h * x.w % 64 == 0
            && x.buffer().is_unique()
        {
            let h = if hp {
                y.clone()
            } else {
                let t = self.g.activation(y.h, y.w, y.c, Precision::F16)?;
                self.g.run(|cmd| {
                    self.g.encode(
                        cmd,
                        "cast_half",
                        &[y.buffer(), t.buffer()],
                        &[y.n() as u32],
                        size(y.n(), 1),
                        256,
                        false,
                    )
                })?;
                t
            };
            if self.projection_add(
                &h,
                &x,
                &format!("{p}.proj_out"),
                self.options.ffn.proj_budget,
                self.options.ffn.proj_n,
                None,
                false,
            )? {
                if timing {
                    self.g.flush()?;
                    eprintln!("BLOCK spatial {p} {:.9}", start.elapsed().as_secs_f64());
                }
                return Ok(x);
            }
        }
        let z = self.conv_input(&y, &format!("{p}.proj_out"), 1, 0, 1, hp)?;
        if cache_mode == 1 {
            let d = self.g.activation(z.h, z.w, z.c, Precision::F16)?;
            self.g.run(|cmd| {
                self.g.encode(
                    cmd,
                    "spatial_delta",
                    &[z.buffer(), d.buffer()],
                    &[z.n() as u32],
                    size(z.n(), 1),
                    256,
                    false,
                )
            })?;
            self.state
                .spatial_cache
                .borrow_mut()
                .insert(p.to_owned(), d);
        }
        self.add(&z, &x)?;
        if timing {
            self.g.flush()?;
            eprintln!("BLOCK spatial {p} {:.9}", start.elapsed().as_secs_f64());
        }
        Ok(z)
    }
}
