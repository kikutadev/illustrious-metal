// Experimental F(2x2,3x3) convolution. Half transforms, float accumulation.
// Dispatches bounded workspaces; only stride 1 / pad 1 / no upsample.
use crate::gpu::{Precision, Tensor};
use crate::model::Model;
use crate::util::size;
use crate::weights::Layout;
use anyhow::{ensure, Result};
use metal::{Buffer, MTLSize};
use std::time::Instant;
impl Model<'_> {
    pub(crate) fn winograd_conv(
        &self,
        x: &Tensor,
        key: &str,
        wkey: &str,
        bkey: &str,
        co: usize,
        input_half: bool,
        up: bool,
        residual: Option<&Tensor>,
        norm: Option<(&Buffer, &Buffer, &Buffer)>,
    ) -> Result<Tensor> {
        x.require(Precision::from_half(input_half))?;
        if let Some(r) = residual {
            r.require(Precision::F32)?;
        }
        let begin = Instant::now();
        let ci = x.c;
        let raw = self.weights.exact(wkey, &[co, ci, 3, 3])?;
        let batch = self.state.batch.get();
        ensure!(x.h % batch == 0, "Winograd batch");
        let scale = if up { 2 } else { 1 };
        let h = x.h / batch * scale;
        let w = x.w * scale;
        let tile = if up {
            2
        } else if self.options.vae.vae_wg4 && key.starts_with("first_stage_model.decoder.") {
            4
        } else {
            self.options.conv.wg_tile
        };
        let planes = if up { 9 } else { (tile + 2) * (tile + 2) };
        let n = h.div_ceil(tile) * w.div_ceil(tile);
        let chunk = self
            .options
            .conv
            .wg_rows
            .min(((self.options.compute.mac_budget / (planes * co * ci)).max(64) / 64) * 64);
        let u = self
            .weights
            .cache(wkey, Layout::Winograd { tile, scale }, || {
                // Only the transformed weights are reused. Keeping the original
                // OIHW tensor in the resident cache wastes capacity on this path.
                let source = self.weights.weight_data(raw.data())?;
                let u = self.g.alloc(planes * co * ci * 2);
                self.g.run(|cmd| {
                    self.g.encode(
                        cmd,
                        if up {
                            "wg_up_filter"
                        } else if tile == 4 {
                            "wg4_filter"
                        } else {
                            "wg2_filter"
                        },
                        &[&source, &u],
                        &[h as u32, w as u32, ci as u32, co as u32, 0, 0],
                        size(co * ci, 1),
                        256,
                        false,
                    )
                })?;
                Ok(u)
            })?;
        let b = self.weights.bias(bkey, co)?;
        ensure!(
            norm.is_none() || (!up && !input_half && batch == 1),
            "Winograd fused norm shape"
        );
        let grouped = self.options.conv.wg_batch && batch > 1 && tile == 2 && !up;
        let batches = if grouped { batch } else { 1 };
        let v = self.g.scratch("wg2_v", planes * chunk * ci * 2 * batches);
        let m = self.g.scratch("wg2_m", planes * chunk * co * 4 * batches);
        ensure!(
            residual.is_none()
                || (!grouped
                    && !up
                    && residual.is_some_and(|r| r.h == h * batch && r.w == w && r.c == co)),
            "Winograd residual shape"
        );
        let y = if let Some(r) = residual {
            r.clone()
        } else {
            self.g.activation(h * batch, w, co, Precision::F32)?
        };
        if grouped {
            for base in (0..n).step_by(chunk) {
                let rows = chunk.min(n - base);
                let total = rows * batch;
                let p = [h, w, ci, co, base, rows, batch].map(|v| v as u32);
                let g = [h, w, ci, co, 0, total].map(|v| v as u32);
                self.g.run(|cmd| {
                    self.g.encode(
                        cmd,
                        if input_half {
                            "wg2_input_half_batch"
                        } else {
                            "wg2_input_batch"
                        },
                        &[x.buffer(), &v],
                        &p,
                        size(total * ci, 1),
                        256,
                        false,
                    );
                    self.g.encode(
                        cmd,
                        if self.options.conv.wg_aligned
                            && total % 64 == 0
                            && co % 64 == 0
                            && ci % 32 == 0
                        {
                            "wg2_gemm_aligned"
                        } else {
                            "wg2_gemm"
                        },
                        &[&v, &u, &m],
                        &g,
                        MTLSize::new(co.div_ceil(64) as u64, total.div_ceil(64) as u64, 16),
                        128,
                        true,
                    );
                    self.g.encode(
                        cmd,
                        "wg2_output_batch",
                        &[&m, &b, y.buffer()],
                        &p,
                        size(total * co, 1),
                        256,
                        false,
                    );
                })?;
            }
            self.g.record("winograd", begin);
            return Ok(y);
        }
        for branch in 0..batch {
            let xo = branch * x.h / batch * x.w * ci * if input_half { 2 } else { 4 };
            let yo = branch * h * w * co * 4;
            for base in (0..n).step_by(chunk) {
                let rows = chunk.min(n - base);
                let p = [h, w, ci, co, base, rows].map(|v| v as u32);
                self.g.run(|cmd| {
                    if let Some((nw, nb, st)) = norm {
                        self.g.encode(
                            cmd,
                            if tile == 4 {
                                "wg4_input_norm"
                            } else {
                                "wg2_input_norm"
                            },
                            &[x.buffer(), &v, nw, nb, st],
                            &p,
                            size(rows * ci, 1),
                            256,
                            false,
                        );
                    } else {
                        self.g.encode_offsets(
                            cmd,
                            if up {
                                "wg_up_input"
                            } else if input_half {
                                if tile == 4 {
                                    "wg4_input_half"
                                } else {
                                    "wg2_input_half"
                                }
                            } else {
                                if tile == 4 {
                                    "wg4_input"
                                } else {
                                    "wg2_input"
                                }
                            },
                            &[x.buffer(), &v],
                            &[xo, 0],
                            &p,
                            size(rows * ci, 1),
                            256,
                            false,
                        );
                    }
                    self.g.encode(
                        cmd,
                        if self.options.conv.wg_aligned
                            && rows % 64 == 0
                            && co % 64 == 0
                            && ci % 32 == 0
                        {
                            "wg2_gemm_aligned"
                        } else {
                            "wg2_gemm"
                        },
                        &[&v, &u, &m],
                        &p,
                        MTLSize::new(
                            co.div_ceil(64) as u64,
                            rows.div_ceil(64) as u64,
                            planes as u64,
                        ),
                        128,
                        true,
                    );
                    self.g.encode_offsets(
                        cmd,
                        if up {
                            "wg_up_output"
                        } else if residual.is_some() {
                            if tile == 4 {
                                "wg4_output_add"
                            } else {
                                "wg2_output_add"
                            }
                        } else if tile == 4 {
                            "wg4_output"
                        } else {
                            "wg2_output"
                        },
                        &[&m, &b, y.buffer()],
                        &[0, 0, yo],
                        &p,
                        size(rows * co, 1),
                        256,
                        false,
                    );
                })?;
            }
        }
        self.g.record("winograd", begin);
        Ok(y)
    }
}
