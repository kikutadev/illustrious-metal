use crate::dispatch::{ffn_down, geglu, KvLayout};
use crate::gpu::{Precision, Tensor, TensorBuffer};
use crate::model::Model;
use crate::util::size;
use crate::weights::Layout;
use anyhow::{ensure, Result};
use metal::MTLSize;

use std::fs;
use std::time::Instant;

impl Model<'_> {
    pub(crate) fn ffn_gate(&self, x: &Tensor, key: &str) -> Result<Option<Tensor>> {
        if !self.options.ffn.ffn_fused || !self.options.ffn.ff_half {
            return Ok(None);
        }
        x.require(Precision::F16)?;
        let wk = format!("{key}.weight");
        let bk = format!("{key}.bias");
        let t = self.weights.matrix(&wk, x.c)?;
        let sh = t.shape();
        let co = sh[0] / 2;
        let ci = x.c;
        let rows = x.h * x.w;
        if !self.options.ffn.ffn_fused
            || !self.options.ffn.ff_half
            || rows % 64 != 0
            || co % 32 != 0
            || ci % 32 != 0
            || sh != [co * 2, ci]
        {
            return Ok(None);
        }

        if let Ok(dir) = std::env::var("ILLUSTRIOUS_FFN_CAPTURE_DIR") {
            let file = std::path::Path::new(&dir).join(format!("{rows}-{co}-{ci}"));
            if !file.exists() {
                fs::create_dir_all(&file)?;
                self.g.flush()?;
                let raw = unsafe {
                    std::slice::from_raw_parts(x.buffer().contents().cast::<u8>(), x.n() * 2)
                };
                fs::write(file.join("x.f16"), raw)?;
                fs::write(file.join("w.f16"), t.data())?;
                fs::write(
                    file.join("b.f16"),
                    self.weights.exact(&bk, &[co * 2])?.data(),
                )?;
                fs::write(file.join("key.txt"), &wk)?;
            }
        }
        let w = self
            .weights
            .cache(&format!("{key}.weight"), Layout::Ohwi, || {
                self.weights.weight_data(t.data())
            })?;
        let b = self.weights.vector(&bk, co * 2)?;
        let y = self.g.activation(x.h, x.w, co, Precision::F16)?;
        let chunk = self
            .options
            .compute
            .chunk
            .min(((self.options.ffn.ffn_budget / (2 * co * ci)).max(64) / 64) * 64);
        if self.options.ffn.ffn_split != 0 && co % 64 == 0 {
            let fp16 = self.options.ffn.ffn_split == 16;
            let tn = if self.options.ffn.ffn_split == 32 {
                32
            } else {
                64
            };
            let mid = self.g.scratch(
                "ffn_split",
                chunk.min(rows) * 2 * co * if fp16 { 2 } else { 4 },
            );
            for base in (0..rows).step_by(chunk) {
                let n = chunk.min(rows - base);
                let p = [n, 1, ci, co * 2, 1, 1, 0, 1, n, 1, 0].map(|v| v as u32);
                self.g.run(|cmd| {
                    self.g.encode_offsets(
                        cmd,
                        if fp16 {
                            "project_aligned64"
                        } else if tn == 32 {
                            "linear_half_m64n32"
                        } else {
                            "linear_half_aligned"
                        },
                        &[x.buffer(), &w, &b, &mid],
                        &[base * ci * 2, 0, 0, 0],
                        &p,
                        size(co * 2 / tn, n / 64),
                        128,
                        true,
                    );
                    self.g.encode_offsets(
                        cmd,
                        if fp16 { "geglu_fp16_mid" } else { "geglu_half" },
                        &[&mid, y.buffer()],
                        &[0, base * co * 2],
                        &[n as u32, co as u32],
                        size(n * co, 1),
                        256,
                        false,
                    );
                })?;
            }
            return Ok(Some(y));
        }
        let launch = geglu(&self.options.ffn, ci, co);
        let (kernel, tm, tn) = (launch.kernel, launch.m, launch.n);
        for base in (0..rows).step_by(chunk) {
            let n = chunk.min(rows - base);
            let sw = if kernel == "ffn_geglu_fused" {
                self.options.ffn.ffn_swizzle
            } else {
                1
            };
            let p = [x.h, x.w, ci, co, sw, n / tm, 0, 1, x.h, x.w, base].map(|v| v as u32);
            self.g.run(|cmd| {
                self.g.encode(
                    cmd,
                    kernel,
                    &[x.buffer(), &w, &b, y.buffer()],
                    &p,
                    size(co / tn * sw, (n / tm).div_ceil(sw)),
                    launch.threads,
                    true,
                )
            })?;
        }
        Ok(Some(y))
    }
    // Fused FFN down projection + FP32 residual. No intermediate tensor.
    pub(crate) fn projection_add(
        &self,
        x: &Tensor,
        y: &Tensor,
        key: &str,
        budget: usize,
        tn: usize,
        delta: Option<&Tensor>,
        residual_half: bool,
    ) -> Result<bool> {
        x.require(Precision::F16)?;
        y.require(Precision::from_half(residual_half))?;
        if let Some(d) = delta {
            d.require(Precision::F16)?;
            ensure!(d.n() == y.n(), "FFN cache shape");
        }
        let rows = x.h * x.w;
        let ci = x.c;
        let co = y.c;
        if rows % 64 != 0 || ci % 32 != 0 || co % 64 != 0 || x.h != y.h || x.w != y.w {
            return Ok(false);
        }
        let t = self.weights.exact(&format!("{key}.weight"), &[co, ci])?;
        if key.ends_with(".ff.net.2") && !residual_half {
            if let Ok(dir) = std::env::var("ILLUSTRIOUS_FFN_DOWN_CAPTURE_DIR") {
                let file = std::path::Path::new(&dir).join(format!("{rows}-{co}-{ci}"));
                if !file.exists() {
                    fs::create_dir_all(&file)?;
                    self.g.flush()?;
                    let raw = unsafe {
                        std::slice::from_raw_parts(x.buffer().contents().cast::<u8>(), x.n() * 2)
                    };
                    let res = unsafe {
                        std::slice::from_raw_parts(y.buffer().contents().cast::<u8>(), y.n() * 4)
                    };
                    fs::write(file.join("x.f16"), raw)?;
                    fs::write(file.join("r.f32"), res)?;
                    fs::write(file.join("w.f16"), t.data())?;
                    fs::write(
                        file.join("b.f16"),
                        self.weights.exact(&format!("{key}.bias"), &[co])?.data(),
                    )?;
                    fs::write(file.join("key.txt"), key)?;
                }
            }
        }
        let w = self
            .weights
            .cache(&format!("{key}.weight"), Layout::Ohwi, || {
                self.weights.weight_data(t.data())
            })?;
        let b = self.weights.vector(&format!("{key}.bias"), co)?;
        let chunk = self
            .options
            .compute
            .chunk
            .min(((budget / (co * ci)).max(64) / 64) * 64);
        let launch = ffn_down(
            &self.options.ffn,
            key.ends_with(".ff.net.2"),
            ci,
            co,
            tn,
            delta.is_some(),
            residual_half,
        )?;
        let (kernel, tm, tn, threads) = (launch.kernel, launch.m, launch.n, launch.threads);
        for base in (0..rows).step_by(chunk) {
            let n = chunk.min(rows - base);
            let sw = self.options.ffn.ffn_swizzle;
            let p = [x.h, x.w, ci, co, sw, n / tm, 0, 1, x.h, x.w, base].map(|v| v as u32);
            self.g.run(|cmd| {
                let mut buffers = vec![&**x.buffer(), &w, &b, &**y.buffer()];
                if let Some(d) = delta {
                    buffers.push(&**d.buffer());
                }
                self.g.encode(
                    cmd,
                    kernel,
                    &buffers,
                    &p,
                    size(co / tn * sw, (n / tm).div_ceil(sw)),
                    threads,
                    true,
                )
            })?;
        }
        Ok(true)
    }
    pub(crate) fn ffn_merged_down(
        &self,
        x: &Tensor,
        y: &Tensor,
        key: &str,
        index: &TensorBuffer,
        group: usize,
    ) -> Result<()> {
        x.require(Precision::F16)?;
        y.require(Precision::F32)?;
        let rows = x.h * x.w;
        let ci = x.c;
        let co = y.c;
        ensure!(
            rows % 64 == 0
                && ci % 32 == 0
                && co % 32 == 0
                && rows / (group - 1) * group == y.h * y.w,
            "merged FFN projection shape"
        );
        let t = self.weights.exact(&format!("{key}.weight"), &[co, ci])?;
        let w = self
            .weights
            .cache(&format!("{key}.weight"), Layout::Ohwi, || {
                self.weights.weight_data(t.data())
            })?;
        let b = self.weights.vector(&format!("{key}.bias"), co)?;
        let chunk = self
            .options
            .compute
            .chunk
            .min(((self.options.ffn.ffn_budget / (co * ci)).max(64) / 64) * 64);
        let sw = self.options.ffn.ffn_swizzle;
        for base in (0..rows).step_by(chunk) {
            let n = chunk.min(rows - base);
            let p = [
                x.h,
                x.w,
                ci,
                co,
                sw,
                n / 64,
                0,
                if self.options.ffn.ffn_merge_ranked {
                    64
                } else {
                    group
                },
                x.h,
                x.w,
                base,
            ]
            .map(|v| v as u32);
            self.g.run(|cmd| {
                self.g.encode(
                    cmd,
                    "ffn_down_merge32",
                    &[x.buffer(), &w, &b, y.buffer(), index],
                    &p,
                    size(co / 32 * sw, (n / 64).div_ceil(sw)),
                    128,
                    true,
                )
            })?;
        }
        Ok(())
    }
    pub(crate) fn ffn_down_add(
        &self,
        x: &Tensor,
        y: &Tensor,
        key: &str,
        delta: Option<&Tensor>,
        residual_half: bool,
    ) -> Result<bool> {
        if !self.options.ffn.ffn_residual || !self.options.ffn.ff_half {
            return Ok(false);
        }
        self.projection_add(
            x,
            y,
            key,
            self.options.ffn.ffn_budget,
            if self.options.ffn.ffn_down_n != 0 {
                self.options.ffn.ffn_down_n
            } else if x.c >= 4096 {
                32
            } else {
                64
            },
            delta,
            residual_half,
        )
    }
    pub(crate) fn project_half(&self, x: &Tensor, key: &str, input_half: bool) -> Result<Tensor> {
        x.require(Precision::from_half(input_half))?;
        let wk = format!("{key}.weight");
        let bk = format!("{key}.bias");
        let t = self.weights.matrix(&wk, x.c)?;
        let sh = t.shape();
        ensure!(x.c % 32 == 0, "half projection shape");
        let co = sh[0];
        let ci = x.c;
        let w = self
            .weights
            .cache(&format!("{key}.weight"), Layout::Ohwi, || {
                self.weights.weight_data(t.data())
            })?;
        let b = self.weights.bias(&bk, co)?;
        let y = self.g.activation(x.h, x.w, co, Precision::F16)?;
        let chunk = self
            .options
            .compute
            .chunk
            .min(((self.options.ffn.proj_budget / (co * ci)).max(64) / 64) * 64);
        ensure!(
            !input_half || (x.h * x.w % 64 == 0 && co % self.options.ffn.proj_n == 0),
            "aligned half projection"
        );
        let tn = if input_half {
            self.options.ffn.proj_n
        } else {
            64
        };
        for base in (0..x.h * x.w).step_by(chunk) {
            let rows = chunk.min(x.h * x.w - base);
            let p = [x.h, x.w, ci, co, 1, 1, 0, 1, x.h, x.w, base].map(|v| v as u32);
            self.g.run(|cmd| {
                self.g.encode(
                    cmd,
                    if input_half {
                        if tn == 32 {
                            "project_aligned32"
                        } else {
                            "project_aligned64"
                        }
                    } else {
                        "linear_to_half"
                    },
                    &[x.buffer(), &w, &b, y.buffer()],
                    &p,
                    size(co.div_ceil(tn), rows.div_ceil(64)),
                    128,
                    true,
                )
            })?;
        }
        Ok(y)
    }
    pub(crate) fn qkv(
        &self,
        x: &Tensor,
        p: &str,
        half: bool,
        input_half: bool,
        layout: KvLayout,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let packed_kv = layout == KvLayout::Heads;
        x.require(Precision::from_half(input_half))?;
        if self.options.attention.direct_qkv
            && !self.options.compute.direct
            && self.options.compute.tile == 64
            && x.c % 64 == 0
        {
            let mut weights = Vec::new();
            for suffix in ["to_q", "to_k", "to_v"] {
                let key = format!("{p}.{suffix}");
                let t = self.weights.exact(&format!("{key}.weight"), &[x.c, x.c])?;
                ensure!(
                    !self.weights.contains(&format!("{key}.bias")),
                    "direct QKV shape"
                );
                weights.push(
                    self.weights
                        .cache(&format!("{key}.weight"), Layout::Raw, || {
                            self.weights.weight_data(t.data())
                        })?,
                );
            }
            let make = || self.g.activation(x.h, x.w, x.c, Precision::from_half(half));
            let (q, k, v) = (make()?, make()?, make()?);
            let rows = x.h * x.w;
            let chunk = self
                .options
                .compute
                .chunk
                .min(((self.options.ffn.proj_budget / (x.c * x.c)).max(64) / 64) * 64);
            ensure!(
                !input_half || (half && rows % 64 == 0 && x.c % self.options.ffn.proj_n == 0),
                "aligned half QKV"
            );
            let (tm, tn, tz, kernel) = if packed_kv {
                if self.options.attention.qkv_shared {
                    (32, 32, 1, "qkv_head_triple32")
                } else {
                    (64, 64, 3, "qkv_head64")
                }
            } else {
                (
                    64,
                    if input_half {
                        self.options.ffn.proj_n
                    } else {
                        64
                    },
                    3,
                    "",
                )
            };
            if packed_kv && self.state.batch.get() == 1 {
                if let Ok(dir) = std::env::var("ILLUSTRIOUS_QKV_CAPTURE_DIR") {
                    let dir = std::path::Path::new(&dir).join(format!("{rows}-{}", x.c));
                    if !dir.exists() {
                        fs::create_dir_all(&dir)?;
                        self.g.flush()?;
                        for (name, b, len) in [
                            ("x", &**x.buffer(), rows * x.c * 2),
                            ("q", &weights[0], x.c * x.c * 2),
                            ("k", &weights[1], x.c * x.c * 2),
                            ("v", &weights[2], x.c * x.c * 2),
                        ] {
                            let data = unsafe {
                                std::slice::from_raw_parts(b.contents().cast::<u8>(), len)
                            };
                            fs::write(dir.join(format!("{name}.f16")), data)?;
                        }
                    }
                }
            }
            for base in (0..rows).step_by(chunk) {
                let n = chunk.min(rows - base);
                let params = [
                    x.h,
                    x.w,
                    x.c,
                    x.c,
                    1,
                    1,
                    0,
                    if packed_kv { self.state.batch.get() } else { 1 },
                    x.h,
                    x.w,
                    base,
                ]
                .map(|v| v as u32);
                self.g.run(|cmd| {
                    self.g.encode(
                        cmd,
                        if packed_kv {
                            kernel
                        } else if input_half {
                            if tn == 32 {
                                "qkv_aligned32"
                            } else {
                                "qkv_aligned64"
                            }
                        } else if half {
                            "qkv_direct_half"
                        } else {
                            "qkv_direct"
                        },
                        &[
                            x.buffer(),
                            &weights[0],
                            &weights[1],
                            &weights[2],
                            q.buffer(),
                            k.buffer(),
                            v.buffer(),
                        ],
                        &params,
                        MTLSize::new(x.c.div_ceil(tn) as u64, n.div_ceil(tm) as u64, tz),
                        128,
                        true,
                    )
                })?;
            }
            return Ok((q, k, v));
        }
        ensure!(
            !input_half && !packed_kv,
            "half/packed QKV requires direct path"
        );

        let begin = Instant::now();
        let wb = self.weights.cache(p, Layout::JoinedQkv, || {
            let mut joined = Vec::with_capacity(3 * x.c * x.c * 2);
            for suffix in ["to_q", "to_k", "to_v"] {
                let key = format!("{p}.{suffix}");
                let t = self.weights.exact(&format!("{key}.weight"), &[x.c, x.c])?;
                ensure!(
                    !self.weights.contains(&format!("{key}.bias")),
                    "QKV projection shape or bias"
                );
                joined.extend_from_slice(t.data());
            }
            Ok(self.g.data(&joined))
        })?;
        let bias = self.weights.cache(p, Layout::JoinedQkvBias, || {
            Ok(self.g.data(&vec![0; 6 * x.c]))
        })?;
        let y = self.conv_buffers(x, p, &wb, &bias, 3 * x.c, x.c, 1, 1, 0, 1, begin, false)?;
        let make = || self.g.activation(x.h, x.w, x.c, Precision::F32);
        let (q, k, v) = (make()?, make()?, make()?);
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                "split_qkv",
                &[y.buffer(), q.buffer(), k.buffer(), v.buffer()],
                &[(x.h * x.w) as u32, x.c as u32],
                size(x.n(), 1),
                256,
                false,
            )
        })?;
        Ok((q, k, v))
    }
}
