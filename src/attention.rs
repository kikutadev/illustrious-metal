//! Attention projection, KV cache, and Metal attention dispatch.
use crate::dispatch::{attention_output_half, half_flash, FlashKernel, KvLayout};
use crate::{
    gpu::{Gpu, Precision, Tensor},
    model::Model,
    util::size,
};
use anyhow::{ensure, Context, Result};
use metal::{Buffer, MTLSize};

use std::fs;

// Both inference and microbench execute these exact Metal paths.
impl Gpu {
    pub(crate) fn pack_attention_kv(
        &self,
        k: &Buffer,
        v: &Buffer,
        kt: &Buffer,
        vt: &Buffer,
        nk: usize,
        c: usize,
        batch: usize,
    ) -> Result<()> {
        let n = nk
            .checked_mul(c)
            .and_then(|n| n.checked_mul(batch))
            .context("KV size overflow")?;
        ensure!(
            n <= u32::MAX as usize && [k, v, kt, vt].iter().all(|b| b.length() >= n as u64 * 2),
            "KV buffer capacity"
        );
        self.run(|cmd| {
            self.encode(
                cmd,
                "pack_attn_kv",
                &[k, v, kt, vt],
                &[nk as u32, c as u32, batch as u32],
                size(n, 1),
                256,
                false,
            )
        })
    }
    pub(crate) fn run_half_flash(
        &self,
        plan: FlashKernel,
        bs: [&Buffer; 4],
        nq: usize,
        nk: usize,
        c: usize,
        batch: usize,
        causal: bool,
        chunk: usize,
    ) -> Result<()> {
        plan.validate(nq, nk, causal)?;
        ensure!(
            c > 0 && c % 64 == 0 && batch > 0 && chunk > 0 && chunk % plan.query_tile == 0,
            "flash launch shape"
        );
        let qbytes = nq
            .checked_mul(c)
            .and_then(|n| n.checked_mul(batch))
            .and_then(|n| n.checked_mul(2))
            .context("Q size overflow")?;
        let kbytes = nk
            .checked_mul(c)
            .and_then(|n| n.checked_mul(batch))
            .and_then(|n| n.checked_mul(2))
            .context("KV size overflow")?;
        let ybytes = qbytes
            .checked_mul(if plan.half_out { 1 } else { 2 })
            .context("output size overflow")?;
        ensure!(
            [qbytes, kbytes, kbytes, ybytes]
                .iter()
                .zip(bs.iter())
                .all(|(&n, b)| b.length() >= n as u64),
            "flash buffer capacity"
        );
        for base in (0..nq).step_by(chunk) {
            let rows = chunk.min(nq - base);
            let params = [nk, nq, c, base, causal as usize].map(|n| n as u32);
            self.run(|cmd| {
                self.encode(
                    cmd,
                    plan.name,
                    &bs,
                    &params,
                    plan.grid(rows, c, batch),
                    plan.threads(),
                    true,
                )
            })?;
        }
        Ok(())
    }
}

impl Model<'_> {
    pub(crate) fn multi(
        &self,
        x: &Tensor,
        ctx: &Tensor,
        p: &str,
        y: &Tensor,
        input_half: bool,
        residual_half: bool,
    ) -> Result<()> {
        let half = self.options.attention.qkv_half
            && self.options.attention.half_attention
            && self.options.attention.flash
            && self.options.attention.flash_fragments
            && self.options.attention.direct_qkv
            && !self.options.compute.direct
            && self.options.compute.tile == 64;
        if self.options.attention.fuse_qkv && p.ends_with(".attn1") {
            let rows = x.h * x.w / self.state.batch.get();
            let packed = self.options.attention.qkv_head
                && input_half
                && half
                && attention_output_half(self.options)
                && self.options.ffn.proj_n == 64
                && rows % 64 == 0
                && half_flash(&self.options.attention, rows, rows, false, true)?.layout
                    == KvLayout::Heads;
            let layout = if packed {
                KvLayout::Heads
            } else {
                KvLayout::Rows
            };
            let (q, k, v) = self.qkv(x, p, half, input_half, layout)?;
            return self.attention_projection(&q, &k, &v, p, half, y, layout, residual_half);
        }

        let project = |x: &Tensor, key: &str, ih: bool| {
            if half {
                self.project_half(x, key, ih)
            } else {
                self.linear(x, key)
            }
        };
        let q = project(x, &format!("{p}.to_q"), input_half)?;
        let (k, v) = if self.options.attention.kv && p.ends_with(".attn2") {
            let id = (p.to_string(), self.state.context_id.get());
            let hit = self.state.kv_cache.borrow().get(&id).cloned();
            match hit {
                Some(kv) => kv,
                None => {
                    let k = project(ctx, &format!("{p}.to_k"), false)?;
                    let v = project(ctx, &format!("{p}.to_v"), false)?;
                    self.state
                        .kv_cache
                        .borrow_mut()
                        .insert(id, (k.clone(), v.clone()));
                    (k, v)
                }
            }
        } else {
            (
                project(ctx, &format!("{p}.to_k"), false)?,
                project(ctx, &format!("{p}.to_v"), false)?,
            )
        };
        self.attention_projection(&q, &k, &v, p, half, y, KvLayout::Rows, residual_half)
    }
    fn attention_projection(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        p: &str,
        inputs_half: bool,
        y: &Tensor,
        layout: KvLayout,
        residual_half: bool,
    ) -> Result<()> {
        let half = attention_output_half(self.options);
        let out = self.attend_store(
            q,
            k,
            v,
            false,
            self.options.attention.flash,
            half,
            inputs_half,
            layout,
        )?;
        let key = format!("{p}.to_out.0");
        if !(self.options.ffn.proj_residual
            && half
            && self.projection_add(
                &out,
                y,
                &key,
                self.options.ffn.proj_budget,
                self.options.ffn.proj_n,
                None,
                residual_half,
            )?)
        {
            ensure!(!residual_half, "half residual projection alignment");
            let z = self.conv_input(&out, &key, 1, 0, 1, half)?;
            self.add(y, &z)?;
        }
        Ok(())
    }
    pub(crate) fn attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        causal: bool,
        flash: bool,
    ) -> Result<Tensor> {
        self.attend_store(q, k, v, causal, flash, false, false, KvLayout::Rows)
    }
    fn attend_store(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        causal: bool,
        flash: bool,
        half_out: bool,
        inputs_half: bool,
        layout: KvLayout,
    ) -> Result<Tensor> {
        let precision = Precision::from_half(inputs_half);
        q.require(precision)?;
        k.require(precision)?;
        v.require(precision)?;
        ensure!(k.h == v.h && k.w == v.w, "attention key/value shape");
        ensure!(
            !(inputs_half || half_out)
                || ((flash || causal)
                    && self.options.attention.half_attention
                    && self.options.attention.flash_fragments),
            "half attention requires half flash kernels"
        );
        ensure!(
            layout == KvLayout::Rows || (inputs_half && half_out && (flash || causal)),
            "packed KV requires half flash attention"
        );
        let batch = self.state.batch.get();
        ensure!(
            q.h % batch == 0 && k.h % batch == 0 && v.h % batch == 0,
            "attention batch shape"
        );
        let nq = q.h * q.w / batch;
        let nk = k.h * k.w / batch;
        let c = q.c;
        ensure!(c % 64 == 0 && k.c == c && v.c == c, "attention shape");
        if flash || causal {
            let out = self
                .g
                .activation(q.h, q.w, c, Precision::from_half(half_out))?;
            let rows = self.options.attention.attn_rows.max(32).div_ceil(32) * 32;
            if self.options.attention.half_attention && self.options.attention.flash_fragments {
                // Flash kernel already rounds every Q/K/V operand to half. Move
                // that conversion outside the repeatedly loaded key tiles.
                let pack = |x: &Tensor, key: &'static str| -> Result<Buffer> {
                    if inputs_half {
                        return Ok(x.buffer().shared_buffer());
                    }
                    let b = self.g.scratch(key, x.n() * 2);
                    self.g.run(|cmd| {
                        self.g.encode(
                            cmd,
                            "cast_half",
                            &[x.buffer(), &b],
                            &[x.n() as u32],
                            size(x.n(), 1),
                            256,
                            false,
                        )
                    })?;
                    Ok(b)
                };
                let qb = pack(q, "attn_q_half")?;
                let kb = pack(k, "attn_k_half")?;
                let vb = pack(v, "attn_v_half")?;
                let plan = half_flash(&self.options.attention, nq, nk, causal, half_out)?;
                let head_major = plan.layout == KvLayout::Heads;
                let packed_kv = layout == KvLayout::Heads;
                ensure!(
                    !packed_kv || head_major,
                    "packed KV requires head-major attention"
                );
                let (kb, vb) = if head_major && !packed_kv {
                    let kt = self.g.scratch("head_k", k.n() * 2);
                    let vt = self.g.scratch("head_v", v.n() * 2);
                    self.g.pack_attention_kv(&kb, &vb, &kt, &vt, nk, c, batch)?;
                    (kt, vt)
                } else {
                    (kb, vb)
                };
                if head_major && batch == 1 && nq == nk {
                    if let Ok(dir) = std::env::var("ILLUSTRIOUS_ATTN_CAPTURE_DIR") {
                        let dir = std::path::Path::new(&dir).join(format!("{nq}-{nk}-{c}"));
                        if !dir.exists() {
                            fs::create_dir_all(&dir)?;
                            self.g.flush()?;
                            for (name, buf, len) in [
                                ("q", &qb, nq * c * 2),
                                ("k-head", &kb, nk * c * 2),
                                ("v-head", &vb, nk * c * 2),
                            ] {
                                let bytes = unsafe {
                                    std::slice::from_raw_parts(buf.contents().cast::<u8>(), len)
                                };
                                fs::write(dir.join(format!("{name}.f16")), bytes)?;
                            }
                        }
                    }
                }
                if !head_major
                    && !causal
                    && !packed_kv
                    && batch == 1
                    && nq != nk
                    && nk <= 96
                    && half_out
                {
                    if let Ok(dir) = std::env::var("ILLUSTRIOUS_CROSS_CAPTURE_DIR") {
                        let dir = std::path::Path::new(&dir).join(format!("{nq}-{nk}-{c}"));
                        if !dir.exists() {
                            fs::create_dir_all(&dir)?;
                            self.g.flush()?;
                            for (name, buf, len) in [
                                ("q", &qb, nq * c * 2),
                                ("k", &kb, nk * c * 2),
                                ("v", &vb, nk * c * 2),
                            ] {
                                let bytes = unsafe {
                                    std::slice::from_raw_parts(buf.contents().cast::<u8>(), len)
                                };
                                fs::write(dir.join(format!("{name}.f16")), bytes)?;
                            }
                        }
                    }
                }
                self.g.run_half_flash(
                    plan,
                    [&qb, &kb, &vb, out.buffer()],
                    nq,
                    nk,
                    c,
                    batch,
                    causal,
                    plan.chunk(nq, rows),
                )?;
                return Ok(out);
            }

            if self.options.compute.batch_grid
                && self.options.attention.flash_fragments
                && batch > 1
            {
                for base in (0..nq).step_by(rows) {
                    let r = rows.min(nq - base);
                    let params = [nk, nq, c, base, causal as usize].map(|a| a as u32);
                    self.g.run(|cmd| {
                        self.g.encode(
                            cmd,
                            "flash_fragment64",
                            &[q.buffer(), k.buffer(), v.buffer(), out.buffer()],
                            &params,
                            MTLSize::new(r.div_ceil(32) as u64, (c / 64) as u64, batch as u64),
                            128,
                            true,
                        )
                    })?;
                }
                return Ok(out);
            }
            for branch in 0..batch {
                let qo = branch * nq * c * 4;
                let ko = branch * nk * c * 4;
                for base in (0..nq).step_by(rows) {
                    let r = rows.min(nq - base);
                    let params = [nk, nq, c, base, causal as usize].map(|a| a as u32);
                    self.g.run(|cmd| {
                        self.g.encode_offsets(
                            cmd,
                            if self.options.attention.flash_fragments {
                                "flash_fragment64"
                            } else {
                                "flash64"
                            },
                            &[q.buffer(), k.buffer(), v.buffer(), out.buffer()],
                            &[qo, ko, ko, qo],
                            &params,
                            size(r.div_ceil(32), c / 64),
                            128,
                            true,
                        )
                    })?;
                }
            }
            return Ok(out);
        }
        let heads = c / 64;
        let rows = self.options.attention.attn_rows.min(nq);
        let scratch = self.g.scratch("multi_scores", rows * nk * heads * 4);
        let out = self.g.activation(q.h, q.w, c, Precision::F32)?;
        for branch in 0..batch {
            let qo = branch * nq * c * 4;
            let ko = branch * nk * c * 4;
            for base in (0..nq).step_by(rows) {
                let r = rows.min(nq - base);
                let params = [nk, 64, base, r, c].map(|a| a as u32);
                self.g
                    .run(|cmd| {
                        self.g.encode_offsets(
                            cmd,
                            "multi_scores",
                            &[q.buffer(), k.buffer(), &scratch],
                            &[qo, ko, 0],
                            &params,
                            MTLSize::new(
                                nk.div_ceil(32) as u64,
                                r.div_ceil(32) as u64,
                                heads as u64,
                            ),
                            128,
                            true,
                        );
                        self.g.encode_offsets(
                            cmd,
                            "multi_softmax",
                            &[&scratch],
                            &[0],
                            &params,
                            size(r, heads),
                            256,
                            true,
                        );
                        self.g.encode_offsets(
                            cmd,
                            "multi_weighted",
                            &[&scratch, v.buffer(), out.buffer()],
                            &[0, ko, qo],
                            &params,
                            MTLSize::new(2, r.div_ceil(32) as u64, heads as u64),
                            128,
                            true,
                        );
                    })
                    .with_context(|| format!("attention chunk {base}"))?;
            }
        }
        Ok(out)
    }
}
