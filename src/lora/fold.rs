//! Exact Metal adapter folding and direct output consumption.
use super::plan::MergeJob;
use crate::gpu::Gpu;
use crate::util::size;
use anyhow::{bail, ensure, Result};
use metal::{Buffer, CommandBufferRef};
use safetensors::tensor::TensorView;
use safetensors::Dtype;

/// Convert directly into the allocation consumed by Metal. F32 input is
/// already in the required representation and needs only a validated upload.
fn float_factor(g: &Gpu, t: &TensorView) -> Result<Buffer> {
    if t.dtype() == Dtype::F32 {
        ensure!(
            t.data()
                .chunks_exact(4)
                .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
            "nonfinite adapter weights"
        );
        return Ok(g.data(t.data()));
    }
    let convert: fn(u16) -> f32 = match t.dtype() {
        Dtype::F16 => |v| half::f16::from_bits(v).to_f32(),
        Dtype::BF16 => |v| half::bf16::from_bits(v).to_f32(),
        _ => bail!("unsupported adapter dtype"),
    };
    let buffer = g.alloc(
        t.data()
            .len()
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("factor size overflow"))?,
    );
    let dst = unsafe {
        std::slice::from_raw_parts_mut(buffer.contents().cast::<f32>(), t.data().len() / 2)
    };
    for (v, b) in dst.iter_mut().zip(t.data().chunks_exact(2)) {
        *v = convert(u16::from_le_bytes([b[0], b[1]]));
        ensure!(v.is_finite(), "nonfinite adapter weights");
    }
    Ok(buffer)
}
pub(super) fn fold_weight<T>(
    g: &Gpu,
    base: &[u8],
    dn: &TensorView,
    up: &TensorView,
    o: usize,
    i: usize,
    r: usize,
    s: f32,
    consume: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    if s == 0. {
        return consume(base);
    }
    let wb = g.data(base);
    fold_buffer(g, &wb, 0, dn, up, o, i, r, s)?;
    let raw = unsafe { std::slice::from_raw_parts(wb.contents().cast::<u8>(), base.len()) };
    consume(raw)
}

/// Fold in place into a shared full-tensor allocation. Each dispatch rounds
/// back to FP16 and completes before the next adapter observes its result.
pub(super) fn fold_buffer(
    g: &Gpu,
    wb: &Buffer,
    offset: usize,
    dn: &TensorView,
    up: &TensorView,
    o: usize,
    i: usize,
    r: usize,
    s: f32,
) -> Result<()> {
    let bad = g.data(&0u32.to_le_bytes());
    if let Some(job) = Prepared::new(g, wb, offset, dn, up, o, i, r, s)? {
        g.run(|c| job.encode(g, c, wb, &bad))?;
        finish(g, &bad)?;
    }
    Ok(())
}

struct Prepared {
    down: Buffer,
    up: Buffer,
    offset: usize,
    params: [u32; 4],
    half: bool,
}

impl Prepared {
    fn new(
        g: &Gpu,
        wb: &Buffer,
        offset: usize,
        dn: &TensorView,
        up: &TensorView,
        o: usize,
        i: usize,
        r: usize,
        s: f32,
    ) -> Result<Option<Self>> {
        if s == 0. {
            return Ok(None);
        }
        let len = o
            .checked_mul(i)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("weight span overflow"))?;
        ensure!(
            offset % 2 == 0
                && offset
                    .checked_add(len)
                    .is_some_and(|end| end <= wb.length() as usize),
            "invalid fold buffer span"
        );
        let half = dn.dtype() == Dtype::F16 && up.dtype() == Dtype::F16;
        let (down, up) = if half {
            (g.data(dn.data()), g.data(up.data()))
        } else {
            (float_factor(g, dn)?, float_factor(g, up)?)
        };
        Ok(Some(Self {
            down,
            up,
            offset,
            params: [o as u32, i as u32, r as u32, s.to_bits()],
            half,
        }))
    }

    fn encode(&self, g: &Gpu, c: &CommandBufferRef, wb: &Buffer, bad: &Buffer) {
        let [o, i, r, _] = self.params;
        let (o, i) = (o as usize, i as usize);
        let rank_one = self.half && r == 1;
        let tile = if self.half { 64 } else { 16 };
        g.encode_offsets(
            c,
            if rank_one {
                "lora_merge_rank1"
            } else if self.half {
                "lora_merge"
            } else {
                "lora_merge_float"
            },
            &[&self.up, &self.down, wb, bad],
            &[0, 0, self.offset, 0],
            &self.params,
            if rank_one {
                size(i.div_ceil(256), o)
            } else {
                size(i.div_ceil(tile), o.div_ceil(tile))
            },
            if self.half && !rank_one { 128 } else { 256 },
            true,
        );
    }
}

fn finish(g: &Gpu, bad: &Buffer) -> Result<()> {
    g.flush()?;
    ensure!(
        unsafe { *bad.contents().cast::<u32>() } == 0,
        "nonfinite merged weight"
    );
    Ok(())
}

/// Ordered adapters on one weight, with at most four factor pairs resident
/// per submission. Each dispatch still rounds to FP16 before the next reads.
pub(super) fn fold_jobs(
    g: &Gpu,
    wb: &Buffer,
    base: &[u8],
    jobs: &[(usize, MergeJob<'_, '_>)],
) -> Result<()> {
    let bad = g.data(&0u32.to_le_bytes());
    for chunk in jobs.chunks(4) {
        let mut prepared = Vec::with_capacity(chunk.len());
        for (_, job) in chunk {
            let offset = (job.w.data().as_ptr() as usize)
                .checked_sub(base.as_ptr() as usize)
                .ok_or_else(|| anyhow::anyhow!("invalid fold offset"))?;
            if let Some(p) =
                Prepared::new(g, wb, offset, &job.dn, &job.up, job.o, job.i, job.r, job.s)?
            {
                prepared.push(p);
            }
        }
        if !prepared.is_empty() {
            g.run(|c| {
                for p in &prepared {
                    p.encode(g, c, wb, &bad);
                }
            })?;
            finish(g, &bad)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordered_fold_batch_matches_single_dispatches() -> Result<()> {
        for shared_encoder in [false, true] {
            let g = Gpu::new(crate::gpu::GpuConfig {
                shared_encoder,
                dependency_barriers: shared_encoder,
                ..Default::default()
            })?;
            let base = vec![0u8; 5 * 7 * 2];
            let dn = (0..3 * 7)
                .flat_map(|_| half::f16::from_f32(0.3).to_bits().to_le_bytes())
                .collect::<Vec<_>>();
            let up = (0..5 * 3)
                .flat_map(|_| half::f16::from_f32(-0.2).to_bits().to_le_bytes())
                .collect::<Vec<_>>();
            let reference = g.data(&base);
            let batched = g.data(&base);
            let mut jobs = Vec::new();
            for (index, s) in [0.35, -0.7, 0.13, 1., -0.29, 0.9].into_iter().enumerate() {
                let dn = TensorView::new(Dtype::F16, vec![3, 7], &dn)?;
                let up = TensorView::new(Dtype::F16, vec![5, 3], &up)?;
                fold_buffer(&g, &reference, 0, &dn, &up, 5, 7, 3, s)?;
                jobs.push((
                    index,
                    MergeJob {
                        key: "test".into(),
                        w: TensorView::new(Dtype::F16, vec![5, 7], &base)?,
                        dn,
                        up,
                        o: 5,
                        i: 7,
                        r: 3,
                        s,
                    },
                ));
            }
            fold_jobs(&g, &batched, &base, &jobs)?;
            let read = |b: &Buffer| unsafe {
                std::slice::from_raw_parts(b.contents().cast::<u8>(), base.len()).to_vec()
            };
            assert_eq!(read(&reference), read(&batched));
        }
        Ok(())
    }
    #[test]
    fn all_fold_kernels_reject_stored_half_overflow() -> Result<()> {
        let g = Gpu::new(crate::gpu::GpuConfig::default())?;
        for (dtype, rank) in [(Dtype::F16, 1), (Dtype::F16, 3), (Dtype::F32, 3)] {
            let make = |n: usize| -> Vec<u8> {
                if dtype == Dtype::F16 {
                    (0..n)
                        .flat_map(|_| half::f16::from_f32(512.).to_bits().to_le_bytes())
                        .collect()
                } else {
                    (0..n).flat_map(|_| 512f32.to_le_bytes()).collect()
                }
            };
            let dn = make(rank * 7);
            let up = make(5 * rank);
            let dn = TensorView::new(dtype, vec![rank, 7], &dn)?;
            let up = TensorView::new(dtype, vec![5, rank], &up)?;
            let base = vec![0u8; 5 * 7 * 2];
            assert!(fold_weight(&g, &base, &dn, &up, 5, 7, rank, 1., |_| Ok(())).is_err());
            let mut invalid = base.clone();
            invalid[..2].copy_from_slice(&0x7e00u16.to_le_bytes());
            assert!(fold_weight(&g, &invalid, &dn, &up, 5, 7, rank, 0.0001, |_| Ok(())).is_err());
            fold_weight(&g, &base, &dn, &up, 5, 7, rank, 0.0001, |_| Ok(()))?;
        }
        Ok(())
    }
    #[test]
    fn mixed_factor_upload_exact_and_finite() -> Result<()> {
        let g = Gpu::new(crate::gpu::GpuConfig::default())?;
        for dtype in [Dtype::F16, Dtype::BF16, Dtype::F32] {
            let values = [-0.0f32, 0., -0.125, 0.5, 1.25];
            let raw: Vec<u8> = match dtype {
                Dtype::F16 => values
                    .iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
                    .collect(),
                Dtype::BF16 => values
                    .iter()
                    .flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes())
                    .collect(),
                _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            };
            let b = float_factor(&g, &TensorView::new(dtype, vec![1, 5], &raw)?)?;
            let got = unsafe { std::slice::from_raw_parts(b.contents().cast::<f32>(), 5) };
            assert!(got
                .iter()
                .zip(values)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        let bad = f32::INFINITY.to_le_bytes();
        assert!(float_factor(&g, &TensorView::new(Dtype::F32, vec![1, 1], &bad)?).is_err());
        let bad = 0x7fc0u16.to_le_bytes();
        assert!(float_factor(&g, &TensorView::new(Dtype::BF16, vec![1, 1], &bad)?).is_err());
        Ok(())
    }
}
