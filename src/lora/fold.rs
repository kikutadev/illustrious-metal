//! Exact Metal adapter folding and direct output consumption.
use crate::gpu::Gpu;
use crate::util::size;
use anyhow::{bail, ensure, Result};
use metal::Buffer;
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
    if s == 0. {
        return Ok(());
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
    let (db, ub) = if half {
        (g.data(dn.data()), g.data(up.data()))
    } else {
        (float_factor(g, dn)?, float_factor(g, up)?)
    };
    let p = [o as u32, i as u32, r as u32, s.to_bits()];
    let rank_one = half && r == 1;
    let tile = if half { 64 } else { 16 };
    let bad = g.data(&0u32.to_le_bytes());
    g.run(|c| {
        g.encode_offsets(
            c,
            if rank_one {
                "lora_merge_rank1"
            } else if half {
                "lora_merge"
            } else {
                "lora_merge_float"
            },
            &[&ub, &db, wb, &bad],
            &[0, 0, offset, 0],
            &p,
            if rank_one {
                size(i.div_ceil(256), o)
            } else {
                size(i.div_ceil(tile), o.div_ceil(tile))
            },
            if half && !rank_one { 128 } else { 256 },
            true,
        )
    })?;
    g.flush()?;
    ensure!(
        unsafe { *bad.contents().cast::<u32>() } == 0,
        "nonfinite merged weight"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
