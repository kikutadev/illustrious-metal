//! Exact Metal adapter folding and direct output consumption.
use crate::gpu::Gpu;
use crate::util::size;
use anyhow::{bail, ensure, Result};
use metal::Buffer;
use safetensors::tensor::TensorView;
use safetensors::Dtype;

fn float_data(t: &TensorView) -> Result<Vec<f32>> {
    let v: Vec<f32> = match t.dtype() {
        Dtype::F16 => t
            .data()
            .chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        Dtype::BF16 => t
            .data()
            .chunks_exact(2)
            .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        Dtype::F32 => t
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect(),
        _ => bail!("unsupported adapter dtype"),
    };
    ensure!(v.iter().all(|v| v.is_finite()), "nonfinite adapter weights");
    Ok(v)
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
        (
            g.data(crate::util::bytes(&float_data(dn)?)),
            g.data(crate::util::bytes(&float_data(up)?)),
        )
    };
    let p = [o as u32, i as u32, r as u32, s.to_bits()];
    let rank_one = half && r == 1;
    let tile = if half { 64 } else { 16 };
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
            &[&ub, &db, wb],
            &[0, 0, offset],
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
    let raw = unsafe { std::slice::from_raw_parts(wb.contents().cast::<u8>().add(offset), len) };
    ensure!(
        raw.chunks_exact(2)
            .all(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7c00 != 0x7c00),
        "nonfinite merged weight"
    );
    Ok(())
}
