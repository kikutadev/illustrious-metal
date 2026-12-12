//! Exact Metal adapter folding and direct output consumption.
use super::plan::{Delta, MergeJob};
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
#[cfg(test)]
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
#[cfg(test)]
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
    if let Some(job) = PairPrepared::new(g, wb, offset, dn, up, None, o, i, r, s, false)? {
        g.run(|c| job.encode(g, c, wb, &bad))?;
        finish(g, &bad)?;
    }
    Ok(())
}

struct PairPrepared {
    down: Buffer,
    up: Buffer,
    offset: usize,
    params: [u32; 4],
    half: bool,
}

impl PairPrepared {
    fn new(
        g: &Gpu,
        wb: &Buffer,
        offset: usize,
        dn: &TensorView,
        up: &TensorView,
        mid: Option<&TensorView>,
        o: usize,
        i: usize,
        r: usize,
        s: f32,
        force_float: bool,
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
        let half =
            !force_float && mid.is_none() && dn.dtype() == Dtype::F16 && up.dtype() == Dtype::F16;
        let (down, up) = if let Some(mid) = mid {
            // Contract Tucker factors into a rank × flattened-input matrix,
            // never a dense output × input delta. Keep the contraction FP32.
            let down = float_factor(g, dn)?;
            let mid_buffer = float_factor(g, mid)?;
            let up = float_factor(g, up)?;
            let channels = dn.shape()[1];
            let spatial = i / channels;
            let count = r
                .checked_mul(i)
                .filter(|&n| n <= u32::MAX as usize)
                .ok_or_else(|| anyhow::anyhow!("LoCon factor size overflow"))?;
            let contracted = g.alloc(count * 4);
            g.run(|cmd| {
                g.encode(
                    cmd,
                    "lora_contract_mid",
                    &[&down, &mid_buffer, &contracted],
                    &[r as u32, channels as u32, spatial as u32, count as u32],
                    size(count, 1),
                    256,
                    false,
                )
            })?;
            (contracted, up)
        } else if half {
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

// Delta form and update rule are separate; only low-rank operands and
// a per-axis norm vector are allocated, never a dense delta matrix.
enum Prepared {
    Pair(PairPrepared),
    Hadamard {
        factors: [Buffer; 4],
        offset: usize,
        params: [u32; 5],
    },
    Kron {
        factors: [Buffer; 2],
        offset: usize,
        params: [u32; 5],
    },
    Dora {
        pair: PairPrepared,
        magnitude: Buffer,
        norm: Buffer,
        params: [u32; 7],
    },
}
impl Prepared {
    fn new(g: &Gpu, wb: &Buffer, offset: usize, job: &MergeJob<'_, '_>) -> Result<Option<Self>> {
        let (o, i, r, s) = (job.o, job.i, job.r, job.s);
        if s == 0. {
            return Ok(None);
        }
        ensure!(
            offset % 2 == 0
                && o.checked_mul(i)
                    .and_then(|n| n.checked_mul(2))
                    .and_then(|n| offset.checked_add(n))
                    .is_some_and(|end| end <= wb.length() as usize),
            "invalid fold buffer span"
        );
        Ok(Some(match &job.delta {
            Delta::Pair { dn, up, mid } => {
                let pair = PairPrepared::new(
                    g,
                    wb,
                    offset,
                    dn,
                    up,
                    mid.as_ref(),
                    o,
                    i,
                    r,
                    s,
                    job.magnitude.is_some(),
                )?
                .expect("nonzero scale");
                if let Some(m) = &job.magnitude {
                    let magnitude = float_factor(g, &m.values)?;
                    let norm = g.alloc(4 * if m.output_axis { o } else { m.channels });
                    Self::Dora {
                        pair,
                        magnitude,
                        norm,
                        params: [
                            o as u32,
                            i as u32,
                            r as u32,
                            m.channels as u32,
                            u32::from(m.output_axis),
                            m.alpha.to_bits(),
                            s.to_bits(),
                        ],
                    }
                } else {
                    Self::Pair(pair)
                }
            }
            Delta::Hadamard { a, b, c, d } => Self::Hadamard {
                factors: [
                    float_factor(g, a)?,
                    float_factor(g, b)?,
                    float_factor(g, c)?,
                    float_factor(g, d)?,
                ],
                offset,
                params: [
                    o as u32,
                    i as u32,
                    r as u32,
                    d.shape()[0] as u32,
                    s.to_bits(),
                ],
            },
            Delta::Kron { a, b } => Self::Kron {
                factors: [float_factor(g, a)?, float_factor(g, b)?],
                offset,
                params: [
                    (o * i) as u32,
                    i as u32,
                    b.shape()[0] as u32,
                    b.shape()[1..].iter().product::<usize>() as u32,
                    s.to_bits(),
                ],
            },
        }))
    }
    fn encode(&self, g: &Gpu, c: &CommandBufferRef, wb: &Buffer, bad: &Buffer) {
        match self {
            Self::Pair(pair) => pair.encode(g, c, wb, bad),
            Self::Hadamard {
                factors,
                offset,
                params,
            } => {
                let [o, i, ..] = *params;
                g.encode_offsets(
                    c,
                    "lora_merge_hadamard",
                    &[&factors[0], &factors[1], &factors[2], &factors[3], wb, bad],
                    &[0, 0, 0, 0, *offset, 0],
                    params,
                    size((i as usize).div_ceil(16), (o as usize).div_ceil(16)),
                    256,
                    true,
                );
            }
            Self::Kron {
                factors,
                offset,
                params,
            } => {
                g.encode_offsets(
                    c,
                    "lora_merge_kron",
                    &[&factors[0], &factors[1], wb, bad],
                    &[0, 0, *offset, 0],
                    params,
                    size(params[0] as usize, 1),
                    256,
                    false,
                );
            }
            Self::Dora {
                pair,
                magnitude,
                norm,
                params,
            } => {
                let [o, i, _, channels, axis, ..] = *params;
                let groups = if axis == 1 { o } else { channels };
                g.encode_offsets(
                    c,
                    "lora_dora_norm",
                    &[&pair.up, &pair.down, wb, norm],
                    &[0, 0, pair.offset, 0],
                    params,
                    size(groups as usize, 1),
                    256,
                    true,
                );
                g.encode_offsets(
                    c,
                    "lora_dora_apply",
                    &[&pair.up, &pair.down, wb, magnitude, norm, bad],
                    &[0, 0, pair.offset, 0, 0, 0],
                    params,
                    size(o as usize * i as usize, 1),
                    256,
                    false,
                );
            }
        }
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
    jobs: &[MergeJob<'_, '_>],
) -> Result<()> {
    let bad = g.data(&0u32.to_le_bytes());
    for chunk in jobs.chunks(4) {
        let mut prepared = Vec::with_capacity(chunk.len());
        for job in chunk {
            let offset = (job.w.data().as_ptr() as usize)
                .checked_sub(base.as_ptr() as usize)
                .ok_or_else(|| anyhow::anyhow!("invalid fold offset"))?;
            if let Some(p) = Prepared::new(g, wb, offset, job)? {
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
    fn typed_deltas_and_magnitude_match_cpu_in_ordered_stack() -> Result<()> {
        use super::super::plan::Magnitude;
        let (o, i, r) = (4, 6, 2);
        let values = |n: usize| {
            (0..n)
                .map(|j| (j as i32 % 7 - 3) as f32 / 16.)
                .collect::<Vec<_>>()
        };
        let a = values(o * r);
        let b = values(r * i);
        let c = values(o * r).into_iter().rev().collect::<Vec<_>>();
        let d = values(r * i).into_iter().rev().collect::<Vec<_>>();
        let ka = values(2 * 2);
        let kb = values(2 * 3);
        let mag = [0.25f32, 0.5, 0.75, 1.];
        let initial = values(o * i);
        let bits = initial
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect::<Vec<_>>();
        let base = crate::util::bytes(&bits);
        let round = |v: f32| half::f16::from_f32(v).to_f32();
        let mut expected = initial.clone();
        for row in 0..o {
            for col in 0..i {
                let ix = row * i + col;
                let dot = |up: &[f32], dn: &[f32]| {
                    (0..r)
                        .map(|t| up[row * r + t] * dn[t * i + col])
                        .sum::<f32>()
                };
                expected[ix] = round(expected[ix] + 0.75 * dot(&a, &b) * dot(&c, &d));
                expected[ix] = round(
                    expected[ix] - 0.5 * ka[(row / 2) * 2 + col / 3] * kb[(row % 2) * 3 + col % 3],
                );
            }
            let norm = expected[row * i..(row + 1) * i]
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt()
                + f32::EPSILON;
            for v in &mut expected[row * i..(row + 1) * i] {
                *v = round(*v + 0.5 * (*v * mag[row] / norm - *v));
            }
        }
        // Use explicit views (the test exercises both encoder configurations).
        let a = TensorView::new(Dtype::F32, vec![o, r], crate::util::bytes(&a))?;
        let b = TensorView::new(Dtype::F32, vec![r, i], crate::util::bytes(&b))?;
        let c = TensorView::new(Dtype::F32, vec![o, r], crate::util::bytes(&c))?;
        let d = TensorView::new(Dtype::F32, vec![r, i], crate::util::bytes(&d))?;
        let ka = TensorView::new(Dtype::F32, vec![2, 2], crate::util::bytes(&ka))?;
        let kb = TensorView::new(Dtype::F32, vec![2, 3], crate::util::bytes(&kb))?;
        let w = TensorView::new(Dtype::F16, vec![o, i], base)?;
        let m = TensorView::new(Dtype::F32, vec![o, 1], crate::util::bytes(&mag))?;
        let jobs = [
            MergeJob {
                key: "test".into(),
                w: w.clone(),
                delta: Delta::Hadamard {
                    a: a.clone(),
                    b: b.clone(),
                    c,
                    d,
                },
                magnitude: None,
                o,
                i,
                r,
                s: 0.75,
            },
            MergeJob {
                key: "test".into(),
                w: w.clone(),
                delta: Delta::Kron { a: ka, b: kb },
                magnitude: None,
                o,
                i,
                r: 0,
                s: -0.5,
            },
            MergeJob {
                key: "test".into(),
                w,
                delta: Delta::Pair {
                    dn: b,
                    up: a,
                    mid: None,
                },
                magnitude: Some(Magnitude {
                    values: m,
                    alpha: 0.,
                    output_axis: true,
                    channels: i,
                }),
                o,
                i,
                r,
                s: 0.5,
            },
        ];
        for shared in [false, true] {
            let g = Gpu::new(crate::gpu::GpuConfig {
                shared_encoder: shared,
                dependency_barriers: shared,
                ..Default::default()
            })?;
            let all = g.data(base);
            fold_jobs(&g, &all, base, &jobs)?;
            let one = g.data(base);
            for job in &jobs {
                fold_jobs(&g, &one, base, std::slice::from_ref(job))?;
            }
            let read = |b: &Buffer| unsafe {
                std::slice::from_raw_parts(b.contents().cast::<u8>(), base.len()).to_vec()
            };
            assert_eq!(read(&all), read(&one));
            let got = read(&all);
            for (raw, reference) in got.chunks_exact(2).zip(&expected) {
                let actual = half::f16::from_bits(u16::from_le_bytes([raw[0], raw[1]])).to_f32();
                assert!(
                    (actual - reference).abs() <= 0.00025,
                    "{actual} != {reference}"
                );
            }
            assert_ne!(got, base);
        }
        Ok(())
    }
    #[test]
    fn locon_mid_matches_explicit_contraction_in_ordered_stack() -> Result<()> {
        let g = Gpu::new(crate::gpu::GpuConfig::default())?;
        // Non-symmetric rank-two mid, non-square kernel, mixed FP16/BF16/F32.
        let (o, c, r, spatial) = (3, 4, 2, 6);
        let i = c * spatial;
        let values = |n: usize| {
            (0..n)
                .map(|j| (j as i32 % 11 - 5) as f32 / 32.)
                .collect::<Vec<_>>()
        };
        let down = values(r * c);
        let mid = values(r * r * spatial);
        let up = values(o * r);
        let raw_half = |v: &[f32]| {
            v.iter()
                .flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes())
                .collect::<Vec<_>>()
        };
        let raw_bfloat = |v: &[f32]| {
            v.iter()
                .flat_map(|x| half::bf16::from_f32(*x).to_bits().to_le_bytes())
                .collect::<Vec<_>>()
        };
        let raw_f32 = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let dn = raw_half(&down);
        let md = raw_bfloat(&mid);
        let up = raw_f32(&up);
        let base = raw_half(&values(o * i));
        let mut expanded = vec![0f32; r * i];
        for a in 0..r {
            for b in 0..c {
                for k in 0..spatial {
                    expanded[a * i + b * spatial + k] = (0..r)
                        .map(|t| mid[(a * r + t) * spatial + k] * down[t * c + b])
                        .sum();
                }
            }
        }
        let expanded = raw_f32(&expanded);
        let up = TensorView::new(Dtype::F32, vec![o, r], &up)?;
        let expected = g.data(&base);
        let actual = g.data(&base);
        let mut jobs = Vec::new();
        for s in [0.5, -0.75, 0.25, 1., -0.5] {
            fold_buffer(
                &g,
                &expected,
                0,
                &TensorView::new(Dtype::F32, vec![r, i], &expanded)?,
                &up,
                o,
                i,
                r,
                s,
            )?;
            jobs.push(MergeJob {
                key: "test".into(),
                w: TensorView::new(Dtype::F16, vec![o, c, 2, 3], &base)?,
                delta: Delta::Pair {
                    dn: TensorView::new(Dtype::F16, vec![r, c, 1, 1], &dn)?,
                    up: up.clone(),
                    mid: Some(TensorView::new(Dtype::BF16, vec![r, r, 2, 3], &md)?),
                },
                magnitude: None,
                o,
                i,
                r,
                s,
            });
        }
        fold_jobs(&g, &actual, &base, &jobs)?;
        let read = |b: &Buffer| unsafe {
            std::slice::from_raw_parts(b.contents().cast::<u8>(), base.len()).to_vec()
        };
        assert_eq!(read(&actual), read(&expected));
        Ok(())
    }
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
            for s in [0.35, -0.7, 0.13, 1., -0.29, 0.9] {
                let dn = TensorView::new(Dtype::F16, vec![3, 7], &dn)?;
                let up = TensorView::new(Dtype::F16, vec![5, 3], &up)?;
                fold_buffer(&g, &reference, 0, &dn, &up, 5, 7, 3, s)?;
                jobs.push(MergeJob {
                    key: "test".into(),
                    w: TensorView::new(Dtype::F16, vec![5, 7], &base)?,
                    delta: Delta::Pair { dn, up, mid: None },
                    magnitude: None,
                    o: 5,
                    i: 7,
                    r: 3,
                    s,
                });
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
