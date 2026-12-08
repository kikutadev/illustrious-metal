//! Shape-dependent Metal kernel choices and their matching launch geometry.
//! Pure policy: no allocation, weight loading or GPU calls.
use crate::{
    config::{AttentionOptions, ComputeOptions, FfnOptions, ModelOptions},
    util::size,
};
use anyhow::{ensure, Result};
use metal::MTLSize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tile {
    pub(crate) kernel: &'static str,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) threads: usize,
}
impl Tile {
    pub(crate) fn new(kernel: &'static str, m: usize, n: usize, threads: usize) -> Self {
        Self {
            kernel,
            m,
            n,
            threads,
        }
    }
    pub(crate) fn grid(self, rows: usize, channels: usize) -> MTLSize {
        size(channels.div_ceil(self.n), rows.div_ceil(self.m))
    }
}
pub(crate) fn half_gemm(options: &ComputeOptions, rows: usize, co: usize, ci: usize) -> Tile {
    if options.gemm_shape
        && options.gemm_k == 32
        && rows % 64 == 0
        && co % 32 == 0
        && ci % 32 == 0
        && (co >= 4096 || ci >= 4096)
    {
        return Tile::new("linear_half_m64n32", 64, 32, 128);
    }
    if options.gemm_aligned
        && options.gemm_k == 32
        && rows % 64 == 0
        && co % 64 == 0
        && ci % 32 == 0
    {
        return Tile::new("linear_half_aligned", 64, 64, 128);
    }
    Tile::new(
        match options.gemm_k {
            16 => "linear_half_k16",
            64 => "linear_half_k64",
            _ => "linear_half_fragment64",
        },
        64,
        64,
        128,
    )
}

pub(crate) fn geglu(options: &FfnOptions, ci: usize, co: usize) -> Tile {
    let (kernel, tm, tn) = match options.ffn_tile {
        1 => ("ffn_geglu_vec", 64, 32),
        2 if ci % 64 == 0 => ("ffn_geglu_vec_k64", 64, 32),
        3 => ("ffn_geglu_vec_m32", 32, 32),
        4 if co % 64 == 0 => ("ffn_geglu_vec_n64", 64, 64),
        5 if co % 64 == 0 => ("ffn_geglu_vec_m32n64", 32, 64),
        6 => ("ffn_geglu_float", 64, 32),
        7 => ("ffn_geglu_serp", 64, 32),
        8 => ("ffn_geglu_2sg", 64, 32),
        9 => ("ffn_geglu_2sg_half", 64, 32),
        _ => ("ffn_geglu_fused", 64, 32),
    };
    Tile::new(
        kernel,
        tm,
        tn,
        if kernel.starts_with("ffn_geglu_2sg") {
            64
        } else {
            128
        },
    )
}

pub(crate) fn ffn_down(
    options: &FfnOptions,
    is_ffn: bool,
    ci: usize,
    co: usize,
    tn: usize,
    cache_delta: bool,
    residual_half: bool,
) -> Result<Tile> {
    let (kernel, tn) = if tn == 32 {
        ("ffn_down_add32", 32)
    } else {
        ("ffn_down_add64", 64)
    };
    let kernel = if is_ffn && ci % options.ffn_down_k == 0 {
        match (tn, options.ffn_down_k) {
            (32, 16) => "ffn_down_add32k16",
            (32, 64) => "ffn_down_add32k64",
            (64, 16) => "ffn_down_add64k16",
            (64, 64) => "ffn_down_add64k64",
            _ => kernel,
        }
    } else {
        kernel
    };
    let kernel = if cache_delta {
        if tn == 32 {
            "ffn_down_cache32"
        } else {
            "ffn_down_cache64"
        }
    } else {
        kernel
    };
    let kernel = if residual_half {
        ensure!(!cache_delta, "half residual cannot cache delta");
        if tn == 32 {
            "ffn_down_half32"
        } else {
            "ffn_down_half64"
        }
    } else {
        kernel
    };
    let (kernel, tm, tn, threads) =
        if is_ffn && !cache_delta && !residual_half && options.ffn_swizzle == 1 {
            match options.ffn_down_tile {
                1 => ("ffn_down_add_m32n64", 32, 64, 128),
                2 => ("ffn_down_add_m32n32", 32, 32, 128),
                // Shape policy based on measured 1280/640-channel SDXL FFN.
                5 if ci == 5120 && co == 1280 => ("ffn_down_add64", 64, 64, 128),
                5 if ci == 2560 && co == 640 => ("ffn_down_add_m32n32", 32, 32, 128),
                4 => (
                    if tn == 32 {
                        "ffn_down_add_ping32"
                    } else {
                        "ffn_down_add_ping64"
                    },
                    64,
                    tn,
                    128,
                ),
                _ => (kernel, 64, tn, 128),
            }
        } else {
            (kernel, 64, tn, 128)
        };
    Ok(Tile::new(kernel, tm, tn, threads))
}

/// K and V use either ordinary token-major rows or distinct packed head layouts.
/// In the packed case K is [batch,head,channel,token], V [batch,head,token,channel].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvLayout {
    Rows,
    Heads,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FlashKernel {
    pub(crate) name: &'static str,
    pub(crate) layout: KvLayout,
    pub(crate) query_tile: usize,
    key_multiple: usize,
    max_keys: usize,
    pub(crate) half_out: bool,
}
impl FlashKernel {
    pub(crate) fn named(name: &str) -> Result<Self> {
        HALF_FLASH
            .iter()
            .copied()
            .find(|k| k.name == name)
            .ok_or_else(|| anyhow::anyhow!("unknown half flash kernel {name}"))
    }
    pub(crate) fn validate(self, nq: usize, nk: usize, causal: bool) -> Result<()> {
        ensure!(
            nq > 0
                && nk > 0
                && nk <= self.max_keys
                && nk % self.key_multiple == 0
                && (self.key_multiple == 1 || nq % self.query_tile == 0),
            "attention shape for {}",
            self.name
        );
        ensure!(
            !causal || (self.key_multiple == 1 && self.max_keys == usize::MAX),
            "causal attention unsupported by {}",
            self.name
        );
        Ok(())
    }
    pub(crate) fn threads(self) -> usize {
        self.query_tile * 4
    }
    pub(crate) fn grid(self, rows: usize, c: usize, batch: usize) -> MTLSize {
        MTLSize::new(
            rows.div_ceil(self.query_tile) as u64,
            (c / 64) as u64,
            batch as u64,
        )
    }
    pub(crate) fn chunk(self, nq: usize, rows: usize) -> usize {
        if self.max_keys != usize::MAX {
            nq.min(8192).div_ceil(32) * 32
        } else {
            rows.max(32).div_ceil(self.query_tile) * self.query_tile
        }
    }
}
const fn flash(
    name: &'static str,
    layout: KvLayout,
    q: usize,
    k: usize,
    max_keys: usize,
    half_out: bool,
) -> FlashKernel {
    FlashKernel {
        name,
        layout,
        query_tile: q,
        key_multiple: k,
        max_keys,
        half_out,
    }
}
use KvLayout::{Heads, Rows};
const HALF_FLASH: &[FlashKernel] = &[
    flash("flash_half64", Rows, 32, 1, usize::MAX, false),
    flash("flash_half64_exp2", Rows, 32, 1, usize::MAX, false),
    flash("flash_half64_out", Rows, 32, 1, usize::MAX, true),
    flash("flash_half64_out_exp2", Rows, 32, 1, usize::MAX, true),
    flash("flash_cross80_out", Rows, 32, 1, 80, true),
    flash("flash_cross96_exact_out", Rows, 32, 1, 96, true),
    flash("flash_self_aligned_out", Rows, 32, 32, usize::MAX, true),
    flash("flash_transpose32_out", Rows, 32, 32, usize::MAX, true),
    flash("flash_transpose64_out", Rows, 32, 64, usize::MAX, true),
    flash("flash_head32_out", Heads, 32, 32, usize::MAX, true),
    flash("flash_head64_out", Heads, 32, 64, usize::MAX, true),
    flash(
        "flash_head_q32k32_float_out",
        Heads,
        32,
        32,
        usize::MAX,
        true,
    ),
    flash(
        "flash_head_q32k64_float_out",
        Heads,
        32,
        64,
        usize::MAX,
        true,
    ),
    flash(
        "flash_head_q64k64_float_out",
        Heads,
        64,
        64,
        usize::MAX,
        true,
    ),
    flash("flash_vec32_out", Heads, 32, 32, usize::MAX, true),
    flash("flash_vec32_jmajor_out", Heads, 32, 32, usize::MAX, true),
    flash("flash_vec64_out", Heads, 32, 64, usize::MAX, true),
];

pub(crate) fn attention_output_half(o: &ModelOptions) -> bool {
    o.attention.attn_half_out
        && o.attention.half_attention
        && o.attention.flash
        && o.attention.flash_fragments
        && o.compute.fragments
        && o.compute.specialized
        && o.compute.tile == 64
        && !o.compute.direct
        && !o.compute.wide
        && !o.compute.packed
}
pub(crate) fn half_flash(
    o: &AttentionOptions,
    nq: usize,
    nk: usize,
    causal: bool,
    half_out: bool,
) -> Result<FlashKernel> {
    let aligned = half_out && !causal && nq % 32 == 0 && nk % 32 == 0 && !o.attn_exp2;
    let k64 = o.attn_k == 64 && nk % 64 == 0;
    let name = if o.cross80 && half_out && !causal && nk <= 80 && !o.attn_exp2 {
        "flash_cross80_out"
    } else if o.cross_exact && half_out && !causal && nq != nk && nk == 77 {
        "flash_cross96_exact_out"
    } else if aligned && o.attn_head {
        if o.attn_float && o.attn_vector {
            if k64 {
                "flash_vec64_out"
            } else if o.attn_jmajor {
                "flash_vec32_jmajor_out"
            } else {
                "flash_vec32_out"
            }
        } else if o.attn_float {
            if k64 && o.attn_q == 64 && nq % 64 == 0 {
                "flash_head_q64k64_float_out"
            } else if k64 {
                "flash_head_q32k64_float_out"
            } else {
                "flash_head_q32k32_float_out"
            }
        } else if k64 {
            "flash_head64_out"
        } else {
            "flash_head32_out"
        }
    } else if aligned && o.attn_k > 0 {
        if k64 {
            "flash_transpose64_out"
        } else {
            "flash_transpose32_out"
        }
    } else if aligned && o.attn_aligned {
        "flash_self_aligned_out"
    } else {
        match (half_out, o.attn_exp2) {
            (true, true) => "flash_half64_out_exp2",
            (true, false) => "flash_half64_out",
            (false, true) => "flash_half64_exp2",
            _ => "flash_half64",
        }
    };
    let kernel = FlashKernel::named(name)?;
    kernel.validate(nq, nk, causal)?;
    Ok(kernel)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{args::Options, config::ModelOptions};
    #[test]
    fn flash_layout_and_shape_policy() -> Result<()> {
        let mut args = Options::parse(&["--preset", "stream"].map(str::to_owned))?;
        args.apply_preset("render")?;
        let mut o = ModelOptions::parse(&args)?.attention;
        o.attn_jmajor = true;
        o.cross_exact = true;
        let p = half_flash(&o, 6144, 6144, false, true)?;
        assert_eq!(p.name, "flash_vec32_jmajor_out");
        assert_eq!(p.layout, Heads);
        assert_eq!(p.threads(), 128);
        let grid = p.grid(512, 640, 2);
        assert_eq!((grid.width, grid.height, grid.depth), (16, 10, 2));
        let p = half_flash(&o, 6144, 77, false, true)?;
        assert_eq!(p.name, "flash_cross96_exact_out");
        assert_eq!(p.layout, Rows);
        assert_eq!(p.chunk(6144, 512), 6144);
        assert!(p.validate(6144, 97, false).is_err());
        assert!(p.validate(77, 77, true).is_err());
        assert_eq!(half_flash(&o, 77, 77, true, false)?.name, "flash_half64");
        o.attn_vector = false;
        o.attn_q = 64;
        o.attn_k = 64;
        let p = half_flash(&o, 1536, 1536, false, true)?;
        assert_eq!(p.name, "flash_head_q64k64_float_out");
        assert_eq!(p.threads(), 256);
        assert!(p.validate(1537, 1536, false).is_err());
        assert!(p.validate(1536, 1537, false).is_err());
        assert_eq!(half_flash(&o, 1504, 1536, false, true)?.query_tile, 32);
        assert!(FlashKernel::named("flash_head_q64k64_bounded_out").is_err());
        Ok(())
    }
    #[test]
    fn remaining_half_flash_kernels_execute_shared_dispatch() -> Result<()> {
        use crate::gpu::{Gpu, GpuConfig};
        let g = Gpu::new(GpuConfig::default())?;
        let (nq, nk, c) = (64, 64, 64);
        let q = g.data(&vec![0u8; nq * c * 2]);
        let k = g.data(&vec![0u8; nk * c * 2]);
        let v = g.data(&half::f16::ONE.to_bits().to_le_bytes().repeat(nk * c));
        let kt = g.alloc(nk * c * 2);
        let vt = g.alloc(nk * c * 2);
        g.pack_attention_kv(&k, &v, &kt, &vt, nk, c, 1)?;
        for &plan in HALF_FLASH {
            let y = g.alloc(nq * c * if plan.half_out { 2 } else { 4 });
            let (kk, vv) = if plan.layout == Heads {
                (&kt, &vt)
            } else {
                (&k, &v)
            };
            g.run_half_flash(plan, [&q, kk, vv, &y], nq, nk, c, 1, false, 64)?;
            g.flush()?;
            if plan.half_out {
                let z = unsafe { std::slice::from_raw_parts(y.contents().cast::<u16>(), nq * c) };
                assert!(
                    z.iter().all(|&x| x == half::f16::ONE.to_bits()),
                    "{}",
                    plan.name
                );
            } else {
                assert!(
                    g.read(&y, nq * c)?.iter().all(|&x| (x - 1.).abs() < 1e-6),
                    "{}",
                    plan.name
                );
            }
        }
        Ok(())
    }
    #[test]
    fn measured_shape_policy_and_geometry() -> Result<()> {
        let mut opts = ModelOptions::parse(&Options::default())?;
        opts.compute.gemm_shape = true;
        opts.compute.gemm_aligned = true;
        opts.compute.gemm_k = 32;
        assert_eq!(
            half_gemm(&opts.compute, 1536, 5120, 1280),
            Tile::new("linear_half_m64n32", 64, 32, 128)
        );
        assert_eq!(
            half_gemm(&opts.compute, 1536, 1280, 1280),
            Tile::new("linear_half_aligned", 64, 64, 128)
        );
        assert_eq!(
            half_gemm(&opts.compute, 77, 1280, 1280).kernel,
            "linear_half_fragment64"
        );
        let g = half_gemm(&opts.compute, 1536, 5120, 1280).grid(1536, 5120);
        assert_eq!((g.width, g.height), (160, 24));
        opts.ffn.ffn_tile = 3;
        assert_eq!(
            geglu(&opts.ffn, 1280, 5120),
            Tile::new("ffn_geglu_vec_m32", 32, 32, 128)
        );
        opts.ffn.ffn_down_tile = 5;
        opts.ffn.ffn_swizzle = 1;
        opts.ffn.ffn_down_k = 32;
        assert_eq!(
            ffn_down(&opts.ffn, true, 5120, 1280, 32, false, false)?.kernel,
            "ffn_down_add64"
        );
        assert_eq!(
            ffn_down(&opts.ffn, true, 2560, 640, 64, false, false)?.kernel,
            "ffn_down_add_m32n32"
        );
        assert_eq!(
            ffn_down(&opts.ffn, true, 2560, 640, 64, true, false)?.kernel,
            "ffn_down_cache64"
        );
        assert_eq!(
            ffn_down(&opts.ffn, true, 2560, 640, 64, false, true)?.kernel,
            "ffn_down_half64"
        );
        assert!(ffn_down(&opts.ffn, true, 2560, 640, 64, true, true).is_err());
        Ok(())
    }
}
