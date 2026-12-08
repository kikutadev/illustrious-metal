//! Validated, immutable execution settings. No checkpoint or GPU allocation.
use crate::args::Options;
use anyhow::{ensure, Context, Result};

#[derive(Clone, Debug)]
pub(crate) struct WeightOptions {
    pub(crate) direct: bool,
    pub(crate) read_threads: usize,
    pub(crate) prefetch_mib: usize,
    pub(crate) resident: bool,
    pub(crate) resident_limit: u64,
    pub(crate) keep_weights: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct ModelOptions {
    pub(crate) compute: ComputeOptions,
    pub(crate) attention: AttentionOptions,
    pub(crate) ffn: FfnOptions,
    pub(crate) conv: ConvOptions,
    pub(crate) vae: VaeOptions,
    pub(crate) inference: InferenceOptions,
}

#[derive(Clone, Debug)]
pub(crate) struct ComputeOptions {
    pub(crate) direct: bool,
    pub(crate) chunk: usize,
    pub(crate) mac_budget: usize,
    pub(crate) tile: usize,
    pub(crate) specialized: bool,
    pub(crate) fragments: bool,
    pub(crate) wide: bool,
    pub(crate) packed: bool,
    pub(crate) half_linear: bool,
    pub(crate) batch_grid: bool,
    pub(crate) narrow_gemv: bool,
    pub(crate) gpu_pack: bool,
    pub(crate) gemm_k: usize,
    pub(crate) gemm_aligned: bool,
    pub(crate) gemm_shape: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct AttentionOptions {
    pub(crate) attn_rows: usize,
    pub(crate) flash: bool,
    pub(crate) flash_fragments: bool,
    pub(crate) fuse_qkv: bool,
    pub(crate) direct_qkv: bool,
    pub(crate) half_attention: bool,
    pub(crate) attn_half_out: bool,
    pub(crate) attn_exp2: bool,
    pub(crate) qkv_half: bool,
    pub(crate) cross80: bool,
    pub(crate) cross_exact: bool,
    pub(crate) attn_aligned: bool,
    pub(crate) attn_k: usize,
    pub(crate) attn_head: bool,
    pub(crate) attn_float: bool,
    pub(crate) attn_vector: bool,
    pub(crate) attn_jmajor: bool,
    pub(crate) attn_q: usize,
    pub(crate) qkv_head: bool,
    pub(crate) qkv_shared: bool,
    pub(crate) kv: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct FfnOptions {
    pub(crate) ff_half: bool,
    pub(crate) ffn_fused: bool,
    pub(crate) ffn_tile: usize,
    pub(crate) ffn_budget: usize,
    pub(crate) ffn_residual: bool,
    pub(crate) proj_half_norm: bool,
    pub(crate) half_spatial_residual: bool,
    pub(crate) spatial_out_fused: bool,
    pub(crate) proj_residual: bool,
    pub(crate) proj_n: usize,
    pub(crate) proj_budget: usize,
    pub(crate) ffn_swizzle: usize,
    pub(crate) ffn_split: usize,
    pub(crate) ffn_down_n: usize,
    pub(crate) ffn_down_k: usize,
    pub(crate) ffn_down_tile: usize,
    pub(crate) ffn_merge_fused: bool,
    pub(crate) ffn_merge_ranked: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct ConvOptions {
    pub(crate) winograd: bool,
    pub(crate) wg_batch: bool,
    pub(crate) wg_rows: usize,
    pub(crate) wg_tile: usize,
    pub(crate) wg_aligned: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct VaeOptions {
    pub(crate) vae_compact: bool,
    pub(crate) vae_lowmem: bool,
    pub(crate) vae_wg_up: bool,
    pub(crate) vae_wg4: bool,
    pub(crate) vae_residual_fused: bool,
    pub(crate) vae_norm_fused: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct InferenceOptions {
    pub(crate) cfg_batch: bool,
    pub(crate) half_skips: bool,
    pub(crate) half_norm: bool,
}

impl ModelOptions {
    pub(crate) fn parse(a: &Options) -> Result<Self> {
        let options = Self {
            compute: ComputeOptions {
                direct: a.has("--direct"),
                chunk: a.num("--chunk", 8192)?,
                mac_budget: a.num("--mac-budget", 1_500_000_000)?,
                tile: a.num("--tile", 64)?,
                specialized: a.has("--specialized"),
                fragments: a.has("--fragments"),
                wide: a.has("--wide"),
                packed: a.has("--packed"),
                half_linear: a.has("--half-linear"),
                batch_grid: a.has("--batch-grid"),
                narrow_gemv: a.has("--narrow-gemv"),
                gpu_pack: a.has("--gpu-pack"),
                gemm_k: a.num("--gemm-k", 32)?,
                gemm_aligned: a.has("--gemm-aligned"),
                gemm_shape: a.has("--gemm-shape"),
            },
            attention: AttentionOptions {
                attn_rows: a.num("--attn-rows", 64)?,
                flash: a.has("--flash"),
                flash_fragments: a.has("--flash-fragments"),
                fuse_qkv: (a.has("--fuse-qkv") || a.has("--direct-qkv")),
                direct_qkv: a.has("--direct-qkv"),
                half_attention: a.has("--half-attention"),
                attn_half_out: a.has("--attn-half-out"),
                attn_exp2: a.has("--attn-exp2"),
                qkv_half: a.has("--qkv-half"),
                cross80: a.has("--cross80"),
                cross_exact: a.has("--cross-exact"),
                attn_aligned: a.has("--attn-aligned"),
                attn_k: a.num("--attn-k", 0)?,
                attn_head: a.has("--attn-head"),
                attn_float: a.has("--attn-float"),
                attn_vector: a.has("--attn-vector"),
                attn_jmajor: a.has("--attn-jmajor"),
                attn_q: a.num("--attn-q", 32)?,
                qkv_head: a.has("--qkv-head"),
                qkv_shared: a.has("--qkv-shared"),
                kv: a.has("--kv-cache"),
            },
            ffn: FfnOptions {
                ff_half: a.has("--ff-half"),
                ffn_fused: a.has("--ffn-fused"),
                ffn_tile: a.num("--ffn-tile", 0)?,
                ffn_budget: a.num("--ffn-budget", a.num("--mac-budget", 1_500_000_000)?)?,
                ffn_residual: a.has("--ffn-residual"),
                proj_half_norm: a.has("--proj-half-norm"),
                half_spatial_residual: a.has("--half-spatial-residual"),
                spatial_out_fused: a.has("--spatial-out-fused"),
                proj_residual: a.has("--proj-residual"),
                proj_n: a.num("--proj-n", 64)?,
                proj_budget: a.num("--proj-budget", a.num("--mac-budget", 1_500_000_000)?)?,
                ffn_swizzle: a.num("--ffn-swizzle", 1)?,
                ffn_split: a.num("--ffn-split", 0)?,
                ffn_down_n: a.num("--ffn-down-n", 0)?,
                ffn_down_k: a.num("--ffn-down-k", 32)?,
                ffn_down_tile: a.num("--ffn-down-tile", 0)?,
                ffn_merge_fused: (a.has("--ffn-merge-fused") || a.has("--ffn-merge-ranked")),
                ffn_merge_ranked: a.has("--ffn-merge-ranked"),
            },
            conv: ConvOptions {
                winograd: a.has("--winograd"),
                wg_batch: a.has("--wg-batch"),
                wg_rows: a.num("--wg-rows", 512)?,
                wg_tile: a.num("--wg-tile", 2)?,
                wg_aligned: a.has("--wg-aligned"),
            },
            vae: VaeOptions {
                vae_compact: a.has("--vae-compact"),
                vae_lowmem: a.has("--vae-lowmem"),
                vae_wg_up: a.has("--vae-wg-up"),
                vae_wg4: a.has("--vae-wg4"),
                vae_residual_fused: a.has("--vae-residual-fused"),
                vae_norm_fused: a.has("--vae-norm-fused"),
            },
            inference: InferenceOptions {
                cfg_batch: a.has("--cfg-batch"),
                half_skips: a.has("--half-skips"),
                half_norm: a.has("--half-norm"),
            },
        };

        ensure!(
            !options.attention.attn_jmajor
                || (options.attention.attn_vector && options.attention.attn_k == 32),
            "attn-jmajor requires vector K32"
        );
        ensure!(
            !options.attention.cross_exact
                || (!options.attention.cross80
                    && !options.attention.attn_exp2
                    && options.attention.half_attention
                    && options.attention.flash_fragments),
            "cross-exact requires half attention/flash fragments without cross80 or exp2"
        );
        ensure!(
            [32, 64].contains(&options.attention.attn_q),
            "attn-q 32 or 64"
        );
        ensure!(
            !options.attention.attn_vector
                || (options.attention.attn_float
                    && options.attention.attn_head
                    && options.attention.attn_q == 32
                    && !options.attention.attn_exp2),
            "attn-vector requires attn-float/head, q32, no attn-exp2"
        );
        ensure!(
            !options.attention.attn_float || options.attention.attn_head,
            "attn-float requires attn-head"
        );
        ensure!(
            [0, 32, 64].contains(&options.attention.attn_k),
            "attn-k 0,32,64"
        );
        ensure!(
            [16, 32, 64].contains(&options.compute.gemm_k),
            "gemm-k 16,32,64"
        );
        ensure!(
            !options.ffn.ff_half
                || (!options.compute.direct
                    && options.compute.fragments
                    && options.compute.specialized
                    && options.compute.tile == 64
                    && !options.compute.wide
                    && !options.compute.packed),
            "ff-half requires specialized fragment64"
        );
        ensure!(
            [2, 4].contains(&options.conv.wg_tile)
                && !(options.conv.wg_tile == 4 && options.conv.wg_batch),
            "wg-tile 2|4, tile4 incompatible with wg-batch"
        );
        ensure!(
            [1, 2, 4].contains(&options.ffn.ffn_swizzle),
            "ffn-swizzle 1|2|4"
        );
        ensure!(
            [32, 64].contains(&options.ffn.proj_n)
                && (100000000..=16000000000).contains(&options.ffn.proj_budget),
            "projection tile/budget"
        );
        ensure!(
            [0, 1, 2, 4, 5].contains(&options.ffn.ffn_down_tile),
            "ffn-down-tile 0|1|2|4|5"
        );
        ensure!(
            options.ffn.ffn_down_tile != 5
                || (options.ffn.ffn_down_n == 0
                    && options.ffn.ffn_down_k == 32
                    && options.ffn.ffn_swizzle == 1),
            "shape-selected FFN down requires default N/K/swizzle"
        );
        ensure!(options.ffn.ffn_tile <= 9, "ffn-tile 0..9");
        ensure!(
            !options.ffn.half_spatial_residual
                || (options.ffn.proj_half_norm
                    && options.ffn.proj_residual
                    && options.ffn.ffn_residual
                    && options.ffn.ffn_fused
                    && options.ffn.ff_half
                    && options.attention.qkv_half
                    && options.attention.fuse_qkv
                    && options.attention.half_attention
                    && options.attention.attn_half_out
                    && options.attention.flash
                    && options.attention.flash_fragments
                    && options.compute.fragments
                    && options.compute.specialized
                    && options.compute.tile == 64
                    && options.attention.direct_qkv
                    && !options.compute.direct
                    && !options.compute.wide
                    && !options.compute.packed
                    && options.ffn.ffn_down_k == 32),
            "half spatial residual requires the stream/resident fused path (K32)"
        );
        ensure!(
            !options.ffn.half_spatial_residual
                || ![
                    "--ffn-reuse",
                    "--spatial-reuse",
                    "--ffn-merge-group",
                    "--ffn-merge-trials"
                ]
                .iter()
                .any(|x| a.has(x)),
            "half spatial residual incompatible with approximate FFN/spatial caching"
        );
        ensure!(
            [16, 32, 64].contains(&options.ffn.ffn_down_k),
            "ffn-down-k 16|32|64"
        );
        ensure!(
            [0, 32, 64, 16].contains(&options.ffn.ffn_split)
                && [0, 32, 64].contains(&options.ffn.ffn_down_n),
            "FFN split/down settings"
        );
        ensure!(
            (100000000..=16000000000).contains(&options.ffn.ffn_budget),
            "ffn-budget 100M..16G"
        );
        ensure!(
            options.conv.wg_rows >= 64
                && options.conv.wg_rows <= 4096
                && options.conv.wg_rows % 64 == 0,
            "wg-rows 64..4096 multiple of 64"
        );
        ensure!(
            matches!(options.compute.tile, 32 | 64)
                && options.compute.chunk >= 64
                && options.compute.chunk % 64 == 0
                && options.attention.attn_rows > 0
                && (100_000_000..=16_000_000_000).contains(&options.compute.mac_budget),
            "invalid tile/chunk"
        );
        ensure!(
            !options.attention.qkv_shared || options.attention.qkv_head,
            "qkv-shared requires qkv-head"
        );
        Ok(options)
    }
}

impl WeightOptions {
    pub(crate) fn parse(a: &Options, mode: &str, is_batch: bool) -> Result<Self> {
        let read_threads = a.num("--weight-read-threads", 1)?;
        ensure!((1..=8).contains(&read_threads), "weight-read-threads 1..8");
        ensure!(
            read_threads == 1 || a.has("--direct-weight-read"),
            "parallel weight reads require --direct-weight-read"
        );
        let prefetch_mib = a.num("--weight-prefetch-mib", 0)?;
        ensure!(prefetch_mib <= 2048, "weight-prefetch-mib 0..2048");
        ensure!(
            prefetch_mib == 0
                || (mode == "render" && a.has("--direct-weight-read") && !a.has("--keep-weights")),
            "prefetch requires render, direct reads and phase-local weight cache (no keep-weights)"
        );
        let keep_weights = a.has("--keep-weights");
        ensure!(
            !keep_weights
                || (is_batch
                    && (a.has("--resident") || a.has("--resident-mib"))
                    && a.num("--resident-mib", 16384)? > 0),
            "--keep-weights requires render-batch with nonzero resident budget"
        );
        Ok(Self {
            direct: a.has("--direct-weight-read"),
            read_threads,
            prefetch_mib,
            resident: (a.has("--resident") || a.has("--resident-mib")),
            resident_limit: (a.num("--resident-mib", 16384)? as u64)
                .checked_mul(1048576)
                .context("resident limit overflow")?,
            keep_weights,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Options {
        Options::parse(&s.split_whitespace().map(str::to_owned).collect::<Vec<_>>()).unwrap()
    }
    #[test]
    fn presets_validate_without_gpu() {
        let mut a=args("--preset stream --ffn-tile 3 --ffn-down-tile 5 --attn-jmajor --cross-exact --direct-weight-read --weight-read-threads 4 --weight-prefetch-mib 256");
        a.apply_preset("render").unwrap();
        let m = ModelOptions::parse(&a).unwrap();
        assert_eq!(m.ffn.ffn_tile, 3);
        assert!(m.attention.attn_jmajor);
        assert_eq!(m.conv.wg_rows, 2048);
        let w = WeightOptions::parse(&a, "render", false).unwrap();
        assert_eq!(w.resident_limit, 0);
        assert_eq!(w.read_threads, 4);
        assert_eq!(w.prefetch_mib, 256);
    }
    #[test]
    fn reject_incompatible_kernel_and_weight_options() {
        assert!(ModelOptions::parse(&args("--ffn-down-tile 5 --ffn-down-k 16")).is_err());
        assert!(ModelOptions::parse(&args("--attn-jmajor")).is_err());
        assert!(WeightOptions::parse(&args("--weight-read-threads 4"), "render", false).is_err());
        assert!(WeightOptions::parse(&args("--keep-weights --resident"), "render", false).is_err());
    }
}
