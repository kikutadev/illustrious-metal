//! One pass over CLI option tokens. Values are never interpreted as switches.
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;

const VALUES: &[&str] = &[
    "--ancestral-noise",
    "--arena-mib",
    "--attn-k",
    "--attn-q",
    "--attn-rows",
    "--batch-commands",
    "--batch-mib",
    "--cfg",
    "--cfg-end",
    "--cfg-skip",
    "--chunk",
    "--conditioning",
    "--conditioning-negative",
    "--conditioning-size",
    "--context",
    "--control-overlay",
    "--context-negative",
    "--deep-cache",
    "--ffn-budget",
    "--ffn-down-k",
    "--ffn-down-n",
    "--ffn-down-tile",
    "--ffn-merge-group",
    "--ffn-merge-steps",
    "--ffn-merge-trials",
    "--ffn-reuse",
    "--ffn-split",
    "--ffn-swizzle",
    "--ffn-tile",
    "--gemm-k",
    "--init-image",
    "--init-latent",
    "--initial-noise",
    "--latent-checkpoint-every",
    "--kv-contexts",
    "--mac-budget",
    "--mask",
    "--lora",
    "--lora-scale",
    "--lora-clip-scale",
    "--negative",
    "--pooled",
    "--pooled-negative",
    "--preset",
    "--proj-budget",
    "--proj-n",
    "--prompt",
    "--queue-depth",
    "--region",
    "--repeat",
    "--resident-mib",
    "--sampler",
    "--schedule",
    "--scheduler",
    "--seed",
    "--spatial-reuse",
    "--spatial-threshold",
    "--steps",
    "--stop-after",
    "--strength",
    "--tile",
    "--timestep",
    "--tokenizer",
    "--weight-prefetch-mib",
    "--weight-read-threads",
    "--wg-rows",
    "--wg-tile",
];
const SWITCHES: &[&str] = &[
    "--attn-aligned",
    "--attn-exp2",
    "--attn-float",
    "--attn-half-out",
    "--attn-head",
    "--attn-jmajor",
    "--attn-vector",
    "--batch-grid",
    "--cfg-batch",
    "--cross-exact",
    "--cross80",
    "--dependency-barriers",
    "--direct",
    "--direct-qkv",
    "--direct-weight-read",
    "--fast-math",
    "--ff-half",
    "--ffn-fused",
    "--ffn-merge-fused",
    "--ffn-merge-ranked",
    "--ffn-residual",
    "--flash",
    "--flash-fragments",
    "--fragments",
    "--fuse-qkv",
    "--gemm-aligned",
    "--gemm-shape",
    "--gpu-pack",
    "--gpu-sampler",
    "--gpu-timing",
    "--half-attention",
    "--half-linear",
    "--half-norm",
    "--half-skips",
    "--half-spatial-residual",
    "--keep-weights",
    "--latent-only",
    "--kernel-timing",
    "--kv-cache",
    "--narrow-gemv",
    "--packed",
    "--proj-half-norm",
    "--proj-residual",
    "--qkv-half",
    "--qkv-head",
    "--qkv-shared",
    "--resident",
    "--reuse-text",
    "--scratch-reuse",
    "--shared-encoder",
    "--spatial-out-fused",
    "--specialized",
    "--vae-compact",
    "--vae-lowmem",
    "--vae-norm-fused",
    "--vae-residual-fused",
    "--vae-wg-up",
    "--vae-wg4",
    "--wg-aligned",
    "--wg-batch",
    "--wide",
    "--winograd",
];
const STREAM: &str = "--flash --attn-rows 512 --mac-budget 3000000000 --batch-commands 4 --specialized --kv-cache --fragments --flash-fragments --queue-depth 12 --cfg-batch --scratch-reuse --half-linear --direct-qkv --batch-grid --arena-mib 128 --half-norm --half-attention --gpu-pack --vae-compact --vae-lowmem --winograd --wg-rows 2048 --half-skips --ff-half --gemm-aligned --gemm-shape --qkv-half --attn-half-out --ffn-fused --attn-head --attn-k 32 --attn-float --attn-vector --shared-encoder --ffn-budget 12000000000 --ffn-residual --proj-budget 12000000000 --proj-half-norm --proj-residual --qkv-head";

#[derive(Clone, Debug, Default)]
pub(crate) struct Options {
    entries: HashMap<String, Option<String>>,
    pub(crate) loras: Vec<(String, Option<f32>, Option<f32>)>,
}
impl Options {
    pub(crate) fn parse(tokens: &[String]) -> Result<Self> {
        let mut out = Self::default();
        let mut i = 0;
        while i < tokens.len() {
            let token = &tokens[i];
            let (key, inline) = token
                .split_once('=')
                .map_or((token.as_str(), None), |(k, v)| (k, Some(v)));
            ensure!(
                matches!(key, "--lora" | "--lora-scale" | "--lora-clip-scale")
                    || !out.entries.contains_key(key),
                "duplicate option {key}"
            );
            let value = if VALUES.contains(&key) {
                let v = if let Some(v) = inline {
                    v.to_owned()
                } else {
                    i += 1;
                    let v = tokens
                        .get(i)
                        .with_context(|| format!("missing value for {key}"))?;
                    ensure!(
                        !v.starts_with("--"),
                        "missing value for {key}; use {key}=VALUE for a value beginning with --"
                    );
                    v.clone()
                };
                Some(v)
            } else {
                ensure!(SWITCHES.contains(&key), "unknown option {key}");
                ensure!(inline.is_none(), "{key} is a switch, not a value option");
                None
            };
            match key {
                "--lora" => {
                    let path = value.unwrap();
                    ensure!(!path.is_empty(), "empty LoRA path");
                    out.loras.push((path, None, None));
                }
                "--lora-scale" | "--lora-clip-scale" => {
                    let (_, model, clip) = out
                        .loras
                        .last_mut()
                        .context("LoRA scale requires a preceding --lora")?;
                    let scale = if key == "--lora-scale" { model } else { clip };
                    ensure!(scale.is_none(), "duplicate LoRA scale");
                    let v: f32 = value.unwrap().parse()?;
                    ensure!(v.is_finite(), "nonfinite LoRA scale");
                    *scale = Some(v);
                }
                _ => {
                    out.entries.insert(key.to_owned(), value);
                }
            }
            i += 1;
        }
        Ok(out)
    }
    pub(crate) fn only(&self, allowed: &[&str]) -> bool {
        self.entries
            .keys()
            .all(|key| allowed.contains(&key.as_str()))
    }
    pub(crate) fn has(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }
    pub(crate) fn get(&self, key: &str) -> Option<&str> {
        self.entries.get(key).and_then(|v| v.as_deref())
    }
    pub(crate) fn required(&self, key: &str) -> Result<&str> {
        self.get(key).with_context(|| format!("missing {key}"))
    }
    pub(crate) fn num(&self, key: &str, default: usize) -> Result<usize> {
        self.get(key)
            .map(|v| {
                v.parse()
                    .with_context(|| format!("invalid integer for {key}: {v}"))
            })
            .transpose()
            .map(|v| v.unwrap_or(default))
    }
    pub(crate) fn apply_preset(&mut self, mode: &str) -> Result<()> {
        let Some(name) = self.entries.remove("--preset").flatten() else {
            return Ok(());
        };
        ensure!(mode == "render", "preset is for render");
        ensure!(
            name == "stream" || name == "resident",
            "preset stream|resident"
        );
        let tokens: Vec<_> = STREAM
            .split_whitespace()
            .map(str::to_owned)
            .chain([
                "--resident-mib".to_owned(),
                if name == "resident" {
                    "8192".into()
                } else {
                    "0".into()
                },
            ])
            .collect();
        for (k, v) in Self::parse(&tokens)?.entries {
            self.entries.entry(k).or_insert(v);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(s: &[&str]) -> Result<Options> {
        Options::parse(&s.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }
    #[test]
    fn strict_options_do_not_treat_values_as_switches() {
        let o = parse(&["--prompt=--seed", "--cfg", "6"]).unwrap();
        assert_eq!(o.get("--prompt"), Some("--seed"));
        assert!(!o.has("--seed"));
        for args in [
            vec!["--unknown"],
            vec!["--seed"],
            vec!["--seed", "--cfg", "6"],
            vec!["--cfg", "6", "--cfg", "7"],
            vec!["--flash=yes"],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }
    #[test]
    fn independent_lora_scales_are_ordered_and_validated() {
        let o = parse(&[
            "--lora",
            "a",
            "--lora-scale",
            "0.5",
            "--lora-clip-scale",
            "0",
            "--lora",
            "b",
            "--lora-clip-scale",
            "-0.25",
        ])
        .unwrap();
        assert_eq!(
            o.loras,
            vec![
                ("a".into(), Some(0.5), Some(0.)),
                ("b".into(), None, Some(-0.25))
            ]
        );
        for args in [
            vec!["--lora-clip-scale", "0.5"],
            vec!["--lora", "a", "--lora-clip-scale", "NaN"],
            vec![
                "--lora",
                "a",
                "--lora-clip-scale",
                "0",
                "--lora-clip-scale",
                "1",
            ],
        ] {
            assert!(parse(&args).is_err(), "{args:?}");
        }
    }
    #[test]
    fn preset_does_not_override_explicit_values() {
        let mut o = parse(&["--preset", "stream", "--wg-rows", "1024", "--steps", "12"]).unwrap();
        o.apply_preset("render").unwrap();
        assert_eq!(o.num("--wg-rows", 0).unwrap(), 1024);
        assert_eq!(o.num("--resident-mib", 1).unwrap(), 0);
        assert_eq!(o.num("--steps", 0).unwrap(), 12);
        assert!(
            o.has("--attn-vector")
                && o.has("--qkv-head")
                && o.has("--ffn-residual")
                && o.has("--proj-residual")
        );
        assert_eq!(o.num("--ffn-budget", 0).unwrap(), 12000000000);
        assert!(!o.has("--ffn-reuse") && !o.has("--spatial-reuse") && !o.has("--sampler"));
    }
}
