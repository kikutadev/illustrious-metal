//! Fully parsed per-image request. Rendering does not inspect command-line strings.
use crate::args::Options;
use crate::config::ModelOptions;
use crate::editing::Region;
use crate::sampling::{load_schedule, Sampler, Scheduler};
use anyhow::{ensure, Context, Result};
use std::fs;
// Batch jobs share the checkpoint and all runtime flags. The per-image
// profile, dimensions and prefix are explicit; a job seed overrides a common seed.
#[derive(Clone, Debug)]
pub(crate) struct RenderJob {
    pub profile: String,
    pub width: usize,
    pub height: usize,
    pub prefix: String,
    pub seed: Option<u64>,
    pub initial_noise: Option<String>,
}
impl RenderJob {
    pub(crate) fn single(a: &[String]) -> Result<Self> {
        ensure!(
            a.len() >= 7,
            "render CHECKPOINT PROFILE WIDTH HEIGHT OUTPUT_PREFIX"
        );
        Ok(Self {
            profile: a[3].clone(),
            width: a[4].parse()?,
            height: a[5].parse()?,
            prefix: a[6].clone(),
            seed: None,
            initial_noise: None,
        })
    }
}
pub(crate) fn parse_render_jobs(source: &str) -> Result<Vec<RenderJob>> {
    let value: serde_json::Value = serde_json::from_str(source)?;
    let entries = value
        .as_array()
        .context("batch jobs must be a JSON array")?;
    ensure!((1..=100).contains(&entries.len()), "batch jobs 1..100");
    let mut seen = std::collections::HashSet::new();
    entries
        .iter()
        .map(|entry| {
            let obj = entry.as_object().context("batch job must be an object")?;
            ensure!(
                obj.keys().all(|k| [
                    "profile",
                    "width",
                    "height",
                    "prefix",
                    "seed",
                    "initial_noise"
                ]
                .contains(&k.as_str())),
                "unknown batch job field"
            );
            let string = |key: &str| -> Result<String> {
                let v = obj
                    .get(key)
                    .and_then(|v| v.as_str())
                    .with_context(|| format!("batch job {key}"))?;
                ensure!(
                    !v.is_empty() && !v.starts_with("--"),
                    "invalid batch job {key}"
                );
                Ok(v.to_owned())
            };
            let dimension = |key: &str| -> Result<usize> {
                let v = obj
                    .get(key)
                    .and_then(|v| v.as_u64())
                    .with_context(|| format!("batch job {key}"))?;
                ensure!(
                    (256..=2048).contains(&v) && v % 32 == 0,
                    "batch job dimensions"
                );
                Ok(v as usize)
            };
            let prefix = string("prefix")?;
            ensure!(seen.insert(prefix.clone()), "duplicate batch prefix");
            Ok(RenderJob {
                profile: string("profile")?,
                width: dimension("width")?,
                height: dimension("height")?,
                prefix,
                seed: obj
                    .get("seed")
                    .map(|v| v.as_u64().context("batch seed must be u64"))
                    .transpose()?,
                initial_noise: obj
                    .get("initial_noise")
                    .map(|_| string("initial_noise"))
                    .transpose()?,
            })
        })
        .collect()
}

pub(crate) fn validate_dimensions(w: usize, h: usize) -> Result<()> {
    ensure!(
        w % 32 == 0 && h % 32 == 0 && (256..=2048).contains(&w) && (256..=2048).contains(&h),
        "image dimensions 256..2048, multiples of 32"
    );
    Ok(())
}
pub(crate) fn validate_sampling(steps: usize, cfg: f32, cfg_end: f32) -> Result<()> {
    ensure!((2..=100).contains(&steps), "steps 2..100");
    ensure!(
        cfg.is_finite()
            && cfg_end.is_finite()
            && (1. ..=30.).contains(&cfg)
            && (1. ..=30.).contains(&cfg_end),
        "CFG 1..30"
    );
    Ok(())
}
pub(crate) struct RenderRequest {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) region: Option<Region>,
    pub(crate) steps: usize,
    pub(crate) seed: u64,
    pub(crate) cfg: f32,
    pub(crate) cfg_end: f32,
    pub(crate) prompt: String,
    pub(crate) negative: String,
    pub(crate) tokenizer: String,
    pub(crate) sampler: Sampler,
    pub(crate) scheduler: Scheduler,
    pub(crate) schedule_path: Option<String>,
    pub(crate) sigmas: Vec<f32>,
    pub(crate) times: Vec<f32>,
    pub(crate) init: Option<String>,
    pub(crate) mask_path: Option<String>,
    pub(crate) strength: f32,
    pub(crate) init_latent: Option<String>,
    pub(crate) cache_interval: usize,
    pub(crate) cfg_skip: Vec<usize>,
    pub(crate) spatial_steps: Vec<usize>,
    pub(crate) ffn_steps: Vec<usize>,
    pub(crate) merge_group: usize,
    pub(crate) merge_steps: Vec<usize>,
    pub(crate) spatial_threshold: f32,
    pub(crate) initial_noise: Option<String>,
    pub(crate) ancestral_noise: Option<String>,
    pub(crate) gpu_sampling: bool,
    pub(crate) checkpoint_every: usize,
    pub(crate) latent_only: bool,
    pub(crate) conditioning: Option<crate::text::EncodedConditions>,
    pub(crate) conditioning_size: Option<[usize; 6]>,
}

impl RenderRequest {
    pub(crate) fn parse(
        job: &RenderJob,
        a: &Options,
        options: &ModelOptions,
        fast_math: bool,
    ) -> Result<Self> {
        let profile: serde_json::Value = serde_json::from_slice(&fs::read(&job.profile)?)?;
        Self::from_profile(job, a, options, fast_math, &profile)
    }
    fn from_profile(
        job: &RenderJob,
        a: &Options,
        options: &ModelOptions,
        fast_math: bool,
        profile: &serde_json::Value,
    ) -> Result<Self> {
        let (w, h) = (job.width, job.height);
        let region = a
            .get("--region")
            .map(|v| Region::parse(v, w, h))
            .transpose()?;
        let steps = a.num("--steps", profile["steps"].as_u64().unwrap_or(15) as usize)?;
        let seed = job
            .seed
            .or(a.get("--seed").map(str::parse).transpose()?)
            .unwrap_or(profile["seed"].as_u64().unwrap_or(0));
        let cfg: f32 = a
            .get("--cfg")
            .map(str::parse)
            .transpose()?
            .unwrap_or(profile["cfg"].as_f64().unwrap_or(6.) as f32);
        let cfg_end = a
            .get("--cfg-end")
            .map(str::parse)
            .transpose()?
            .unwrap_or(cfg);
        let prompt = a
            .get("--prompt")
            .or_else(|| profile["prompt"].as_str())
            .context("prompt")?;
        let negative = a
            .get("--negative")
            .or_else(|| profile["negative_prompt"].as_str())
            .unwrap_or("");
        let tokenizer = a.required("--tokenizer")?;
        let sampler = Sampler::parse(a.get("--sampler").unwrap_or("euler_ancestral"))?;
        let scheduler = Scheduler::parse(a.get("--scheduler").unwrap_or("normal"))?;
        let schedule_path = a.get("--schedule");
        let init = a.get("--init-image");
        let mask_path = a.get("--mask");
        let init_latent = a.get("--init-latent");
        let strength = a
            .get("--strength")
            .map(str::parse)
            .transpose()?
            .unwrap_or(0.55);
        ensure!(
            init.is_some() || init_latent.is_some() || a.get("--strength").is_none(),
            "strength requires init-image or init-latent"
        );
        let list = |key: &str| -> Result<Vec<usize>> {
            a.get(key)
                .map(|v| {
                    v.split(',')
                        .map(str::parse::<usize>)
                        .collect::<std::result::Result<Vec<_>, _>>()
                })
                .transpose()
                .map(|v| v.unwrap_or_default())
                .map_err(Into::into)
        };
        let cache_interval = a.num("--deep-cache", 1)?;
        let cfg_skip = list("--cfg-skip")?;
        let spatial_steps = list("--spatial-reuse")?;
        let ffn_steps = list("--ffn-reuse")?;
        let merge_group = a.num("--ffn-merge-group", 0)?;
        let merge_steps = list("--ffn-merge-steps")?;
        let spatial_threshold = a
            .get("--spatial-threshold")
            .map(str::parse)
            .transpose()?
            .unwrap_or(0.);
        let gpu_sampling = a.has("--gpu-sampler");
        let checkpoint_every = a.num("--latent-checkpoint-every", 1)?;
        let conditioning = match (a.get("--conditioning"), a.get("--conditioning-negative")) {
            (Some(pos), Some(neg)) => Some(crate::text::EncodedConditions::from_files(pos, neg)?),
            (None, None) => None,
            _ => anyhow::bail!("both conditioning files are required"),
        };
        ensure!(
            conditioning.is_none()
                || a.loras
                    .iter()
                    .all(|(_, m, c)| c.unwrap_or(m.unwrap_or(1.)) == 0.),
            "external conditioning requires zero native CLIP LoRA strength"
        );
        let conditioning_size = a
            .get("--conditioning-size")
            .map(|s| -> Result<[usize; 6]> {
                let values = s
                    .split(',')
                    .map(str::parse::<usize>)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let sizes: [usize; 6] = values
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("conditioning-size needs six values"))?;
                ensure!(
                    sizes.iter().all(|&v| v <= 16384) && [0, 1, 4, 5].iter().all(|&i| sizes[i] > 0),
                    "invalid SDXL conditioning size"
                );
                Ok(sizes)
            })
            .transpose()?;
        ensure!(
            conditioning_size.is_none() || conditioning.is_some(),
            "conditioning-size requires external conditioning"
        );
        Self {
            width: w,
            height: h,
            steps,
            initial_noise: job
                .initial_noise
                .clone()
                .or_else(|| a.get("--initial-noise").map(str::to_owned)),
            ancestral_noise: a.get("--ancestral-noise").map(str::to_owned),
            region,
            seed,
            cfg,
            cfg_end,
            prompt: prompt.to_owned(),
            negative: negative.to_owned(),
            tokenizer: tokenizer.to_owned(),
            sampler,
            scheduler,
            schedule_path: schedule_path.map(str::to_owned),
            sigmas: vec![],
            times: vec![],
            init: init.map(str::to_owned),
            mask_path: mask_path.map(str::to_owned),
            strength,
            init_latent: init_latent.map(str::to_owned),
            cache_interval,
            cfg_skip,
            spatial_steps,
            ffn_steps,
            merge_group,
            merge_steps,
            spatial_threshold,
            gpu_sampling,
            checkpoint_every,
            latent_only: a.has("--latent-only"),
            conditioning,
            conditioning_size,
        }
        .validate(options, fast_math)
    }

    pub(crate) fn validate(mut self, options: &ModelOptions, fast_math: bool) -> Result<Self> {
        validate_dimensions(self.width, self.height)?;
        validate_sampling(self.steps, self.cfg, self.cfg_end)?;
        ensure!(!self.tokenizer.is_empty(), "tokenizer directory required");
        let (cfg, cfg_end) = (self.cfg, self.cfg_end);
        let init = &self.init;
        let editing = init.is_some() || self.init_latent.is_some();
        ensure!(
            self.conditioning.is_none()
                || (self.region.is_none()
                    && self.cache_interval == 1
                    && self.cfg_skip.is_empty()
                    && self.spatial_steps.is_empty()
                    && self.ffn_steps.is_empty()
                    && self.merge_steps.is_empty()),
            "external conditioning does not support experimental reuse or crop regions"
        );
        ensure!(
            !self.latent_only || (self.mask_path.is_none() && self.region.is_none()),
            "latent-only does not support pixel compositing or crop regions"
        );
        ensure!(
            self.mask_path.is_none() || init.is_some(),
            "mask requires init-image"
        );
        ensure!(
            self.init_latent.is_none()
                || init.is_some()
                || (self.schedule_path.is_some() && self.strength == 1.),
            "latent-only edit requires explicit schedule and strength 1"
        );
        ensure!(
            self.strength.is_finite() && self.strength > 0. && self.strength <= 1.,
            "strength (0,1]"
        );
        if let Some(r) = self.region {
            ensure!(
                init.is_some() && self.mask_path.is_some(),
                "region requires init image and full canvas mask"
            );
            r.validate(self.width, self.height)?;
            ensure!(
                self.init_latent.is_none() || (r.x % 8 == 0 && r.y % 8 == 0),
                "init latent region origin must align to 8 pixels"
            );
        }
        ensure!(
            self.sampler == Sampler::EulerAncestral || self.ancestral_noise.is_none(),
            "deterministic sampler does not use ancestral noise"
        );
        let (mut sigmas, mut times) = if let Some(path) = &self.schedule_path {
            load_schedule(path, self.steps)?
        } else {
            self.scheduler.schedule(self.steps)
        };
        let steps = if editing {
            ((self.steps as f32 * self.strength).floor() as usize).clamp(1, self.steps)
        } else {
            self.steps
        };
        sigmas.drain(..self.steps - steps);
        times.drain(..self.steps - steps);
        let cache_interval = self.cache_interval;
        let cfg_skip = &self.cfg_skip;
        let spatial_steps = &self.spatial_steps;
        let ffn_steps = &self.ffn_steps;
        let merge_group = self.merge_group;
        let merge_steps = &self.merge_steps;
        let spatial_threshold = self.spatial_threshold;
        ensure!(
            (1..=4).contains(&cache_interval),
            "deep-cache interval 1..4"
        );
        ensure!(
            cache_interval == 1 || (options.inference.cfg_batch && cfg == cfg_end && cfg != 1.),
            "deep-cache requires fixed non-unit CFG batch"
        );
        // Explicit 1-based steps to reuse the last exact CFG difference.
        // Never skip first/last or two consecutive steps.
        ensure!(
            cfg_skip.is_empty()
                || (options.inference.cfg_batch
                    && cfg == cfg_end
                    && cfg > 1.
                    && cache_interval == 1
                    && !editing),
            "cfg-skip needs fixed CFG batch, txt2img, no deep cache"
        );
        ensure!(
            cfg_skip.iter().all(|&i| i > 1 && i < steps)
                && cfg_skip.windows(2).all(|w| w[1] > w[0].saturating_add(1)),
            "cfg-skip sorted nonadjacent interior steps"
        );
        ensure!(
            spatial_steps.is_empty()
                || (options.inference.cfg_batch
                    && cfg == cfg_end
                    && cfg > 1.
                    && cache_interval == 1
                    && cfg_skip.is_empty()
                    && !editing),
            "spatial reuse requires fixed CFG batch, txt2img, no other caches"
        );
        ensure!(
            spatial_steps.iter().all(|&i| i > 1 && i < steps)
                && spatial_steps
                    .windows(2)
                    .all(|w| w[1] > w[0].saturating_add(1)),
            "spatial reuse sorted nonadjacent interior steps"
        );
        ensure!(
            ffn_steps.is_empty()
                || (options.inference.cfg_batch
                    && cfg == cfg_end
                    && cfg > 1.
                    && cache_interval == 1
                    && cfg_skip.is_empty()
                    && spatial_steps.is_empty()
                    && !editing
                    && options.ffn.ffn_down_k == 32),
            "FFN reuse requires fixed CFG batch, txt2img, K32, no other approximation caches"
        );
        ensure!(
            ffn_steps.iter().all(|&i| i > 1 && i < steps)
                && ffn_steps.windows(2).all(|w| w[1] > w[0].saturating_add(1)),
            "FFN reuse sorted nonadjacent interior steps"
        );
        ensure!(
            [0, 4, 8].contains(&merge_group) && (merge_group == 0) == merge_steps.is_empty(),
            "merge group 4|8 and explicit merge steps"
        );
        ensure!(
            merge_steps.iter().all(|&i| i >= 1 && i <= steps)
                && merge_steps.windows(2).all(|w| w[1] > w[0]),
            "sorted merge steps"
        );
        ensure!(
            merge_group == 0
                || (options.ffn.ff_half
                    && options.ffn.ffn_fused
                    && options.inference.cfg_batch
                    && !editing
                    && cache_interval == 1
                    && spatial_steps.is_empty()
                    && ffn_steps.is_empty()
                    && cfg_skip.is_empty()),
            "merge requires fused half FFN, CFG batch and txt2img without other caches"
        );
        ensure!(
            spatial_threshold.is_finite()
                && (0. ..=1.).contains(&spatial_threshold)
                && (spatial_threshold == 0. || !spatial_steps.is_empty()),
            "spatial threshold 0..1 requires spatial-reuse"
        );
        ensure!(
            self.checkpoint_every <= 1000,
            "latent-checkpoint-every 0..1000"
        );
        ensure!(
            !self.gpu_sampling || (!editing && cfg_skip.is_empty() && !fast_math),
            "gpu-sampler requires txt2img, no CFG skip and no fast-math"
        );
        self.sigmas = sigmas;
        self.times = times;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(extra: &[&str]) -> Result<RenderRequest> {
        let tokens: Vec<_> = ["--tokenizer", "tok"]
            .into_iter()
            .chain(extra.iter().copied())
            .map(str::to_owned)
            .collect();
        let a = Options::parse(&tokens)?;
        let options = ModelOptions::parse(&a)?;
        let job = RenderJob {
            profile: "profile".into(),
            width: 1024,
            height: 1536,
            prefix: "out".into(),
            seed: None,
            initial_noise: None,
        };
        RenderRequest::from_profile(
            &job,
            &a,
            &options,
            false,
            &serde_json::json!({"prompt":"portrait","seed":7,"cfg":6,"steps":10}),
        )
    }
    #[test]
    fn cli_and_library_build_the_same_schedule() -> Result<()> {
        use crate::{Edit, Generation};
        let mut req = Generation::new("portrait", "tok", 1024, 1536);
        req.steps = 10;
        req.cfg = 6.;
        req.seed = 7;
        req.sampler = Sampler::Dpmpp2m;
        req.scheduler = Scheduler::Karras;
        let mut edit = Edit::new("a.png", 0.4);
        edit.mask = Some("mask.png".into());
        edit.region = Some([0, 32, 256, 256]);
        req.edit = Some(edit);
        let opts = ModelOptions::parse(&Options::default())?;
        let lib = req.request(&opts, false)?;
        let cli = parse(&[
            "--steps",
            "10",
            "--cfg",
            "6",
            "--seed",
            "7",
            "--sampler",
            "dpmpp_2m",
            "--scheduler",
            "karras",
            "--init-image",
            "a.png",
            "--mask",
            "mask.png",
            "--strength",
            "0.4",
            "--region",
            "0,32,256,256",
        ])?;
        assert_eq!(lib.sigmas, cli.sigmas);
        assert_eq!(lib.times, cli.times);
        assert_eq!(lib.times.len(), 4);
        assert_eq!(
            lib.region.map(|r| [r.x, r.y, r.w, r.h]),
            cli.region.map(|r| [r.x, r.y, r.w, r.h])
        );
        assert_eq!(lib.init, cli.init);
        assert_eq!(lib.mask_path, cli.mask_path);
        Ok(())
    }
    #[test]
    fn batch_jobs_are_validated() {
        let src = r#"[{"profile":"p.json","width":1024,"height":1536,"prefix":"out/a","seed":7,"initial_noise":"noise.f32"}]"#;
        let jobs = parse_render_jobs(src).unwrap();
        assert_eq!(jobs[0].seed, Some(7));
        assert_eq!(jobs[0].initial_noise.as_deref(), Some("noise.f32"));
        assert!(parse_render_jobs(&src.replace("1536", "1537")).is_err());
        assert!(parse_render_jobs(&format!(
            "[{},{}]",
            &src[1..src.len() - 1],
            &src[1..src.len() - 1]
        ))
        .is_err());
        assert!(parse_render_jobs("[]").is_err());
        let a = Options::parse(&["--tokenizer", "tok", "--seed", "9"].map(str::to_owned)).unwrap();
        let r = RenderRequest::from_profile(
            &jobs[0],
            &a,
            &ModelOptions::parse(&a).unwrap(),
            false,
            &serde_json::json!({"prompt":"portrait"}),
        )
        .unwrap();
        assert_eq!(r.seed, 7);
    }
    #[test]
    fn validates_defaults_and_explicit_sampling() {
        let r = parse(&[
            "--steps",
            "4",
            "--sampler",
            "euler",
            "--scheduler",
            "trailing",
            "--cfg",
            "1",
            "--seed",
            "9",
            "--prompt",
            "silver hair",
        ])
        .unwrap();
        assert_eq!((r.width, r.height, r.steps, r.seed), (1024, 1536, 4, 9));
        assert_eq!(r.sampler, Sampler::Euler);
        assert_eq!(r.scheduler, Scheduler::Trailing);
        assert_eq!(r.times, [999., 749., 499., 249.]);
        assert_eq!(r.sigmas.len(), 5);
        assert_eq!(r.prompt, "silver hair");
        assert_eq!(r.cfg_end, 1.);
    }
    #[test]
    fn external_conditioning_rejects_missing_pair_and_orphan_sizes() {
        assert!(parse(&["--conditioning", "p.f32"]).is_err());
        assert!(parse(&["--conditioning-negative", "n.f32"]).is_err());
        assert!(parse(&["--conditioning-size", "768,768,0,0,768,768"]).is_err());
    }
    #[test]
    fn latent_only_rejects_pixel_compositing() {
        assert!(parse(&["--latent-only"]).unwrap().latent_only);
        assert!(parse(&[
            "--latent-only",
            "--init-image",
            "a.png",
            "--mask",
            "mask.png"
        ])
        .is_err());
        assert!(!parse(&[]).unwrap().latent_only);
    }
    #[test]
    fn rejects_invalid_requests_without_model() {
        for extra in [
            vec!["--sampler", "bogus"],
            vec!["--scheduler", "bogus"],
            vec!["--cfg", "NaN"],
            vec!["--steps", "1"],
            vec!["--mask", "mask.png"],
            vec!["--strength", "0.5"],
            vec!["--init-latent", "latent.f32"],
            vec!["--gpu-sampler", "--init-image", "a.png"],
            vec!["--region", "0,0,256,256"],
            vec!["--seed"],
            vec!["--ffn-tile", "12"],
        ] {
            assert!(parse(&extra).is_err(), "{extra:?}");
        }
        let r = parse(&[
            "--init-image",
            "a.png",
            "--mask",
            "mask.png",
            "--region",
            "0,0,256,256",
            "--strength",
            "0.1",
        ])
        .unwrap();
        assert_eq!(r.steps, 10);
        assert_eq!(r.times.len(), 1);
        assert_eq!(r.sigmas.len(), 2);
        assert_eq!(r.region.unwrap().w, 256);
    }
}
