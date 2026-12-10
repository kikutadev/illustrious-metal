//! Reusable, single-threaded Metal session. The checkpoint mapping outlives its sessions.
use crate::{
    args::Options,
    config::{ModelOptions, WeightOptions},
    gpu::{Gpu, GpuConfig},
    model::Model,
    render::{self, Image, RenderEvent},
    request::RenderRequest,
    sampling::{Sampler, Scheduler},
    text::ConditionCache,
    weights::WeightStore,
};
use anyhow::{ensure, Result};
use memmap2::Mmap;
use safetensors::SafeTensors;
use std::{fs, rc::Rc, time::Instant};

/// A read-only safetensors checkpoint. Do not modify or truncate its backing file
/// while a checkpoint or session exists.
pub struct Checkpoint {
    path: String,
    file: fs::File,
    mapping: Mmap,
}
impl Checkpoint {
    /// Open a memory-mapped FP16 checkpoint.
    ///
    /// # Safety
    /// The backing file must not be modified or truncated for the lifetime of this
    /// checkpoint and every borrowing session, including by other processes.
    pub unsafe fn open(path: &str) -> Result<Self> {
        let file = fs::File::open(path)?;
        let mapping = unsafe { Mmap::map(&file)? };
        SafeTensors::deserialize(&mapping)?;
        Ok(Self {
            path: path.to_owned(),
            file,
            mapping,
        })
    }
    pub(crate) fn path(&self) -> &str {
        &self.path
    }
}

/// The measured streaming or resident weight policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    Stream,
    Resident,
}

/// Session configuration; the library does not expose kernel implementation internals.
#[derive(Clone, Debug)]
pub struct SessionConfig {
    pub(crate) model: ModelOptions,
    pub(crate) weights: WeightOptions,
    pub(crate) gpu: GpuConfig,
    pub(crate) reuse_text: bool,
    loras: Vec<(String, f32, f32)>,
}
impl SessionConfig {
    pub fn new(preset: Preset) -> Result<Self> {
        let mut opts = Options::parse(
            &[
                "--preset",
                match preset {
                    Preset::Stream => "stream",
                    Preset::Resident => "resident",
                },
            ]
            .map(str::to_owned),
        )?;
        opts.apply_preset("render")?;
        Self::parse(&opts, "render", true)
    }
    /// Retain weights across requests. Only valid with a nonzero resident budget.
    pub fn retain_weights(mut self, enabled: bool) -> Result<Self> {
        ensure!(
            !enabled
                || (self.weights.resident
                    && self.weights.resident_limit > 0
                    && self.weights.prefetch_mib == 0),
            "retained weights require resident policy without prefetch"
        );
        self.weights.keep_weights = enabled;
        Ok(self)
    }
    /// Attach an adapter for every generation in this session, in insertion order.
    pub fn with_lora(self, path: impl Into<String>, scale: f32) -> Result<Self> {
        self.with_lora_strengths(path, scale, scale)
    }
    /// Attach an adapter with independent U-Net and CLIP strengths.
    pub fn with_lora_strengths(
        mut self,
        path: impl Into<String>,
        model: f32,
        clip: f32,
    ) -> Result<Self> {
        let path = path.into();
        ensure!(
            !path.is_empty() && model.is_finite() && clip.is_finite(),
            "invalid LoRA specification"
        );
        self.loras.push((path, model, clip));
        Ok(self)
    }
    pub fn reuse_text(mut self, enabled: bool) -> Self {
        self.reuse_text = enabled;
        self
    }
    /// Use direct reads and up to eight worker threads. A nonzero prefetch budget
    /// is incompatible with retaining weights across requests.
    pub fn direct_reads(mut self, threads: usize, prefetch_mib: usize) -> Result<Self> {
        ensure!(
            (1..=8).contains(&threads) && prefetch_mib <= 2048,
            "invalid read configuration"
        );
        ensure!(
            prefetch_mib == 0 || !self.weights.keep_weights,
            "prefetch incompatible with retained weights"
        );
        self.weights.direct = true;
        self.weights.read_threads = threads;
        self.weights.prefetch_mib = prefetch_mib;
        Ok(self)
    }
    pub(crate) fn parse(args: &Options, mode: &str, is_batch: bool) -> Result<Self> {
        let model = ModelOptions::parse(args)?;
        let weights = WeightOptions::parse(args, mode, is_batch)?;
        let depth = args.num("--queue-depth", 1)?;
        ensure!((1..=32).contains(&depth), "queue depth 1..32");
        let batch = args.num("--batch-commands", 1)?;
        let batch_mib = args.num("--batch-mib", 0)?;
        ensure!(batch_mib <= 2048, "batch-mib 0..2048");
        ensure!(
            (1..=if batch_mib == 0 { 16 } else { 64 }).contains(&batch),
            "invalid batch commands"
        );
        let arena = args.num("--arena-mib", 0)?;
        ensure!(arena <= 2048, "arena cap 0..2048 MiB");
        let dependency_barriers = args.has("--dependency-barriers");
        ensure!(
            !dependency_barriers || args.has("--shared-encoder"),
            "dependency barriers require shared encoder"
        );
        Ok(Self {
            model,
            weights,
            gpu: GpuConfig {
                queue_depth: depth,
                batch_commands: batch,
                batch_byte_limit: batch_mib as u64 * 1048576,
                reuse_scratch: args.has("--scratch-reuse"),
                arena_limit: arena as u64 * 1048576,
                gpu_timing: args.has("--gpu-timing"),
                kernel_timing: args.has("--kernel-timing"),
                fast_math: args.has("--fast-math"),
                shared_encoder: args.has("--shared-encoder"),
                dependency_barriers,
            },
            reuse_text: args.has("--reuse-text"),
            loras: args
                .loras
                .iter()
                .map(|(p, m, c)| {
                    let model = m.unwrap_or(1.0);
                    (p.clone(), model, c.unwrap_or(model))
                })
                .collect(),
        })
    }
}

/// Source image and optional local mask/latent for image-to-image generation.
#[derive(Clone, Debug)]
pub struct Edit {
    pub image: String,
    pub mask: Option<String>,
    pub latent: Option<String>,
    pub region: Option<[usize; 4]>,
    pub strength: f32,
}
impl Edit {
    pub fn new(image: impl Into<String>, strength: f32) -> Self {
        Self {
            image: image.into(),
            mask: None,
            latent: None,
            region: None,
            strength,
        }
    }
}

/// Image generation request. No output path or command-line arguments.
#[derive(Clone, Debug)]
pub struct Generation {
    pub width: usize,
    pub height: usize,
    pub prompt: String,
    pub negative: String,
    pub tokenizer: String,
    pub steps: usize,
    pub cfg: f32,
    pub seed: u64,
    pub sampler: Sampler,
    pub scheduler: Scheduler,
    pub gpu_sampler: bool,
    pub edit: Option<Edit>,
    pub initial_noise: Option<String>,
}
impl Generation {
    pub fn new(
        prompt: impl Into<String>,
        tokenizer: impl Into<String>,
        width: usize,
        height: usize,
    ) -> Self {
        Self {
            width,
            height,
            prompt: prompt.into(),
            negative: String::new(),
            tokenizer: tokenizer.into(),
            steps: 15,
            cfg: 6.,
            seed: 0,
            sampler: Sampler::EulerAncestral,
            scheduler: Scheduler::Normal,
            gpu_sampler: false,
            edit: None,
            initial_noise: None,
        }
    }
    pub(crate) fn request(&self, options: &ModelOptions, fast_math: bool) -> Result<RenderRequest> {
        let (region, init, mask_path, init_latent, strength) = if let Some(edit) = &self.edit {
            (
                edit.region
                    .map(|[x, y, w, h]| crate::editing::Region { x, y, w, h }),
                Some(edit.image.clone()),
                edit.mask.clone(),
                edit.latent.clone(),
                edit.strength,
            )
        } else {
            (None, None, None, None, 0.55)
        };
        RenderRequest {
            width: self.width,
            height: self.height,
            region,
            steps: self.steps,
            seed: self.seed,
            cfg: self.cfg,
            cfg_end: self.cfg,
            prompt: self.prompt.clone(),
            negative: self.negative.clone(),
            tokenizer: self.tokenizer.clone(),
            sampler: self.sampler,
            scheduler: self.scheduler,
            schedule_path: None,
            sigmas: vec![],
            times: vec![],
            init,
            mask_path,
            strength,
            init_latent,
            cache_interval: 1,
            cfg_skip: vec![],
            spatial_steps: vec![],
            ffn_steps: vec![],
            merge_group: 0,
            merge_steps: vec![],
            spatial_threshold: 0.,
            initial_noise: self.initial_noise.clone(),
            ancestral_noise: None,
            gpu_sampling: self.gpu_sampler,
            checkpoint_every: 0,
            latent_only: false,
            conditioning: None,
            conditioning_size: None,
        }
        .validate(options, fast_math)
    }
}

/// Owns one Metal queue and cache. Reuse on one thread, not concurrently.
/// A generation error invalidates the session; create a new session to retry.
pub struct Session<'a> {
    checkpoint: &'a Checkpoint,
    gpu: Rc<Gpu>,
    weights: WeightStore<'a>,
    config: SessionConfig,
    text_cache: ConditionCache,
    failed: bool,
}
impl<'a> Session<'a> {
    pub fn new(checkpoint: &'a Checkpoint, config: SessionConfig) -> Result<Self> {
        Self::new_scoped(checkpoint, config, true)
    }
    pub(crate) fn new_scoped(
        checkpoint: &'a Checkpoint,
        config: SessionConfig,
        include_vae: bool,
    ) -> Result<Self> {
        let gpu = Rc::new(Gpu::new(config.gpu)?);
        let st = SafeTensors::deserialize(&checkpoint.mapping)?;
        let mut weights = WeightStore::new(
            gpu.clone(),
            st,
            &checkpoint.file,
            &checkpoint.mapping,
            config.weights.clone(),
            include_vae,
        )?;
        weights.apply_loras(&config.loras)?;
        Ok(Self {
            checkpoint,
            gpu,
            weights,
            config,
            text_cache: ConditionCache::default(),
            failed: false,
        })
    }
    pub fn generate(&mut self, request: &Generation) -> Result<Image> {
        self.generate_with(request, |_| Ok(()))
    }
    pub fn generate_with(
        &mut self,
        request: &Generation,
        mut emit: impl FnMut(RenderEvent<'_>) -> Result<()>,
    ) -> Result<Image> {
        let request = request.request(&self.config.model, self.config.gpu.fast_math)?;
        self.run(&request, Instant::now(), None, &mut emit)
    }
    pub(crate) fn model(&self) -> Model<'_> {
        Model::new(&self.gpu, &self.config.model, &self.weights)
    }
    pub(crate) fn run(
        &mut self,
        request: &RenderRequest,
        start: Instant,
        batch: Option<(usize, usize, f64)>,
        emit: &mut impl FnMut(RenderEvent<'_>) -> Result<()>,
    ) -> Result<Image> {
        ensure!(
            !self.failed,
            "session invalidated by previous generation failure"
        );
        self.failed = true;
        let result = objc::rc::autoreleasepool(|| {
            self.gpu.reset_render_stats()?;
            self.weights.reset_metrics();
            let model = Model::new(&self.gpu, &self.config.model, &self.weights);
            render::run(
                &model,
                request,
                self.checkpoint.path(),
                start,
                batch,
                self.config.reuse_text.then_some(&mut self.text_cache),
                emit,
            )
        });
        // Do not reuse partly submitted work or stale caches after failure.
        if result.is_ok() {
            self.failed = false;
        } else {
            let _ = self.weights.finish_step();
            let _ = self.gpu.flush();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_request_and_session_config_validate_without_gpu() {
        let mut req = Generation::new("portrait", "tokens", 1024, 1536);
        req.steps = 4;
        req.cfg = 1.;
        req.sampler = Sampler::Euler;
        req.scheduler = Scheduler::Trailing;
        let r = req
            .request(&SessionConfig::new(Preset::Stream).unwrap().model, false)
            .unwrap();
        assert_eq!(r.times, [999., 749., 499., 249.]);
        assert_eq!(r.cfg, 1.);
        let mut edit = Edit::new("source.png", 0.5);
        edit.mask = Some("mask.png".into());
        edit.region = Some([0, 32, 256, 256]);
        req.edit = Some(edit);
        let r = req
            .request(&SessionConfig::new(Preset::Stream).unwrap().model, false)
            .unwrap();
        assert_eq!(r.times.len(), 2);
        req.gpu_sampler = true;
        assert!(req
            .request(&SessionConfig::new(Preset::Stream).unwrap().model, false)
            .is_err());
        req.gpu_sampler = false;
        req.width = 1023;
        assert!(req
            .request(&SessionConfig::new(Preset::Stream).unwrap().model, false)
            .is_err());
        assert!(SessionConfig::new(Preset::Stream)
            .unwrap()
            .retain_weights(true)
            .is_err());
        assert!(SessionConfig::new(Preset::Resident)
            .unwrap()
            .retain_weights(true)
            .unwrap()
            .direct_reads(4, 256)
            .is_err());
    }
}
