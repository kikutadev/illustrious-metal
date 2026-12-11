//! Checkpoint metadata, bounded resident weights and asynchronous reads.
use crate::config::WeightOptions;
use crate::gpu::Gpu;
use crate::weight_io;
use anyhow::{ensure, Context, Result};
use metal::Buffer;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    fs,
    time::Instant,
};

// A name identifies a source tensor, not its GPU representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Layout {
    Raw,
    Ohwi,
    Winograd { tile: usize, scale: usize },
    JoinedQkv,
    JoinedQkvBias,
}

/// Validated convolution weight geometry (original OIHW or linear OI).
pub(crate) struct ConvWeight<'a> {
    pub(crate) tensor: TensorView<'a>,
    pub(crate) co: usize,
    pub(crate) ci: usize,
    pub(crate) k: usize,
}
fn check_fp16<'a>(t: TensorView<'a>, name: &str) -> Result<TensorView<'a>> {
    ensure!(
        t.dtype() == Dtype::F16,
        "expected F16 {name}, got {:?}",
        t.dtype()
    );
    ensure!(
        t.shape().iter().all(|&n| n > 0),
        "empty weight dimension {name}"
    );
    Ok(t)
}
// The VAE kernels use half operands. Convert only BF16 VAE tensors to
// FP16 once per checkpoint; do not change the original checkpoint.
fn vae_bf16_overlay(st: &SafeTensors<'_>) -> Result<HashMap<String, Vec<u8>>> {
    let mut result = HashMap::new();
    for name in st.names() {
        if !name.starts_with("first_stage_model.") {
            continue;
        }
        let t = st.tensor(name)?;
        if t.dtype() != Dtype::BF16 {
            continue;
        }
        let mut data = Vec::with_capacity(t.data().len());
        for raw in t.data().chunks_exact(2) {
            let value = half::bf16::from_bits(u16::from_le_bytes([raw[0], raw[1]])).to_f32();
            let converted = half::f16::from_f32(value);
            ensure!(
                value.is_finite() && converted.is_finite(),
                "BF16 VAE tensor {name} is outside finite FP16 range"
            );
            data.extend_from_slice(&converted.to_bits().to_le_bytes());
        }
        result.insert(name.to_owned(), data);
    }
    Ok(result)
}
fn check_shape(t: &TensorView<'_>, shape: &[usize], name: &str) -> Result<()> {
    ensure!(
        t.shape() == shape,
        "weight {name}: expected {shape:?}, got {:?}",
        t.shape()
    );
    Ok(())
}
fn conv_geometry<'a>(tensor: TensorView<'a>, name: &str, ci: usize) -> Result<ConvWeight<'a>> {
    let sh = tensor.shape();
    ensure!(
        (sh.len() == 2 || (sh.len() == 4 && sh[2] == sh[3])) && sh[1] == ci,
        "invalid convolution shape {name}: {:?}, input channels {ci}",
        sh
    );
    let (co, k) = (sh[0], if sh.len() == 4 { sh[2] } else { 1 });
    Ok(ConvWeight { tensor, co, ci, k })
}
pub(crate) struct WeightStore<'a> {
    g: std::rc::Rc<Gpu>,
    pub(crate) options: WeightOptions,
    weight_file: Option<(&'a fs::File, &'a [u8])>,
    weight_reader: Option<std::sync::Arc<weight_io::ParallelReader>>,
    weight_prefetch: Option<RefCell<weight_io::Prefetch>>,
    direct_read_bytes: Cell<u64>,
    direct_read_calls: Cell<u64>,
    direct_read_seconds: Cell<f64>,
    weight_copy_seconds: Cell<f64>,
    weight_copy_bytes: Cell<u64>,
    st: SafeTensors<'a>,
    overlays: HashMap<String, Vec<u8>>,
    adapter_overlay: Option<crate::lora::AdapterOverlay>,
    pub(crate) lora_report: serde_json::Value,
    cached_bytes: Cell<u64>,
    weights: RefCell<HashMap<(String, Layout), Buffer>>,
}

impl<'a> WeightStore<'a> {
    pub(crate) fn new(
        g: std::rc::Rc<Gpu>,
        st: SafeTensors<'a>,
        f: &'a fs::File,
        mm: &'a [u8],
        options: WeightOptions,
        include_vae: bool,
    ) -> Result<Self> {
        let overlays = if include_vae {
            vae_bf16_overlay(&st)?
        } else {
            HashMap::new()
        };
        Ok(Self {
            g,
            weight_file: if options.direct { Some((f, mm)) } else { None },
            weight_reader: if options.read_threads > 1 {
                Some(std::sync::Arc::new(weight_io::ParallelReader::new(
                    options.read_threads,
                )?))
            } else {
                None
            },
            weight_prefetch: (options.prefetch_mib > 0)
                .then(|| RefCell::new(weight_io::Prefetch::new(options.prefetch_mib * 1048576))),
            direct_read_bytes: Cell::new(0),
            direct_read_calls: Cell::new(0),
            direct_read_seconds: Cell::new(0.),
            weight_copy_seconds: Cell::new(0.),
            weight_copy_bytes: Cell::new(0),
            st,
            overlays,
            adapter_overlay: None,
            lora_report: serde_json::json!([]),
            cached_bytes: Cell::new(0),
            weights: RefCell::new(HashMap::new()),
            options,
        })
    }
    pub(crate) fn apply_loras(&mut self, specs: &[(String, f32, f32)]) -> Result<()> {
        let (overlay, report) = crate::lora::fold_adapters(&self.g, &self.st, specs)?;
        self.adapter_overlay = Some(overlay);
        self.lora_report = report;
        Ok(())
    }
    /// Export only modified weights shared by SDXL ControlLoRA. The native
    /// predictor and the external control model then use identical FP16 words.
    pub(crate) fn export_control_overlay(&self, path: &str) -> Result<usize> {
        let mut tensors = Vec::new();
        if let Some(overlay) = &self.adapter_overlay {
            for key in self.st.names() {
                let Some(name) = key.strip_prefix("model.diffusion_model.") else {
                    continue;
                };
                if ![
                    "input_blocks.",
                    "middle_block.",
                    "time_embed.",
                    "label_emb.",
                ]
                .iter()
                .any(|p| name.starts_with(p))
                {
                    continue;
                }
                if let Some(data) = overlay.get(key) {
                    let base = self.st.tensor(key)?;
                    tensors.push((
                        name,
                        TensorView::new(Dtype::F16, base.shape().to_vec(), data)?,
                    ));
                }
            }
        }
        let bytes = tensors.iter().map(|(_, t)| t.data().len()).sum();
        ensure!(
            !std::path::Path::new(path).exists(),
            "control overlay output exists"
        );
        safetensors::tensor::serialize_to_file(tensors, None, std::path::Path::new(path))?;
        Ok(bytes)
    }
    pub(crate) fn cache(
        &self,
        key: &str,
        layout: Layout,
        make: impl FnOnce() -> Result<Buffer>,
    ) -> Result<Buffer> {
        let identity = self.options.resident.then(|| (key.to_owned(), layout));
        if self.options.resident {
            if let Some(w) = self.weights.borrow().get(identity.as_ref().unwrap()) {
                return Ok(w.clone());
            }
        }
        let trace_mark = self
            .weight_prefetch
            .as_ref()
            .map(|p| p.borrow().trace_len());
        let w = make()?;
        if self.options.resident
            && self.cached_bytes.get().saturating_add(w.length()) <= self.options.resident_limit
        {
            self.cached_bytes.set(self.cached_bytes.get() + w.length());
            self.weights
                .borrow_mut()
                .insert(identity.unwrap(), w.clone());
            if let (Some(p), Some(mark)) = (&self.weight_prefetch, trace_mark) {
                p.borrow_mut().forget_since(mark);
            }
        }
        Ok(w)
    }
    pub(crate) fn clear_weights(&self) {
        if self.options.keep_weights {
            return;
        }
        self.weights.borrow_mut().clear();
        self.cached_bytes.set(0);
    }
    // Like MLX Load::eval_cpu, read large tensor bytes straight into shared Metal
    // storage. No second user-space copy and no alignment constraint on file offset.
    // Small tensors retain the mmap copy path to avoid per-tensor syscall overhead.
    pub(crate) fn weight_data(&self, src: &[u8]) -> Result<Buffer> {
        use std::os::unix::fs::FileExt;
        if self.options.direct && src.len() >= 1024 * 1024 {
            if let Some((file, offset)) = self.adapter_overlay.as_ref().and_then(|a| a.source(src))
            {
                let start = Instant::now();
                let b = self.g.alloc(src.len());
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(b.contents().cast::<u8>(), src.len()) };
                if let Some(reader) = &self.weight_reader {
                    reader.read(file, dst, offset)?;
                } else {
                    file.read_exact_at(dst, offset)?;
                }
                self.direct_read_bytes
                    .set(self.direct_read_bytes.get() + src.len() as u64);
                self.direct_read_calls.set(self.direct_read_calls.get() + 1);
                self.direct_read_seconds
                    .set(self.direct_read_seconds.get() + start.elapsed().as_secs_f64());
                return Ok(b);
            }
        }
        if let Some((file, mapping)) = self.weight_file {
            // Overlay buffers are owned separately, never read their old checkpoint bytes.
            let offset = (src.as_ptr() as usize).checked_sub(mapping.as_ptr() as usize);
            if src.len() >= 1024 * 1024
                && offset
                    .and_then(|o| o.checked_add(src.len()))
                    .is_some_and(|end| end <= mapping.len())
            {
                let offset = (src.as_ptr() as usize)
                    .checked_sub(mapping.as_ptr() as usize)
                    .context("weight must belong to checkpoint mapping")?;
                ensure!(
                    offset
                        .checked_add(src.len())
                        .is_some_and(|n| n <= mapping.len()),
                    "weight outside checkpoint"
                );
                if let Some(ref prefetch) = self.weight_prefetch {
                    if let Some(b) = prefetch.borrow_mut().get(offset as u64, src.len())? {
                        self.g.sample();
                        return Ok(b);
                    }
                }
                let start = Instant::now();
                let b = self.g.alloc(src.len());
                // The newly allocated, shared buffer is not yet submitted to any command.
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(b.contents().cast::<u8>(), src.len()) };
                if let Some(reader) = &self.weight_reader {
                    reader.read(file, dst, offset as u64)?;
                } else {
                    file.read_exact_at(dst, offset as u64)?;
                }
                self.direct_read_bytes
                    .set(self.direct_read_bytes.get() + src.len() as u64);
                self.direct_read_calls.set(self.direct_read_calls.get() + 1);
                self.direct_read_seconds
                    .set(self.direct_read_seconds.get() + start.elapsed().as_secs_f64());
                return Ok(b);
            }
        }
        let start = Instant::now();
        let b = self.g.data(src);
        self.weight_copy_seconds
            .set(self.weight_copy_seconds.get() + start.elapsed().as_secs_f64());
        self.weight_copy_bytes
            .set(self.weight_copy_bytes.get() + src.len() as u64);
        Ok(b)
    }
    pub(crate) fn fp16(&self, name: &str) -> Result<TensorView<'_>> {
        let t = self.st.tensor(name).with_context(|| name.to_owned())?;
        if let Some(data) = self.adapter_overlay.as_ref().and_then(|a| a.get(name)) {
            check_fp16(TensorView::new(Dtype::F16, t.shape().to_vec(), data)?, name)
        } else if let Some(data) = self.overlays.get(name) {
            check_fp16(TensorView::new(Dtype::F16, t.shape().to_vec(), data)?, name)
        } else {
            check_fp16(t, name)
        }
    }
    pub(crate) fn exact(&self, name: &str, shape: &[usize]) -> Result<TensorView<'_>> {
        let t = self.fp16(name)?;
        check_shape(&t, shape, name)?;
        Ok(t)
    }
    pub(crate) fn matrix(&self, name: &str, ci: usize) -> Result<TensorView<'_>> {
        let t = self.fp16(name)?;
        ensure!(
            t.shape().len() == 2 && t.shape()[1] == ci,
            "matrix {name}: expected [out,{ci}], got {:?}",
            t.shape()
        );
        Ok(t)
    }
    pub(crate) fn convolution(&self, name: &str, ci: usize) -> Result<ConvWeight<'_>> {
        conv_geometry(self.fp16(name)?, name, ci)
    }
    pub(crate) fn contains(&self, name: &str) -> bool {
        self.st.tensor(name).is_ok()
    }
    pub(crate) fn load(&self, name: &str, shape: &[usize]) -> Result<Buffer> {
        let t = self.exact(name, shape)?;
        self.cache(name, Layout::Raw, || self.weight_data(t.data()))
    }
    pub(crate) fn vector(&self, name: &str, len: usize) -> Result<Buffer> {
        self.load(name, &[len])
    }
    pub(crate) fn bias(&self, name: &str, len: usize) -> Result<Buffer> {
        if self.contains(name) {
            self.vector(name, len)
        } else {
            Ok(self.g.data(&vec![0; len * 2]))
        }
    }
    pub(crate) fn reset_metrics(&self) {
        self.direct_read_bytes.set(0);
        self.direct_read_calls.set(0);
        self.direct_read_seconds.set(0.);
        self.weight_copy_bytes.set(0);
        self.weight_copy_seconds.set(0.);
        if let Some(p) = &self.weight_prefetch {
            *p.borrow_mut() = weight_io::Prefetch::new(self.options.prefetch_mib * 1048576);
        }
    }
    pub(crate) fn begin_step(&self) -> Result<()> {
        if let Some(p) = &self.weight_prefetch {
            let (file, _) = self.weight_file.context("prefetch file")?;
            p.borrow_mut()
                .begin(file, self.g.device(), self.weight_reader.clone())?;
        }
        Ok(())
    }
    pub(crate) fn finish_step(&self) -> Result<()> {
        if let Some(p) = &self.weight_prefetch {
            let mut p = p.borrow_mut();
            p.finish()?;
            let peak = p.sampled_peak();
            self.g.observe_allocated_bytes(peak);
        }
        Ok(())
    }
    pub(crate) fn cached_bytes(&self) -> u64 {
        self.cached_bytes.get()
    }
    pub(crate) fn metrics(&self) -> serde_json::Value {
        let mut r = serde_json::json!({
            "direct_weight_read":self.weight_file.is_some(),
            "lora_file_overlay_bytes":self.adapter_overlay.as_ref().map_or(0, |a| a.bytes()),
            "direct_read_bytes":self.direct_read_bytes.get(),
            "direct_read_calls":self.direct_read_calls.get(),
            "direct_read_seconds":self.direct_read_seconds.get(),
            "weight_copy_bytes":self.weight_copy_bytes.get(),
            "weight_copy_seconds":self.weight_copy_seconds.get(),
            "weight_read_threads":self.weight_reader.as_ref().map_or(1,|r|r.threads()),
            "weight_prefetch_mib":self.options.prefetch_mib,
        });
        if let Some(p) = &self.weight_prefetch {
            let p = p.borrow();
            r["prefetch_hits"] = serde_json::json!(p.hits);
            r["prefetch_bytes"] = serde_json::json!(p.bytes);
            r["prefetch_wait_seconds"] = serde_json::json!(p.wait_seconds);
            r["prefetch_skipped"] = serde_json::json!(p.skipped);
        }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bf16_vae_conversion_is_scoped_and_checked() -> Result<()> {
        use safetensors::tensor::serialize;
        let raw = half::bf16::from_f32(1.25).to_bits().to_le_bytes();
        let bytes = serialize(
            [
                (
                    "first_stage_model.weight",
                    TensorView::new(Dtype::BF16, vec![1], &raw)?,
                ),
                ("other.weight", TensorView::new(Dtype::BF16, vec![1], &raw)?),
            ],
            None,
        )?;
        let st = SafeTensors::deserialize(&bytes)?;
        let overlay = vae_bf16_overlay(&st)?;
        assert_eq!(overlay.len(), 1);
        assert_eq!(
            overlay["first_stage_model.weight"],
            half::f16::from_f32(1.25).to_bits().to_le_bytes()
        );
        let overflow = half::bf16::from_f32(1e20).to_bits().to_le_bytes();
        let bad = serialize(
            [(
                "first_stage_model.weight",
                TensorView::new(Dtype::BF16, vec![1], &overflow)?,
            )],
            None,
        )?;
        assert!(vae_bf16_overlay(&SafeTensors::deserialize(&bad)?).is_err());
        Ok(())
    }
    #[test]
    fn resident_cache_distinguishes_layouts_and_validates_hits() -> Result<()> {
        use crate::gpu::GpuConfig;
        use safetensors::tensor::serialize;
        let raw = [0u8; 12];
        let bytes = serialize(
            [("w", TensorView::new(Dtype::F16, vec![2, 3], &raw)?)],
            None,
        )?;
        let st = SafeTensors::deserialize(&bytes)?;
        let f = fs::File::open(std::env::current_exe()?)?;
        let g = std::rc::Rc::new(Gpu::new(GpuConfig::default())?);
        let opts = WeightOptions {
            direct: false,
            read_threads: 1,
            prefetch_mib: 0,
            resident: true,
            resident_limit: 4096,
            keep_weights: false,
        };
        let store = WeightStore::new(g.clone(), st, &f, &bytes, opts, true)?;
        let a = store.load("w", &[2, 3])?;
        let b = store.cache("w", Layout::Ohwi, || Ok(g.data(&[1u8; 12])))?;
        assert_ne!(a.contents(), b.contents());
        assert_eq!(store.cached_bytes(), 24);
        assert_eq!(store.load("w", &[2, 3])?.contents(), a.contents());
        assert!(store.load("w", &[3, 2]).is_err());
        assert!(store.bias("w", 6).is_err());
        assert_eq!(store.bias("missing", 6)?.length(), 12);
        store.clear_weights();
        assert_eq!(store.cached_bytes(), 0);
        Ok(())
    }
    #[test]
    fn invalid_checkpoint_shapes_and_types_are_rejected() -> Result<()> {
        let raw = [0u8; 48];
        let t = check_fp16(TensorView::new(Dtype::F16, vec![4, 6], &raw)?, "matrix")?;
        assert!(check_shape(&t, &[6, 4], "matrix").is_err());
        let geom = conv_geometry(t, "matrix", 6)?;
        assert_eq!((geom.co, geom.ci, geom.k), (4, 6, 1));
        assert!(conv_geometry(TensorView::new(Dtype::F16, vec![24], &raw)?, "rank1", 24).is_err());
        assert!(conv_geometry(
            TensorView::new(Dtype::F16, vec![2, 2, 2, 3], &raw)?,
            "rectangle",
            2
        )
        .is_err());
        assert!(check_fp16(TensorView::new(Dtype::F32, vec![12], &raw)?, "float").is_err());
        assert!(check_fp16(TensorView::new(Dtype::F16, vec![0, 3], &[])?, "empty").is_err());
        assert_ne!(Layout::Raw, Layout::Ohwi);
        assert_ne!(
            Layout::Winograd { tile: 2, scale: 1 },
            Layout::Winograd { tile: 4, scale: 1 }
        );
        Ok(())
    }
}
