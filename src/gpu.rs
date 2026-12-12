//! Metal command submission, buffer lifetime, and allocation accounting.
use crate::util::size;
use anyhow::{ensure, Context, Result};
use metal::{
    Buffer, CommandBufferRef, ComputePipelineState, Device, MTLCommandBufferStatus,
    MTLResourceOptions, MTLSize,
};
use serde_json::json;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::rc::{Rc, Weak};
use std::time::Instant;

const METAL_SOURCE: &str = concat!(
    include_str!("kernels/common.metal"),
    "\n",
    include_str!("kernels/convolution.metal"),
    "\n",
    include_str!("kernels/linear.metal"),
    "\n",
    include_str!("kernels/normalization.metal"),
    "\n",
    include_str!("kernels/elementwise.metal"),
    "\n",
    include_str!("kernels/attention.metal"),
    "\n",
    include_str!("kernels/qkv.metal"),
    "\n",
    include_str!("kernels/ffn_geglu.metal"),
    "\n",
    include_str!("kernels/ffn_down.metal"),
    "\n",
    include_str!("kernels/adaptive.metal"),
    "\n",
    include_str!("kernels/winograd.metal"),
    "\n",
    include_str!("kernels/lora.metal"),
    "\n",
    include_str!("kernels/sampling.metal")
);

const KERNEL_NAMES: &[&str] = &[
    "lora_merge",
    "lora_merge_rank1",
    "lora_merge_float",
    "lora_contract_mid",
    "lora_merge_hadamard",
    "lora_merge_kron",
    "lora_dora_norm",
    "lora_dora_apply",
    "conv_tile",
    "conv_tile64",
    "linear_tile64",
    "linear_fragment64",
    "conv_fragment64",
    "conv_fragment_wide",
    "pack_conv",
    "packed_fragment64",
    "linear_fragment_wide",
    "flash_fragment64",
    "flash_half64",
    "flash_half64_out",
    "flash_cross80_out",
    "flash_cross96_exact_out",
    "flash_self_aligned_out",
    "flash_transpose32_out",
    "flash_transpose64_out",
    "pack_attn_kv",
    "flash_head32_out",
    "flash_head64_out",
    "sampler_normalize",
    "sampler_update",
    "flash_vec32_out",
    "flash_vec32_jmajor_out",
    "flash_vec64_out",
    "dense_score64",
    "dense_softmax_half",
    "dense_value64",
    "flash_head_q32k32_float_out",
    "flash_head_q32k64_float_out",
    "flash_head_q64k64_float_out",
    "flash_half64_exp2",
    "flash_half64_out_exp2",
    "linear_gemv",
    "pack_oi_hw",
    "conv_direct",
    "gn_stats",
    "gn_partial",
    "gn_merge",
    "gn_apply",
    "add_inplace",
    "add_half_inplace",
    "spatial_delta",
    "ffn_merge_local",
    "ffn_merge_ranked",
    "ffn_unmerge_add",
    "ffn_down_merge32",
    "spatial_change",
    "spatial_reuse",
    "broadcast_add",
    "broadcast_batch",
    "silu_inplace",
    "scores",
    "softmax_rows",
    "weighted",
    "multi_scores",
    "multi_softmax",
    "multi_weighted",
    "layer_norm",
    "concatenate",
    "geglu",
    "flash64",
    "split_qkv",
    "cast_half",
    "linear_half_fragment64",
    "linear_half_k16",
    "linear_half_aligned",
    "linear_vec_n64k32",
    "linear_vec_n32k32",
    "linear_vec_n64k16",
    "linear_vec_2sg_n64k16",
    "linear_half_m64n32",
    "linear_half_m64n32_f16",
    "ffn_geglu_fused",
    "ffn_geglu_vec",
    "ffn_geglu_vec_k64",
    "ffn_geglu_vec_m32",
    "ffn_geglu_vec_n64",
    "ffn_geglu_vec_m32n64",
    "ffn_geglu_float",
    "ffn_geglu_serp",
    "ffn_geglu_2sg",
    "ffn_geglu_2sg_half",
    "ffn_down_add32",
    "ffn_down_add_m32n64",
    "ffn_down_add_ping32",
    "ffn_down_add_ping64",
    "ffn_down_add_m32n32",
    "ffn_down_add64",
    "ffn_down_cache32",
    "ffn_down_cache64",
    "ffn_down_add32k16",
    "ffn_down_add32k64",
    "ffn_down_add64k16",
    "ffn_down_add64k64",
    "project_aligned32",
    "project_aligned64",
    "qkv_aligned32",
    "qkv_aligned64",
    "qkv_head64",
    "qkv_head_triple32",
    "linear_half_m32n64",
    "linear_half_k64",
    "layer_norm_half",
    "layer_norm_half_input",
    "ffn_down_half32",
    "ffn_down_half64",
    "geglu_half",
    "geglu_fp16_mid",
    "pad_br",
    "clip_act",
    "qkv_direct",
    "qkv_direct_half",
    "linear_to_half",
    "concatenate_half",
    "concatenate_half_control",
    "concatenate_half_control_half",
    "gn_apply_half",
    "conv_half_fragment64",
    "wg2_filter",
    "wg_up_filter",
    "wg_up_input",
    "wg_up_output",
    "wg4_filter",
    "wg4_input",
    "wg4_input_half",
    "wg4_output",
    "wg2_input",
    "wg2_input_norm",
    "wg4_input_norm",
    "wg2_input_half",
    "wg2_gemm",
    "wg2_gemm_aligned",
    "wg2_output",
    "wg2_output_add",
    "wg4_output_add",
    "wg2_input_batch",
    "wg2_input_half_batch",
    "wg2_output_batch",
];

// Read-only arguments are declared by the Metal source. Unknown/mutable
// arguments are treated as read-write; aliases are tracked by whole buffer.
#[derive(Default)]
struct Hazards {
    accesses: HashMap<usize, bool>,
}
impl Hazards {
    fn conflicts(&self, id: usize, write: bool) -> bool {
        self.accesses
            .get(&id)
            .is_some_and(|&old_write| old_write || write)
    }
    fn remember(&mut self, id: usize, write: bool) {
        *self.accesses.entry(id).or_default() |= write;
    }
}
fn readonly_masks(source: &str) -> HashMap<String, u64> {
    let signature = regex::Regex::new(
        r"(?s)(?:kernel\s+|\[\[kernel[^\]]*\]\]\s*)void\s+(\w+)\s*\((.*?)\)\s*\{",
    )
    .unwrap();
    let buffer = regex::Regex::new(r"([^,]+?)\s*\[\[buffer\((\d+)\)\]\]").unwrap();
    signature
        .captures_iter(source)
        .map(|c| {
            let mut mask = 0u64;
            for arg in buffer.captures_iter(&c[2]) {
                let words: Vec<_> = arg[1].split_whitespace().collect();
                let index: u32 = arg[2].parse().unwrap();
                // Require explicit device const or const device, not a const pointer.
                if index < 64
                    && (words.starts_with(&["device", "const"])
                        || words.starts_with(&["const", "device"])
                        || words.starts_with(&["constant"]))
                {
                    mask |= 1u64 << index;
                }
            }
            (c[1].to_owned(), mask)
        })
        .collect()
}

// Unique allocation sizes referenced by one command buffer. This is a
// conservative residency proxy, not bytes transferred by the GPU.
#[derive(Default)]
struct BatchResources {
    seen: std::collections::HashSet<usize>,
    bytes: u64,
    ops: u64,
}
impl BatchResources {
    fn add(&mut self, id: usize, bytes: u64) {
        if self.seen.insert(id) {
            self.bytes = self.bytes.saturating_add(bytes);
        }
    }
    fn clear(&mut self) {
        self.seen.clear();
        self.bytes = 0;
        self.ops = 0;
    }
    fn limit_reached(&self, limit: u64) -> bool {
        self.bytes >= limit || self.ops >= 50
    }
}
/// Configuration of a single Metal command queue and its allocation policy.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuConfig {
    pub(crate) queue_depth: usize,
    pub(crate) batch_commands: usize,
    pub(crate) batch_byte_limit: u64,
    pub(crate) reuse_scratch: bool,
    pub(crate) arena_limit: u64,
    pub(crate) gpu_timing: bool,
    pub(crate) kernel_timing: bool,
    pub(crate) fast_math: bool,
    pub(crate) shared_encoder: bool,
    pub(crate) dependency_barriers: bool,
}
impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            queue_depth: 1,
            batch_commands: 1,
            batch_byte_limit: 0,
            reuse_scratch: false,
            arena_limit: 0,
            gpu_timing: false,
            kernel_timing: false,
            fast_math: false,
            shared_encoder: false,
            dependency_barriers: false,
        }
    }
}

pub(super) struct Gpu {
    d: Device,
    q: metal::CommandQueue,
    p: HashMap<String, ComputePipelineState>,
    peak: Cell<u64>,
    phase_peak: Cell<u64>,
    pub(super) gpu_seconds: Cell<f64>,
    pub(super) gpu_elapsed: Cell<f64>,
    pub(super) gpu_timed: Cell<u64>,
    pub(super) gpu_timing: bool,
    pub(super) kernel_timing: bool,
    pub(super) fast_math: bool,
    kernel_tags: RefCell<HashMap<usize, String>>,
    pub(super) kernel_gpu: RefCell<HashMap<String, (u64, f64)>>,
    pub(super) profile: RefCell<HashMap<String, (usize, f64)>>,
    pending: RefCell<VecDeque<metal::CommandBuffer>>,
    pub(super) queue_depth: usize,
    pub(super) dispatch_count: Cell<usize>,
    recording: RefCell<Option<(metal::CommandBuffer, usize)>>,
    pub(super) batch_commands: usize,
    batch_byte_limit: u64,
    batch_resources: RefCell<BatchResources>,
    batch_byte_commits: Cell<u64>,
    batch_ops_commits: Cell<u64>,
    batch_max_referenced_bytes: Cell<u64>,
    batch_max_dispatches: Cell<u64>,
    pub(super) shared_encoder: bool,
    pub(super) dependency_barriers: bool,
    pub(super) barrier_count: Cell<u64>,
    pub(super) dispatch_ops: Cell<u64>,
    readonly: HashMap<String, u64>,
    hazards: RefCell<Hazards>,
    encoder: RefCell<Option<metal::ComputeCommandEncoder>>,
    pub(super) encoder_count: Cell<usize>,
    pub(super) run_count: Cell<usize>,
    pub(super) reuse_scratch: bool,
    scratch: RefCell<HashMap<&'static str, Buffer>>,
    arena: Rc<RefCell<TensorArena>>,
}
impl Gpu {
    pub(super) fn new(config: GpuConfig) -> Result<Self> {
        let GpuConfig {
            queue_depth,
            batch_commands,
            batch_byte_limit,
            reuse_scratch,
            arena_limit,
            gpu_timing,
            kernel_timing,
            fast_math,
            shared_encoder,
            dependency_barriers,
        } = config;
        ensure!(
            queue_depth > 0 && batch_commands > 0,
            "invalid Metal queue/batch size"
        );
        ensure!(
            !dependency_barriers || shared_encoder,
            "dependency barriers require shared encoder"
        );
        let d = Device::system_default().context("Metal GPU")?;
        let q = d.new_command_queue();
        let opts = metal::CompileOptions::new();
        opts.set_fast_math_enabled(fast_math);
        let source = METAL_SOURCE;
        let l = d
            .new_library_with_source(source, &opts)
            .map_err(anyhow::Error::msg)?;
        let mut p = HashMap::new();
        for &n in KERNEL_NAMES {
            let f = l.get_function(n, None).map_err(anyhow::Error::msg)?;
            p.insert(
                n.into(),
                d.new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)?,
            );
        }
        Ok(Self {
            d,
            q,
            p,
            peak: Cell::new(0),
            phase_peak: Cell::new(0),
            gpu_seconds: Cell::new(0.),
            gpu_elapsed: Cell::new(0.),
            gpu_timed: Cell::new(0),
            gpu_timing: gpu_timing || kernel_timing,
            kernel_timing,
            fast_math,
            kernel_tags: RefCell::new(HashMap::new()),
            kernel_gpu: RefCell::new(HashMap::new()),
            profile: RefCell::new(HashMap::new()),
            pending: RefCell::new(VecDeque::new()),
            queue_depth,
            dispatch_count: Cell::new(0),
            recording: RefCell::new(None),
            batch_commands,
            batch_byte_limit,
            batch_resources: RefCell::new(BatchResources::default()),
            batch_byte_commits: Cell::new(0),
            batch_ops_commits: Cell::new(0),
            batch_max_referenced_bytes: Cell::new(0),
            batch_max_dispatches: Cell::new(0),
            shared_encoder,
            dependency_barriers,
            barrier_count: Cell::new(0),
            dispatch_ops: Cell::new(0),
            readonly: if dependency_barriers {
                readonly_masks(source)
            } else {
                HashMap::new()
            },
            hazards: RefCell::new(Hazards::default()),
            encoder: RefCell::new(None),
            encoder_count: Cell::new(0),
            run_count: Cell::new(0),
            reuse_scratch,
            scratch: RefCell::new(HashMap::new()),
            arena: Rc::new(RefCell::new(TensorArena {
                limit: arena_limit,
                ..Default::default()
            })),
        })
    }
    pub(super) fn record(&self, k: &str, t: Instant) {
        let mut p = self.profile.borrow_mut();
        let v = p.entry(k.into()).or_insert((0, 0.));
        v.0 += 1;
        v.1 += t.elapsed().as_secs_f64();
    }

    pub(super) fn dense_attn(
        &self,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        y: &Buffer,
        nq: usize,
        nk: usize,
        c: usize,
        batch: usize,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            nq % 64 == 0 && nk % 64 == 0 && rows % 64 == 0 && c % 64 == 0,
            "dense attention alignment"
        );
        let slots = (c / 64) * batch;
        let cap = rows.min(nq);
        let scores = self.scratch("dense_scores", cap * nk * slots * 4);
        let probs = self.scratch("dense_probs", cap * nk * slots * 2);
        for base in (0..nq).step_by(rows) {
            let n = rows.min(nq - base);
            let p = [nk, nq, c, base, n].map(|v| v as u32);
            self.run(|cmd| {
                self.encode(
                    cmd,
                    "dense_score64",
                    &[q, k, &scores],
                    &p,
                    MTLSize::new((nk / 64) as u64, (n / 64) as u64, slots as u64),
                    128,
                    true,
                );
                self.encode(
                    cmd,
                    "dense_softmax_half",
                    &[&scores, &probs],
                    &p,
                    size(n, slots),
                    256,
                    true,
                );
                self.encode(
                    cmd,
                    "dense_value64",
                    &[&probs, v, y],
                    &p,
                    MTLSize::new(1, (n / 64) as u64, slots as u64),
                    128,
                    true,
                );
            })?;
        }
        Ok(())
    }
    pub(crate) fn device(&self) -> &Device {
        &self.d
    }
    pub(crate) fn peak_bytes(&self) -> u64 {
        self.peak.get()
    }
    pub(crate) fn phase_peak_bytes(&self) -> u64 {
        self.phase_peak.get()
    }
    pub(crate) fn observe_allocated_bytes(&self, n: u64) {
        self.peak.set(self.peak.get().max(n));
        self.phase_peak.set(self.phase_peak.get().max(n));
    }
    pub(crate) fn arena_limit(&self) -> u64 {
        self.arena.borrow().limit
    }
    pub(crate) fn arena_hits(&self) -> u64 {
        self.arena.borrow().hits
    }
    pub(crate) fn arena_misses(&self) -> u64 {
        self.arena.borrow().misses
    }
    // Release only reusable storage, never live tensor leases.
    pub(crate) fn trim_arena(&self) {
        self.arena.borrow_mut().clear();
    }
    pub(crate) fn discard_scratch(&self, key: &'static str) {
        self.scratch.borrow_mut().remove(key);
    }
    pub(super) fn sample(&self) {
        let n = self.d.current_allocated_size();
        self.observe_allocated_bytes(n);
    }
    // Job-local counters; process lifetime RSS/footprint remain lifetime peaks.
    pub(super) fn reset_render_stats(&self) -> Result<()> {
        self.clear_scratch()?;
        self.peak.set(self.d.current_allocated_size());
        self.phase_peak.set(self.peak.get());
        self.gpu_seconds.set(0.);
        self.gpu_elapsed.set(0.);
        self.gpu_timed.set(0);
        self.kernel_tags.borrow_mut().clear();
        self.kernel_gpu.borrow_mut().clear();
        self.profile.borrow_mut().clear();
        self.dispatch_count.set(0);
        self.encoder_count.set(0);
        self.run_count.set(0);
        self.barrier_count.set(0);
        self.dispatch_ops.set(0);
        self.batch_byte_commits.set(0);
        self.batch_ops_commits.set(0);
        self.batch_max_referenced_bytes.set(0);
        self.batch_max_dispatches.set(0);
        let mut arena = self.arena.borrow_mut();
        arena.hits = 0;
        arena.misses = 0;
        Ok(())
    }
    pub(super) fn begin_phase(&self) -> Result<()> {
        self.flush()?;
        self.phase_peak.set(self.d.current_allocated_size());
        Ok(())
    }
    pub(super) fn alloc(&self, n: usize) -> Buffer {
        let b = self
            .d
            .new_buffer(n as u64, MTLResourceOptions::StorageModeShared);
        self.sample();
        b
    }
    // GPU-only scratch: all reads/writes are enqueued in order on the same queue.
    // Never return these allocations as output tensors or write them from the host.
    pub(super) fn scratch(&self, key: &'static str, n: usize) -> Buffer {
        if !self.reuse_scratch {
            return self.alloc(n);
        }
        if let Some(b) = self.scratch.borrow().get(key) {
            if b.length() >= n as u64 {
                return b.clone();
            }
        }
        let b = self.alloc(n);
        self.scratch.borrow_mut().insert(key, b.clone());
        b
    }
    pub(super) fn clear_scratch(&self) -> Result<()> {
        self.flush()?;
        self.scratch.borrow_mut().clear();
        self.arena.borrow_mut().clear();
        Ok(())
    }
    pub(super) fn tensor_alloc(&self, n: usize) -> TensorBuffer {
        let hit = self.arena.borrow_mut().take(n as u64);
        let b = hit.unwrap_or_else(|| self.alloc(n));
        TensorBuffer(Rc::new(TensorLease {
            b,
            arena: Rc::downgrade(&self.arena),
        }))
    }
    pub(super) fn tensor_data(&self, x: &[u8]) -> TensorBuffer {
        TensorBuffer(Rc::new(TensorLease {
            b: self.data(x),
            arena: Weak::new(),
        }))
    }
    pub(super) fn data(&self, x: &[u8]) -> Buffer {
        let b = self.d.new_buffer_with_data(
            x.as_ptr().cast(),
            x.len() as u64,
            MTLResourceOptions::StorageModeShared,
        );
        self.sample();
        b
    }
    pub(super) fn encode(
        &self,
        c: &CommandBufferRef,
        n: &str,
        bs: &[&Buffer],
        p: &[u32],
        grid: MTLSize,
        group: usize,
        groups: bool,
    ) {
        self.encode_offsets(c, n, bs, &[0; 8][..bs.len()], p, grid, group, groups);
    }
    // Bind views into a retained allocation; offset is in bytes.
    pub(super) fn account_resources(&self, bs: &[&Buffer], ops: u64) {
        if self.batch_byte_limit == 0 {
            return;
        }
        let mut r = self.batch_resources.borrow_mut();
        for b in bs {
            r.add(&***b as *const metal::BufferRef as usize, b.length());
        }
        r.ops += ops;
    }
    pub(super) fn batch_metrics(&self) -> serde_json::Value {
        json!({"byte_limit":self.batch_byte_limit,"byte_commits":self.batch_byte_commits.get(),
            "op_commits":self.batch_ops_commits.get(),"max_referenced_bytes":self.batch_max_referenced_bytes.get(),
            "max_dispatches":self.batch_max_dispatches.get()})
    }
    pub(super) fn encode_offsets(
        &self,
        c: &CommandBufferRef,
        n: &str,
        bs: &[&Buffer],
        offsets: &[usize],
        p: &[u32],
        grid: MTLSize,
        group: usize,
        groups: bool,
    ) {
        self.account_resources(bs, 1);
        if self.kernel_timing {
            let key = c as *const CommandBufferRef as usize;
            let mut tags = self.kernel_tags.borrow_mut();
            let tag = tags.entry(key).or_insert_with(|| n.to_owned());
            if tag != n {
                *tag = "mixed".into();
            }
        }
        let e = if self.shared_encoder {
            let mut slot = self.encoder.borrow_mut();
            if let Some(e) = slot.as_ref() {
                if self.dependency_barriers {
                    let mask = self.readonly.get(n).copied().unwrap_or(0);
                    let mut state = self.hazards.borrow_mut();
                    let mut resources: Vec<&metal::ResourceRef> = Vec::new();
                    let mut ids = Vec::new();
                    // All conflicts must be gathered before changing the history.
                    for (i, b) in bs.iter().enumerate() {
                        let id = &***b as *const metal::BufferRef as usize;
                        let write = (mask & (1u64 << i)) == 0;
                        if state.conflicts(id, write) && !ids.contains(&id) {
                            resources.push(b);
                            ids.push(id);
                        }
                    }
                    if !resources.is_empty() {
                        e.memory_barrier_with_resources(&resources);
                        self.barrier_count.set(self.barrier_count.get() + 1);
                        // Only these resources are covered by the barrier.
                        for id in ids {
                            state.accesses.remove(&id);
                        }
                    }
                } else {
                    let resources: Vec<&metal::ResourceRef> =
                        bs.iter().map(|b| -> &metal::ResourceRef { b }).collect();
                    e.memory_barrier_with_resources(&resources);
                    self.barrier_count.set(self.barrier_count.get() + 1);
                }
                e.clone()
            } else {
                let e = c.new_compute_command_encoder().to_owned();
                *slot = Some(e.clone());
                self.encoder_count.set(self.encoder_count.get() + 1);
                e
            }
        } else {
            self.encoder_count.set(self.encoder_count.get() + 1);
            c.new_compute_command_encoder().to_owned()
        };
        self.dispatch_ops.set(self.dispatch_ops.get() + 1);
        if self.shared_encoder && self.dependency_barriers {
            let mask = self.readonly.get(n).copied().unwrap_or(0);
            let mut state = self.hazards.borrow_mut();
            for (i, b) in bs.iter().enumerate() {
                let id = &***b as *const metal::BufferRef as usize;
                state.remember(id, (mask & (1u64 << i)) == 0);
            }
        }
        e.set_compute_pipeline_state(&self.p[n]);
        assert_eq!(bs.len(), offsets.len());
        for (i, (b, o)) in bs.iter().zip(offsets).enumerate() {
            e.set_buffer(i as u64, Some(b), *o as u64);
        }
        e.set_bytes(bs.len() as u64, (p.len() * 4) as u64, p.as_ptr().cast());
        if groups {
            e.dispatch_thread_groups(grid, size(group, 1));
        } else {
            e.dispatch_threads(grid, size(group, 1));
        }
        if !self.shared_encoder {
            e.end_encoding();
        }
    }
    pub(super) fn end_encoder(&self) {
        self.hazards.borrow_mut().accesses.clear();
        if let Some(e) = self.encoder.borrow_mut().take() {
            e.end_encoding();
        }
    }
    #[allow(unexpected_cfgs)]
    pub(super) fn wait(&self, c: metal::CommandBuffer) -> Result<()> {
        let t = Instant::now();
        c.wait_until_completed();
        self.gpu_seconds
            .set(self.gpu_seconds.get() + t.elapsed().as_secs_f64());
        ensure!(
            c.status() == MTLCommandBufferStatus::Completed,
            "Metal command failed: {:?}",
            c.status()
        );
        if self.gpu_timing {
            use objc::{msg_send, sel, sel_impl};
            let start: f64 = unsafe { msg_send![&*c, GPUStartTime] };
            let end: f64 = unsafe { msg_send![&*c, GPUEndTime] };
            let tag = if self.kernel_timing {
                self.kernel_tags
                    .borrow_mut()
                    .remove(&(&*c as *const CommandBufferRef as usize))
            } else {
                None
            };
            if start > 0. && end >= start && end.is_finite() {
                self.gpu_elapsed.set(self.gpu_elapsed.get() + end - start);
                self.gpu_timed.set(self.gpu_timed.get() + 1);
                if let Some(tag) = tag {
                    let mut m = self.kernel_gpu.borrow_mut();
                    let v = m.entry(tag).or_insert((0, 0.));
                    v.0 += 1;
                    v.1 += end - start;
                }
            }
        }
        Ok(())
    }
    pub(super) fn flush(&self) -> Result<()> {
        self.submit_recording()?;
        while let Some(c) = self.pending.borrow_mut().pop_front() {
            self.wait(c)?;
        }
        self.sample();
        Ok(())
    }
    pub(super) fn submit_recording(&self) -> Result<()> {
        let rec = self.recording.borrow_mut().take();
        if let Some((c, _)) = rec {
            if self.batch_byte_limit > 0 {
                let mut r = self.batch_resources.borrow_mut();
                self.batch_max_referenced_bytes
                    .set(self.batch_max_referenced_bytes.get().max(r.bytes));
                self.batch_max_dispatches
                    .set(self.batch_max_dispatches.get().max(r.ops));
                r.clear();
            }
            self.end_encoder();
            c.commit();
            self.dispatch_count.set(self.dispatch_count.get() + 1);
            self.pending.borrow_mut().push_back(c);
            // Limit total outstanding batches. Resources remain retained until completion.
            if self.pending.borrow().len() >= self.queue_depth {
                let c = self.pending.borrow_mut().pop_front().unwrap();
                self.wait(c)?;
            }
        }
        Ok(())
    }
    pub(super) fn run(&self, f: impl FnOnce(&CommandBufferRef)) -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let mut rec = self.recording.borrow_mut();
            let (c, n) = rec.get_or_insert_with(|| (self.q.new_command_buffer().to_owned(), 0));
            f(c);
            *n += 1;
            self.run_count.set(self.run_count.get() + 1);
            let mut ready = *n >= self.batch_commands;
            if self.batch_byte_limit > 0 {
                let r = self.batch_resources.borrow();
                if !ready && r.limit_reached(self.batch_byte_limit) {
                    if r.bytes >= self.batch_byte_limit {
                        self.batch_byte_commits
                            .set(self.batch_byte_commits.get() + 1);
                    }
                    if r.ops >= 50 {
                        self.batch_ops_commits.set(self.batch_ops_commits.get() + 1);
                    }
                    ready = true;
                }
            }
            drop(rec);
            if ready {
                self.submit_recording()?;
            }
            self.sample();
            Ok(())
        })
    }
    pub(super) fn read(&self, b: &Buffer, n: usize) -> Result<Vec<f32>> {
        ensure!(
            n.checked_mul(std::mem::size_of::<f32>())
                .is_some_and(|bytes| bytes as u64 <= b.length()),
            "FP32 read exceeds Metal buffer"
        );
        self.flush()?;
        Ok(unsafe { std::slice::from_raw_parts(b.contents().cast::<f32>(), n).to_vec() })
    }
}
// Only GPU-produced tensors enter the arena. A lease is returned when all host
// Tensor aliases are gone. Previously enqueued GPU reads retain the resource;
// later writes on the same tracked queue are ordered after those reads.
#[derive(Default)]
struct TensorArena {
    pub(super) free: HashMap<u64, Vec<Buffer>>,
    pub(super) bytes: u64,
    pub(super) limit: u64,
    pub(super) hits: u64,
    pub(super) misses: u64,
}
impl TensorArena {
    pub(super) fn take(&mut self, n: u64) -> Option<Buffer> {
        let b = self.free.get_mut(&n).and_then(Vec::pop);
        if b.is_some() {
            self.bytes -= n;
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        b
    }
    pub(super) fn put(&mut self, b: Buffer) {
        let n = b.length();
        if n <= self.limit.saturating_sub(self.bytes) {
            self.bytes += n;
            self.free.entry(n).or_default().push(b);
        }
    }
    pub(super) fn clear(&mut self) {
        self.free.clear();
        self.bytes = 0;
    }
}
struct TensorLease {
    pub(super) b: Buffer,
    pub(super) arena: Weak<RefCell<TensorArena>>,
}
impl Drop for TensorLease {
    fn drop(&mut self) {
        if let Some(a) = self.arena.upgrade() {
            a.borrow_mut().put(self.b.clone());
        }
    }
}
#[derive(Clone)]
pub(super) struct TensorBuffer(Rc<TensorLease>);
impl TensorBuffer {
    pub(crate) fn is_unique(&self) -> bool {
        Rc::strong_count(&self.0) == 1
    }
    pub(crate) fn shared_buffer(&self) -> Buffer {
        self.0.b.clone()
    }
}
impl std::ops::Deref for TensorBuffer {
    type Target = Buffer;
    fn deref(&self) -> &Buffer {
        &self.0.b
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Precision {
    F16,
    F32,
}
impl Precision {
    pub(crate) fn from_half(half: bool) -> Self {
        if half {
            Self::F16
        } else {
            Self::F32
        }
    }
    fn bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub(crate) h: usize,
    pub(crate) w: usize,
    pub(crate) c: usize,
}
impl Shape {
    fn elements(self) -> Result<usize> {
        ensure!(self.h > 0 && self.w > 0 && self.c > 0, "empty activation");
        self.h
            .checked_mul(self.w)
            .and_then(|n| n.checked_mul(self.c))
            .filter(|&n| n <= u32::MAX as usize)
            .context("activation shape overflow")
    }
    fn bytes(self, precision: Precision) -> Result<usize> {
        self.elements()?
            .checked_mul(precision.bytes())
            .context("activation byte overflow")
    }
}
#[derive(Clone)]
pub(crate) struct Tensor {
    b: TensorBuffer,
    shape: Shape,
    precision: Precision,
}
impl std::ops::Deref for Tensor {
    type Target = Shape;
    fn deref(&self) -> &Shape {
        &self.shape
    }
}
impl Tensor {
    pub(crate) fn new(
        b: TensorBuffer,
        h: usize,
        w: usize,
        c: usize,
        precision: Precision,
    ) -> Result<Self> {
        let shape = Shape { h, w, c };
        ensure!(
            b.length() == shape.bytes(precision)? as u64,
            "activation shape/precision does not match buffer"
        );
        Ok(Self {
            b,
            shape,
            precision,
        })
    }
    pub(crate) fn n(&self) -> usize {
        self.h * self.w * self.c
    }
    pub(crate) fn buffer(&self) -> &TensorBuffer {
        &self.b
    }
    pub(crate) fn precision(&self) -> Precision {
        self.precision
    }
    pub(crate) fn require(&self, precision: Precision) -> Result<()> {
        ensure!(
            self.precision == precision,
            "expected {precision:?} activation, found {:?}",
            self.precision
        );
        Ok(())
    }
}
impl Gpu {
    pub(crate) fn activation(
        &self,
        h: usize,
        w: usize,
        c: usize,
        precision: Precision,
    ) -> Result<Tensor> {
        let shape = Shape { h, w, c };
        let b = self.tensor_alloc(shape.bytes(precision)?);
        Tensor::new(b, h, w, c, precision)
    }
    pub(crate) fn upload(&self, values: &[f32], h: usize, w: usize, c: usize) -> Result<Tensor> {
        ensure!(
            values.len() == (Shape { h, w, c }).elements()?,
            "activation input shape"
        );
        Tensor::new(
            self.tensor_data(crate::util::bytes(values)),
            h,
            w,
            c,
            Precision::F32,
        )
    }
    pub(crate) fn read_tensor(&self, t: &Tensor) -> Result<Vec<f32>> {
        t.require(Precision::F32)?;
        self.read(&t.b, t.n())
    }
}

#[cfg(test)]
mod hazard_tests {
    use super::*;
    #[test]
    fn activation_rejects_invalid_shape_and_precision() -> Result<()> {
        assert!((Shape {
            h: usize::MAX,
            w: 2,
            c: 1
        })
        .elements()
        .is_err());
        assert!((Shape { h: 0, w: 1, c: 1 }).elements().is_err());
        let g = Gpu::new(GpuConfig::default())?;
        let t = g.activation(1, 2, 3, Precision::F16)?;
        assert_eq!(t.b.length(), 12);
        assert_eq!(t.n(), 6);
        assert!(g.read_tensor(&t).is_err());
        assert!(Tensor::new(t.b.clone(), 1, 2, 3, Precision::F32).is_err());
        assert!(g.upload(&[0.; 5], 1, 2, 3).is_err());
        let x = g.upload(&[0., 1., 2., 3., 4., 5.], 1, 2, 3)?;
        assert_eq!(g.read_tensor(&x)?, vec![0., 1., 2., 3., 4., 5.]);
        Ok(())
    }
    #[test]
    fn read_rejects_out_of_bounds() -> Result<()> {
        let g = Gpu::new(GpuConfig::default())?;
        let b = g.data(&[0u8; 4]);
        assert_eq!(g.read(&b, 1)?, vec![0.]);
        assert!(g.read(&b, 2).is_err());
        assert!(g.read(&b, usize::MAX).is_err());
        Ok(())
    }
    #[test]
    fn unique_batch_resources_and_reset() {
        let mut r = BatchResources::default();
        r.add(1, 40);
        r.add(1, 40);
        r.add(2, 30);
        assert_eq!(r.bytes, 70);
        assert!(!r.limit_reached(71));
        assert!(r.limit_reached(70));
        r.ops = 50;
        assert!(r.limit_reached(1000));
        r.clear();
        assert_eq!(r.bytes, 0);
        assert_eq!(r.ops, 0);
        r.add(1, 40);
        assert_eq!(r.bytes, 40);
    }
    #[test]
    fn tracks_raw_war_waw_and_read_reuse() {
        let mut h = Hazards::default();
        h.remember(1, false);
        assert!(!h.conflicts(1, false));
        assert!(h.conflicts(1, true));
        h.remember(2, true);
        assert!(h.conflicts(2, false));
        assert!(h.conflicts(2, true));
        assert!(!h.conflicts(3, true));
        h.accesses.remove(&1);
        assert!(h.conflicts(2, false));
    }
    #[test]
    fn reads_metal_access_qualifiers() {
        let m = readonly_masks(METAL_SOURCE);
        assert_eq!(m["add_inplace"] & 3, 2);
        assert_eq!(m["ffn_geglu_vec_n64"] & 15, 7);
        assert_eq!(m.len(), KERNEL_NAMES.len());
        for &name in KERNEL_NAMES {
            assert!(m.contains_key(name), "missing signature: {name}");
        }
        assert_eq!(
            KERNEL_NAMES
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            KERNEL_NAMES.len()
        );
    }
}
