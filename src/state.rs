//! Mutable inference state. A model's checkpoint and kernel settings are independent of this state.
use crate::gpu::Tensor;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

pub(crate) struct InferenceState {
    pub(crate) deep_feature: RefCell<Option<Tensor>>,
    pub(crate) deep_reuse: Cell<bool>,
    pub(crate) deep_enabled: Cell<bool>,
    pub(crate) spatial_cache: RefCell<HashMap<String, Tensor>>,
    pub(crate) spatial_cache_mode: Cell<u8>,
    pub(crate) ffn_cache_mode: Cell<u8>,
    pub(crate) ffn_merge_group: Cell<usize>,
    pub(crate) ffn_merge_rows: Cell<u64>,
    pub(crate) spatial_inputs: RefCell<HashMap<String, Tensor>>,
    pub(crate) spatial_threshold: Cell<f32>,
    pub(crate) spatial_decisions: RefCell<Vec<serde_json::Value>>,
    pub(crate) batch: Cell<usize>,
    pub(crate) conditioning_size: Cell<Option<[usize; 6]>>,
    pub(crate) kv_cache: RefCell<HashMap<(String, u64), (Tensor, Tensor)>>,
    pub(crate) context_id: Cell<u64>,
    // Only used by the external predictor, whose context IDs are exact-match slots.
    pub(crate) external_context: RefCell<HashMap<u64, Tensor>>,
    pub(crate) external_adm: RefCell<HashMap<u64, (Vec<f32>, Tensor)>>,
    pub(crate) external_adm_hits: Cell<u64>,
}

impl Default for InferenceState {
    fn default() -> Self {
        Self {
            deep_feature: RefCell::new(None),
            deep_reuse: Cell::new(false),
            deep_enabled: Cell::new(false),
            spatial_cache: RefCell::new(HashMap::new()),
            spatial_cache_mode: Cell::new(0),
            ffn_cache_mode: Cell::new(0),
            ffn_merge_group: Cell::new(0),
            ffn_merge_rows: Cell::new(0),
            spatial_inputs: RefCell::new(HashMap::new()),
            spatial_threshold: Cell::new(0.),
            spatial_decisions: RefCell::new(Vec::new()),
            batch: Cell::new(1),
            conditioning_size: Cell::new(None),
            kv_cache: RefCell::new(HashMap::new()),
            context_id: Cell::new(0),
            external_context: RefCell::new(HashMap::new()),
            external_adm: RefCell::new(HashMap::new()),
            external_adm_hits: Cell::new(0),
        }
    }
}
