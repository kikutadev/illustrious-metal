//! Model execution: immutable settings, checkpoint store and independent inference state.
use crate::{config::ModelOptions, gpu::Gpu, state::InferenceState, weights::WeightStore};

pub(crate) struct Model<'a> {
    pub(crate) g: &'a Gpu,
    pub(crate) options: &'a ModelOptions,
    pub(crate) weights: &'a WeightStore<'a>,
    pub(crate) state: InferenceState,
}

impl<'a> Model<'a> {
    pub(crate) fn new(g: &'a Gpu, options: &'a ModelOptions, weights: &'a WeightStore<'a>) -> Self {
        Self {
            g,
            options,
            weights,
            state: InferenceState::default(),
        }
    }
}
