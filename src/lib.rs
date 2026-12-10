#![recursion_limit = "512"]
mod args;
mod attention;
mod cli;
mod config;
mod convolution;

mod diagnostics;
mod dispatch;
mod editing;
mod gpu;
mod lora;
mod metrics;

mod microbench;
mod model;
mod normalization;
mod output;
mod projection;
mod prompt;
mod render;
mod request;
mod sampling;
mod session;
mod state;
mod text;
mod transformer;
mod unet;
mod unet_server;
mod util;
mod vae;
mod weight_io;
mod weights;
mod winograd;

pub use lora::merge_lora;
pub use render::{Image, RenderEvent};
pub use sampling::{Sampler, Scheduler};
pub use session::{Checkpoint, Edit, Generation, Preset, Session, SessionConfig};

/// Run the command-line frontend.
pub fn run_cli() -> anyhow::Result<()> {
    cli::run()
}
