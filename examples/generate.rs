//! Minimal library consumer for an unmodified SDXL checkpoint.
use anyhow::{ensure, Result};
use illustrious_metal::{
    Checkpoint, Generation, Preset, Sampler, Scheduler, Session, SessionConfig,
};
use std::{fs, io::Write};

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    ensure!(
        a.len() == 5 || a.len() == 6,
        "generate CHECKPOINT TOKENIZER_DIR OUTPUT_PREFIX PROMPT [INITIAL_NOISE]"
    );
    // SAFETY: the input checkpoint must remain immutable during this process.
    let checkpoint = unsafe { Checkpoint::open(&a[1])? };
    let config = SessionConfig::new(Preset::Stream)?.direct_reads(4, 256)?;
    let mut session = Session::new(&checkpoint, config)?;
    let mut request = Generation::new(&a[4], &a[2], 1024, 1536);
    request.steps = 10;
    request.cfg = 6.;
    request.seed = 607312;
    request.sampler = Sampler::Dpmpp2m;
    request.scheduler = Scheduler::Karras;
    request.initial_noise = a.get(5).cloned();
    let image = session.generate(&request)?;
    image.write_png(fs::File::create(format!("{}.png", a[3]))?)?;
    let mut f = std::io::BufWriter::new(fs::File::create(format!("{}-latent.f32", a[3]))?);
    for value in &image.latent {
        f.write_all(&value.to_le_bytes())?;
    }
    f.flush()?;
    println!("{}", image.metrics);
    Ok(())
}
