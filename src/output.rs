//! CLI artifact writer. The inference library has no implicit output files.
use crate::{
    render::{Image, RenderEvent},
    util::bytes,
};
use anyhow::Result;
use serde_json::json;
use std::{fs, time::Instant};

impl Image {
    /// Write RGB8 PNG to a caller-selected destination.
    pub fn write_png(&self, writer: impl std::io::Write) -> Result<()> {
        anyhow::ensure!(
            self.rgb.len() == self.width * self.height * 3,
            "RGB image was not decoded"
        );
        let mut e = png::Encoder::new(writer, self.width as u32, self.height as u32);
        e.set_color(png::ColorType::Rgb);
        e.set_depth(png::BitDepth::Eight);
        e.write_header()?.write_image_data(&self.rgb)?;
        Ok(())
    }
}
pub(crate) struct FileOutput<'a> {
    prefix: &'a str,
}
impl<'a> FileOutput<'a> {
    pub(crate) fn new(prefix: &'a str) -> Self {
        Self { prefix }
    }
    pub(crate) fn event(&self, event: RenderEvent<'_>) -> Result<()> {
        let prefix = self.prefix;
        match event {
            RenderEvent::InitialNoise(v) => fs::write(format!("{prefix}-initial.f32"), bytes(v))?,
            RenderEvent::Latent { values, .. } => {
                fs::write(format!("{prefix}-latent.f32"), bytes(values))?
            }
            RenderEvent::Progress {
                step,
                total,
                seconds,
                submitted_only,
                metrics,
            } => {
                fs::write(
                    format!("{prefix}.json"),
                    serde_json::to_vec_pretty(metrics)?,
                )?;
                eprintln!(
                    "step {step}/{total} {seconds:.3}s{}",
                    if submitted_only { " (submitted)" } else { "" }
                );
            }
        }
        Ok(())
    }
    pub(crate) fn finish(&self, mut image: Image, start: Instant) -> Result<()> {
        let prefix = self.prefix;
        let t = Instant::now();
        let png_bytes = if image.rgb.is_empty() {
            0
        } else {
            let f = fs::File::create(format!("{prefix}.png"))?;
            image.write_png(f)?;
            fs::metadata(format!("{prefix}.png"))?.len()
        };
        let r = &mut image.metrics;
        r["save_seconds"] =
            json!(r["pixel_conversion_seconds"].as_f64().unwrap_or(0.) + t.elapsed().as_secs_f64());
        r["png_bytes"] = json!(png_bytes);
        r["total_seconds"] = json!(start.elapsed().as_secs_f64());
        r["rss_peak_bytes"] = json!(crate::util::rss());
        r["physical_footprint_lifetime_peak_bytes"] = json!(crate::util::footprint());
        fs::write(format!("{prefix}.json"), serde_json::to_vec_pretty(r)?)?;
        println!("{r}");
        Ok(())
    }
}
