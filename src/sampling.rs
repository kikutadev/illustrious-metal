//! GPU-resident FP32 latent and scheduler. Scalar schedule and RNG stay on CPU.
use crate::gpu::{Gpu, Precision, Tensor};
use crate::util::{bytes, size};
use anyhow::{bail, ensure, Result};
use metal::Buffer;
use std::fs;

pub(super) struct GpuSampler<'a> {
    g: &'a Gpu,
    latent: Tensor,
    previous: Buffer,
    nonfinite: Buffer,
}
impl<'a> GpuSampler<'a> {
    pub fn new(g: &'a Gpu, x: &[f32], h: usize, w: usize) -> Result<Self> {
        Ok(Self {
            g,
            latent: g.upload(x, h, w, 4)?,
            previous: g.data(&vec![0; x.len() * 4]),
            nonfinite: g.data(&[0; 4]),
        })
    }
    pub fn normalized(&self, inv: f32) -> Result<Tensor> {
        let x = &self.latent;
        let y = self.g.activation(x.h, x.w, x.c, Precision::F32)?;
        self.g.run(|cmd| {
            self.g.encode(
                cmd,
                "sampler_normalize",
                &[x.buffer(), y.buffer()],
                &[x.n() as u32, inv.to_bits()],
                size(x.n(), 1),
                256,
                false,
            )
        })?;
        Ok(y)
    }
    // neg offset selects the second half of batched CFG output or a separate buffer.
    pub fn update(
        &mut self,
        pos: &Tensor,
        neg: Option<(&Tensor, usize)>,
        scale: f32,
        sampler: Sampler,
        s: f32,
        target: f32,
        prev_sigma: Option<f32>,
        random: Option<&[f32]>,
    ) -> Result<()> {
        pos.require(Precision::F32)?;
        if let Some((t, _)) = neg {
            t.require(Precision::F32)?;
        }
        let n = self.latent.n();
        let (neg, offset, guided) = match neg {
            Some((t, o)) => (t, o, 1),
            None => (pos, 0, 0),
        };
        ensure!(
            pos.n() >= n && offset.checked_add(n).is_some_and(|end| end <= neg.n()),
            "sampler prediction shape"
        );
        ensure!(
            sampler != Sampler::EulerAncestral || target == 0. || random.is_some(),
            "ancestral noise required"
        );
        let (mode, delta, up, ratio, weight) = match sampler {
            Sampler::Dpmpp2m => (1, 0., 0., target / s, dpmpp_weight(s, target, prev_sigma)),
            Sampler::Euler => (0, target - s, 0., 0., 0.),
            Sampler::EulerAncestral => {
                let up = target
                    .min((target * target * (s * s - target * target).max(0.) / (s * s)).sqrt());
                let down = (target * target - up * up).max(0.).sqrt();
                (2, down - s, up, 0., 0.)
            }
        };
        let noise = if let Some(z) = random {
            ensure!(z.len() == n, "sampler noise length");
            self.g.data(bytes(z))
        } else {
            self.g.data(&[0; 4])
        };
        let p = [
            n as u32,
            guided,
            mode,
            scale.to_bits(),
            s.to_bits(),
            delta.to_bits(),
            up.to_bits(),
            ratio.to_bits(),
            weight.to_bits(),
            random.is_some() as u32,
        ];
        self.g.run(|cmd| {
            self.g.encode_offsets(
                cmd,
                "sampler_update",
                &[
                    self.latent.buffer(),
                    pos.buffer(),
                    neg.buffer(),
                    &self.previous,
                    &noise,
                    &self.nonfinite,
                ],
                &[0, 0, offset * 4, 0, 0, 0],
                &p,
                size(n, 1),
                256,
                false,
            )
        })
    }
    // Only checkpoints fence; every queued update records nonfinite values.
    pub fn check(&self) -> Result<&[f32]> {
        self.g.flush()?;
        ensure!(
            unsafe { *self.nonfinite.contents().cast::<u32>() } == 0,
            "nonfinite GPU latent in a submitted step"
        );
        let v = unsafe {
            std::slice::from_raw_parts(
                self.latent.buffer().contents().cast::<f32>(),
                self.latent.n(),
            )
        };
        ensure!(v.iter().all(|v| v.is_finite()), "nonfinite GPU latent");
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gpu_updates_and_reports_nonfinite_at_checkpoint() -> Result<()> {
        let g = Gpu::new(crate::gpu::GpuConfig {
            queue_depth: 2,
            batch_commands: 4,
            shared_encoder: true,
            ..Default::default()
        })?;
        let x = [1.25f32, -2., 0.1, -0.25];
        let p = [0.12f32, 0.5, -0.33, 0.01];
        let u = [0.03f32, -0.7, 0.42, 0.6];
        let tensor = |v: &[f32]| g.upload(v, 1, v.len() / 4, 4);
        let batch = tensor(&[p, u].concat())?;
        let mut gs = GpuSampler::new(&g, &x, 1, 1)?;
        let mut expected = x;
        for (s, t) in [(1.0f32, 0.7f32), (0.7, 0.)] {
            gs.update(
                &batch,
                Some((&batch, 4)),
                6.,
                Sampler::Euler,
                s,
                t,
                None,
                None,
            )?;
            for j in 0..4 {
                let e = u[j] + 6. * (p[j] - u[j]);
                expected[j] += e * (t - s);
            }
        }
        assert_eq!(gs.check()?, expected);
        let bad = tensor(&[f32::INFINITY, 0., 0., 0.])?;
        gs.update(&bad, None, 1., Sampler::Euler, 1., 0., None, None)?;
        assert!(gs.check().is_err());
        Ok(())
    }
}

pub(crate) struct Rng(pub(crate) u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        (((x >> 11) as f64) + 0.5) / 9007199254740992.
    }
    pub(crate) fn noise(&mut self, n: usize) -> Vec<f32> {
        let mut x = Vec::with_capacity(n);
        while x.len() < n {
            let r = (-2. * self.uniform().ln()).sqrt();
            let t = std::f64::consts::TAU * self.uniform();
            x.push((r * t.cos()) as f32);
            if x.len() < n {
                x.push((r * t.sin()) as f32);
            }
        }
        x
    }
}
pub(crate) fn normal(steps: usize) -> (Vec<f32>, Vec<f32>) {
    let mut a = 1f64;
    let mut log = Vec::with_capacity(1000);
    for i in 0..1000 {
        let b =
            (0.00085f64.sqrt() + (0.012f64.sqrt() - 0.00085f64.sqrt()) * i as f64 / 999.).powi(2);
        a *= 1. - b;
        log.push(((1. - a) / a).sqrt().ln() as f32);
    }
    let mut sigmas = Vec::new();
    let mut times = Vec::new();
    for i in 0..steps {
        let t = 999. * (1. - i as f32 / (steps - 1).max(1) as f32);
        let lo = t.floor() as usize;
        let hi = t.ceil() as usize;
        let w = t - lo as f32;
        let l = log[lo] * (1. - w) + log[hi] * w;
        sigmas.push(l.exp());
        times.push(if (l - log[lo]).abs() <= (l - log[hi]).abs() {
            lo as f32
        } else {
            hi as f32
        });
    }
    sigmas.push(0.);
    (sigmas, times)
}
pub(crate) fn trailing(steps: usize) -> (Vec<f32>, Vec<f32>) {
    let (train, _) = normal(1000);
    let times: Vec<f32> = (0..steps)
        .map(|i| ((1000. - i as f64 * 1000. / steps as f64).round_ties_even() - 1.) as f32)
        .collect();
    let mut sigmas: Vec<f32> = times.iter().map(|&t| train[999 - t as usize]).collect();
    sigmas.push(0.);
    (sigmas, times)
}
pub(crate) fn karras(steps: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut train, _) = normal(1000);
    train.pop();
    let hi = (train[0] as f64).powf(1. / 7.);
    let lo = (*train.last().unwrap() as f64).powf(1. / 7.);
    let mut sigmas = Vec::with_capacity(steps + 1);
    let mut times = Vec::with_capacity(steps);
    for i in 0..steps {
        let sigma = (hi + (lo - hi) * i as f64 / (steps - 1) as f64).powi(7) as f32;
        let t = train
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                ((a.ln() - sigma.ln()).abs()).total_cmp(&(b.ln() - sigma.ln()).abs())
            })
            .unwrap()
            .0;
        sigmas.push(sigma);
        times.push((999 - t) as f32);
    }
    sigmas.push(0.);
    (sigmas, times)
}
// SDXL AYS reference sigma knots (NVIDIA, 2024); independently
// interpolate in log-sigma space and select nearest training timestep.
// The published 10-step list includes a terminal nonzero endpoint; our
// solver needs one evaluation per requested step and an explicit zero.
pub(crate) fn ays(steps: usize) -> (Vec<f32>, Vec<f32>) {
    const KNOTS: [f64; 11] = [
        14.615, 6.315, 3.771, 2.181, 1.342, 0.862, 0.555, 0.380, 0.234, 0.113, 0.029,
    ];
    let (mut train, _) = normal(1000);
    train.pop();
    let mut sigmas = Vec::with_capacity(steps + 1);
    let mut times = Vec::with_capacity(steps);
    for i in 0..steps {
        let pos = i as f64 * 10. / (steps - 1).max(1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let f = pos - lo as f64;
        let sigma = (KNOTS[lo].ln() * (1. - f) + KNOTS[hi].ln() * f).exp() as f32;
        let t = train
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                ((a.ln() - sigma.ln()).abs()).total_cmp(&(b.ln() - sigma.ln()).abs())
            })
            .unwrap()
            .0;
        sigmas.push(sigma);
        times.push((999 - t) as f32);
    }
    sigmas.push(0.);
    (sigmas, times)
}
// One model evaluation per step. Use the preceding denoised estimate for
// second-order integration, and first-order at the endpoints.
fn dpmpp_weight(s: f32, target: f32, prev_sigma: Option<f32>) -> f32 {
    if target > 0. {
        prev_sigma
            .map(|p| 0.5 * (s / target).ln() / (p / s).ln())
            .unwrap_or(0.)
    } else {
        0.
    }
}
pub(crate) fn dpmpp_update(
    x: &mut [f32],
    eps: &[f32],
    s: f32,
    target: f32,
    prev_sigma: Option<f32>,
    previous: &mut Option<Vec<f32>>,
) {
    let denoised: Vec<f32> = x.iter().zip(eps).map(|(v, e)| v - s * e).collect();
    let ratio = target / s;
    let w = dpmpp_weight(s, target, prev_sigma);
    for j in 0..x.len() {
        let d = denoised[j]
            + if w == 0. {
                0.
            } else {
                w * (denoised[j] - previous.as_ref().unwrap()[j])
            };
        x[j] = ratio * x[j] + (1. - ratio) * d;
    }
    *previous = Some(denoised);
}
pub(crate) fn load_schedule(path: &str, steps: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let j: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
    struct Schedule {
        sigmas: Vec<f32>,
        timesteps: Vec<f32>,
    }
    let s = Schedule {
        sigmas: serde_json::from_value(j["sigmas"].clone())?,
        timesteps: serde_json::from_value(j["timesteps"].clone())?,
    };
    ensure!(
        s.sigmas.len() == steps + 1 && s.timesteps.len() == steps,
        "schedule length"
    );
    ensure!(
        s.sigmas.last() == Some(&0.)
            && s.sigmas.iter().all(|x| x.is_finite() && *x >= 0.)
            && s.sigmas.windows(2).all(|w| w[0] > w[1]),
        "invalid sigma schedule"
    );
    ensure!(
        s.timesteps
            .iter()
            .all(|t| t.is_finite() && *t >= 0. && *t <= 999.)
            && s.timesteps.windows(2).all(|w| w[0] >= w[1]),
        "invalid timestep schedule"
    );
    Ok((s.sigmas, s.timesteps))
}

#[cfg(test)]
mod cpu_tests {
    use super::*;

    #[test]
    fn trailing4() {
        let (s, t) = trailing(4);
        assert_eq!(t, [999., 749., 499., 249.]);
        assert_eq!(s.len(), 5);
        assert_eq!(s[4], 0.);
        assert!(s.windows(2).all(|x| x[0] > x[1]));
    }
    #[test]
    fn ays_schedule() {
        for n in [2, 8, 9, 10, 15, 30] {
            let (s, t) = ays(n);
            assert_eq!(s.len(), n + 1);
            assert_eq!(t.len(), n);
            assert_eq!(s[n], 0.);
            assert!(s.windows(2).all(|w| w[0] > w[1]));
            assert!(t.windows(2).all(|w| w[0] >= w[1]));
            assert_eq!(t[0], 999.);
            assert_eq!(t[n - 1], 0.);
        }
    }
    #[test]
    fn dpmpp_constant_denoised() {
        let mut x = vec![9.];
        let mut prev = None;
        for (i, (s, t)) in [(4., 2.), (2., 1.), (1., 0.)].into_iter().enumerate() {
            let eps = vec![(x[0] - 1.) / s];
            dpmpp_update(
                &mut x,
                &eps,
                s,
                t,
                if i > 0 { Some(s * 2.) } else { None },
                &mut prev,
            );
            assert!((x[0] - (1. + 2. * t)).abs() < 1e-5);
        }
        let (s, t) = karras(10);
        assert!(s.windows(2).all(|w| w[0] > w[1]));
        assert!(t.windows(2).all(|w| w[0] >= w[1]));
        assert_eq!(s.len(), 11);
    }
    #[test]
    fn schedule() {
        let (s, t) = normal(15);
        assert_eq!(s.len(), 16);
        assert_eq!(t[0], 999.);
        assert_eq!(t[14], 0.);
        assert!(s.windows(2).all(|x| x[0] > x[1]));
        assert!((s[0] - 14.6146).abs() < 0.001);
    }
    #[test]
    fn deterministic() {
        let mut a = Rng(5);
        let mut b = Rng(5);
        assert_eq!(a.noise(101), b.noise(101));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampler {
    Euler,
    EulerAncestral,
    Dpmpp2m,
}
impl Sampler {
    pub(crate) fn parse(s: &str) -> Result<Self> {
        match s {
            "euler" => Ok(Self::Euler),
            "euler_ancestral" => Ok(Self::EulerAncestral),
            "dpmpp_2m" => Ok(Self::Dpmpp2m),
            _ => bail!("unknown sampler {s}"),
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Euler => "euler",
            Self::EulerAncestral => "euler_ancestral",
            Self::Dpmpp2m => "dpmpp_2m",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheduler {
    Normal,
    Karras,
    Ays,
    Trailing,
}
impl Scheduler {
    pub(crate) fn parse(s: &str) -> Result<Self> {
        match s {
            "normal" => Ok(Self::Normal),
            "karras" => Ok(Self::Karras),
            "ays" => Ok(Self::Ays),
            "trailing" => Ok(Self::Trailing),
            _ => bail!("unknown scheduler {s}"),
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Karras => "karras",
            Self::Ays => "ays",
            Self::Trailing => "trailing",
        }
    }
    pub(crate) fn schedule(self, steps: usize) -> (Vec<f32>, Vec<f32>) {
        match self {
            Self::Normal => normal(steps),
            Self::Karras => karras(steps),
            Self::Ays => ays(steps),
            Self::Trailing => trailing(steps),
        }
    }
}
