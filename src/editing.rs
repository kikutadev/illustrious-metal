//! Native-scale regions and masked latent/pixel composition.
use crate::vae;
use anyhow::{ensure, Result};
// Crop at native pixel scale, retaining a context margin around the mask.
// The crop is its own SDXL canvas; no resizing or full-frame GPU work.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Region {
    pub(crate) x: usize,
    pub(crate) y: usize,
    pub(crate) w: usize,
    pub(crate) h: usize,
}
impl Region {
    pub(crate) fn parse(s: &str, w: usize, h: usize) -> Result<Self> {
        let v = s
            .split(',')
            .map(str::parse::<usize>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        ensure!(v.len() == 4, "region x,y,width,height");
        let r = Self {
            x: v[0],
            y: v[1],
            w: v[2],
            h: v[3],
        };
        r.validate(w, h)?;
        Ok(r)
    }
    pub(crate) fn validate(&self, w: usize, h: usize) -> Result<()> {
        ensure!(
            self.w >= 256
                && self.h >= 256
                && self.w % 32 == 0
                && self.h % 32 == 0
                && self.x <= w
                && self.y <= h
                && self.w <= w - self.x
                && self.h <= h - self.y,
            "region must fit canvas and dimensions must be >=256 and divisible by 32"
        );
        Ok(())
    }
    pub(crate) fn crop<T: Copy>(&self, src: &[T], w: usize) -> Vec<T> {
        let mut dst = Vec::with_capacity(self.w * self.h * 3);
        for y in self.y..self.y + self.h {
            let i = (y * w + self.x) * 3;
            dst.extend_from_slice(&src[i..i + self.w * 3]);
        }
        dst
    }
    pub(crate) fn paste(&self, dst: &mut [u8], src: &[u8], w: usize) {
        for y in 0..self.h {
            let i = ((self.y + y) * w + self.x) * 3;
            dst[i..i + self.w * 3].copy_from_slice(&src[y * self.w * 3..(y + 1) * self.w * 3]);
        }
    }
    pub(crate) fn validate_mask(&self, src: &[f32], w: usize) -> Result<()> {
        for (i, rgb) in src.chunks_exact(3).enumerate() {
            let x = i % w;
            let y = i / w;
            if x <= self.x || y <= self.y || x >= self.x + self.w - 1 || y >= self.y + self.h - 1 {
                ensure!(
                    rgb.iter().all(|&v| v == -1.),
                    "region mask must be black outside crop and along its boundary"
                );
            }
        }
        Ok(())
    }
}
// White repaints; black retains. Area averaging at latent scale gives smooth masks.
pub(crate) struct Mask {
    pixel: Vec<f32>,
    latent: Vec<f32>,
}
impl Mask {
    pub(crate) fn load(path: &str, w: usize, h: usize) -> Result<Self> {
        let rgb = vae::read_png(path, w, h)?;
        Ok(Self::from_rgb(&rgb, w, h))
    }
    pub(crate) fn from_rgb(rgb: &[f32], w: usize, h: usize) -> Self {
        let pixel = rgb
            .chunks_exact(3)
            .map(|p| {
                if p[0] == p[1] && p[1] == p[2] {
                    (p[0] * 0.5 + 0.5).clamp(0., 1.)
                } else {
                    ((0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]) * 0.5 + 0.5).clamp(0., 1.)
                }
            })
            .collect::<Vec<_>>();
        let mut latent = Vec::with_capacity(w * h / 64);
        for y in 0..h / 8 {
            for x in 0..w / 8 {
                let mut sum = 0.;
                for dy in 0..8 {
                    for dx in 0..8 {
                        sum += pixel[(y * 8 + dy) * w + x * 8 + dx];
                    }
                }
                latent.push(sum / 64.);
            }
        }
        Self { pixel, latent }
    }
    pub(crate) fn pin(&self, x: &mut [f32], clean: &[f32], noise: &[f32], sigma: f32) {
        for (i, v) in x.iter_mut().enumerate() {
            let m = self.latent[i / 4];
            if m < 1. {
                let keep = clean[i] + noise[i] * sigma;
                *v = if m == 0. {
                    keep
                } else {
                    keep * (1. - m) + *v * m
                };
            }
        }
    }
    pub(crate) fn composite(&self, output: &mut [u8], original: &[f32]) {
        for (i, v) in output.iter_mut().enumerate() {
            let m = self.pixel[i / 3];
            let src = ((original[i] * 0.5 + 0.5) * 255.).round().clamp(0., 255.);
            *v = if m == 0. {
                src as u8
            } else if m == 1. {
                *v
            } else {
                (src * (1. - m) + *v as f32 * m).round() as u8
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn region_validation_and_composite() {
        assert!(Region::parse("0,0,256,256", 512, 512).is_ok());
        assert!(Region::parse("300,0,256,256", 512, 512).is_err());
        assert!(Region::parse("0,0,255,256", 512, 512).is_err());
        let r = Region {
            x: 1,
            y: 1,
            w: 2,
            h: 2,
        };
        let src: Vec<u8> = (0..48).collect();
        let crop = r.crop(&src, 4);
        assert_eq!(crop, [15, 16, 17, 18, 19, 20, 27, 28, 29, 30, 31, 32]);
        let mut dst = src.clone();
        r.paste(&mut dst, &[255; 12], 4);
        assert_eq!(r.crop(&dst, 4), [255; 12]);
        assert_eq!(&dst[..15], &src[..15]);
        assert_eq!(&dst[33..], &src[33..]);
        let mut m = vec![-1.; 48];
        assert!(r.validate_mask(&m, 4).is_ok());
        m[0] = 1.;
        assert!(r.validate_mask(&m, 4).is_err());
    }
    #[test]
    fn mask_pin_and_composite() {
        let m = Mask {
            pixel: vec![0., 1., 0.5],
            latent: vec![0., 1., 0.5],
        };
        let mut x = vec![4.; 12];
        m.pin(&mut x, &[1.; 12], &[2.; 12], 0.5);
        assert_eq!(&x[..4], &[2.; 4]);
        assert_eq!(&x[4..8], &[4.; 4]);
        assert_eq!(&x[8..], &[3.; 4]);
        let mut p = vec![200; 9];
        m.composite(&mut p, &[-1.; 9]);
        assert_eq!(p, vec![0, 0, 0, 200, 200, 200, 100, 100, 100]);
    }
}
