//! Second stage of flat-block selection (shot-encoder #435): drop blocks whose removed signal
//! persists from frame to frame.
//!
//! A flat denoised block can still hide texture the denoiser removed (fabric, hair, sand,
//! halos at edges); the estimator would learn it as grain. Film grain is independent from frame
//! to frame, so for each spectral bin of a grain block, `r = P_t / (P_t + P_{t-1})` is uniform
//! on (0, 1) whatever the grain's spectrum (coarse, anisotropic, level-dependent): the
//! power-weighted mean of `|r - 1/2|` is 1/4. Removed structure keeps its power spectrum from
//! frame to frame (also when it moves), so the statistic drops towards 0.
//!
//! A block is kept only when the same block was flat in the previous frame and the statistic
//! stays above [`MIN_SPECTRAL_CHANGE`]. Motion and cuts make spectra differ, which keeps blocks:
//! the filter fails towards the unfiltered estimate.

use rayon::prelude::*;
use v_frame::plane::Plane;

const B: usize = 32;
const N: usize = B * B;
/// Grain gives 0.25 (1st percentile 0.20 for coarse AR grain at the stability limit), removed
/// texture about 0.08.
const MIN_SPECTRAL_CHANGE: f64 = 0.15;

type Spectrum = Box<[f32; N]>;

pub(super) struct PersistenceFilter {
    /// Residual power spectra of the previous frame's flat blocks.
    prev: Vec<Option<Spectrum>>,
    twiddles: [(f64, f64); B / 2],
}

impl PersistenceFilter {
    pub(super) fn new() -> Self {
        Self {
            prev: Vec::new(),
            twiddles: std::array::from_fn(|k| {
                let a = -std::f64::consts::TAU * k as f64 / B as f64;
                (a.cos(), a.sin())
            }),
        }
    }

    /// Clear the flag of every block in `flat` (255 = flat, indexed like `FlatBlockFinder::run`)
    /// that has no previous spectrum or whose residual persists. Returns the flat count left.
    pub(super) fn apply(
        &mut self,
        source: &Plane<u16>,
        denoised: &Plane<u16>,
        flat: &mut [u8],
    ) -> usize {
        let blocks_w = source.width().div_ceil(B);
        let full = |index: usize| {
            let (bx, by) = (index % blocks_w, index / blocks_w);
            (bx + 1) * B <= source.width() && (by + 1) * B <= source.height()
        };
        let spectra: Vec<Option<Spectrum>> = flat
            .par_iter()
            .enumerate()
            .map(|(index, &f)| {
                (f != 0 && full(index))
                    .then(|| self.spectrum(source, denoised, index % blocks_w, index / blocks_w))
            })
            .collect();
        if self.prev.len() != flat.len() {
            self.prev = (0..flat.len()).map(|_| None).collect();
        }
        for ((f, cur), prev) in flat.iter_mut().zip(&spectra).zip(&self.prev) {
            let keep = match (cur, prev) {
                (Some(cur), Some(prev)) => spectral_change(prev, cur) >= MIN_SPECTRAL_CHANGE,
                _ => false,
            };
            if !keep {
                *f = 0;
            }
        }
        self.prev = spectra;
        flat.iter().filter(|&&f| f != 0).count()
    }

    /// Power spectrum of the block's residual after removing its best-fit plane.
    fn spectrum(
        &self,
        source: &Plane<u16>,
        denoised: &Plane<u16>,
        bx: usize,
        by: usize,
    ) -> Spectrum {
        let mut re = [0f64; N];
        for (y, (s, d)) in source
            .rows()
            .zip(denoised.rows())
            .skip(by * B)
            .take(B)
            .enumerate()
        {
            for (x, (&s, &d)) in s[bx * B..(bx + 1) * B]
                .iter()
                .zip(&d[bx * B..(bx + 1) * B])
                .enumerate()
            {
                re[y * B + x] = f64::from(s) - f64::from(d);
            }
        }
        detrend(&mut re);
        let mut im = [0f64; N];
        for row in 0..B {
            self.fft(
                &mut re[row * B..(row + 1) * B],
                &mut im[row * B..(row + 1) * B],
                1,
            );
        }
        for col in 0..B {
            self.fft(&mut re[col..], &mut im[col..], B);
        }
        let mut out = Box::new([0f32; N]);
        for ((o, r), i) in out.iter_mut().zip(&re).zip(&im) {
            *o = r.mul_add(*r, i * i) as f32;
        }
        out
    }

    /// In-place radix-2 FFT of the `B` values at `stride` steps.
    fn fft(&self, re: &mut [f64], im: &mut [f64], stride: usize) {
        let at = |i: usize| i * stride;
        let bits = B.trailing_zeros();
        for i in 0..B {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if j > i {
                re.swap(at(i), at(j));
                im.swap(at(i), at(j));
            }
        }
        let mut len = 2;
        while len <= B {
            let step = B / len;
            for start in (0..B).step_by(len) {
                for k in 0..len / 2 {
                    let (wr, wi) = self.twiddles[k * step];
                    let (a, b) = (at(start + k), at(start + k + len / 2));
                    let tr = wr.mul_add(re[b], -wi * im[b]);
                    let ti = wr.mul_add(im[b], wi * re[b]);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
    }
}

/// Remove the least-squares plane `a + b x + c y` from a block.
fn detrend(block: &mut [f64; N]) {
    let centre = (B as f64 - 1.0) / 2.0;
    let c = |i: usize| i as f64 - centre;
    let ss = B as f64 * (0..B).map(|i| c(i) * c(i)).sum::<f64>();
    let (mut mean, mut gx, mut gy) = (0f64, 0f64, 0f64);
    for (i, &v) in block.iter().enumerate() {
        mean += v;
        gx += v * c(i % B);
        gy += v * c(i / B);
    }
    let (mean, gx, gy) = (mean / N as f64, gx / ss, gy / ss);
    for (i, v) in block.iter_mut().enumerate() {
        *v -= gy.mul_add(c(i / B), gx.mul_add(c(i % B), mean));
    }
}

/// Power-weighted mean of `|P_cur / (P_prev + P_cur) - 1/2|` over the non-DC bins.
fn spectral_change(prev: &[f32; N], cur: &[f32; N]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (&p, &c) in prev.iter().zip(cur).skip(1) {
        let w = f64::from(p) + f64::from(c);
        if w > 0.0 {
            num += (f64::from(c) - w / 2.0).abs();
            den += w;
        }
    }
    if den > 0.0 { num / den } else { 0.5 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_the_direct_transform() {
        let filter = PersistenceFilter::new();
        let x: Vec<f64> = (0..B).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect();
        let (mut re, mut im) = (x.clone(), vec![0f64; B]);
        filter.fft(&mut re, &mut im, 1);
        for k in 0..B {
            let (mut dr, mut di) = (0f64, 0f64);
            for (n, &v) in x.iter().enumerate() {
                let a = -std::f64::consts::TAU * (k * n) as f64 / B as f64;
                dr += v * a.cos();
                di += v * a.sin();
            }
            assert!(
                (re[k] - dr).abs() < 1e-9 && (im[k] - di).abs() < 1e-9,
                "bin {k}"
            );
        }
    }

    #[test]
    fn detrend_removes_planes_only() {
        let mut block = [0f64; N];
        for (i, v) in block.iter_mut().enumerate() {
            *v = 3.0 + 0.5 * (i % B) as f64 - 0.25 * (i / B) as f64;
        }
        detrend(&mut block);
        assert!(block.iter().all(|v| v.abs() < 1e-9));
    }
}
