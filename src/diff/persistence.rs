//! Second stage of flat-block selection (shot-encoder #435): drop blocks whose removed signal
//! persists from frame to frame.
//!
//! A flat denoised block can still hide texture the denoiser removed (fabric, hair, sand,
//! halos at edges); the estimator would learn it as grain. Film grain is independent from frame
//! to frame. If a bin's power is exponentially distributed (Gaussian grain) and independent
//! between the two frames with the same mean, `r = P_t / (P_t + P_{t-1})` is uniform on (0, 1)
//! and the power-weighted mean of `|r - 1/2|` is 1/4, for any stationary grain spectrum.
//! Temporally correlated grain, temporal denoising, changing grain strength or non-Gaussian
//! grain can lower it. A duplicated frame only drops the blocks of that one comparison; the
//! transitions between distinct frames still qualify. Grain frozen for a whole shot never
//! qualifies: it can't be told apart from fixed-pattern noise or removed texture, so the shot
//! gives no estimate and inherits. Removed structure keeps its power spectrum from frame to
//! frame (also when it moves), so the statistic drops towards 0.
//!
//! A block is kept only when the same block was flat in the previous frame of the same shot and
//! the statistic stays above [`MIN_SPECTRAL_CHANGE`]. History resets at shot boundaries and when
//! the block grid changes, so a shot's first frame never qualifies by differing from another
//! shot; a one-frame shot gives no estimate and inherits the previous shot's grain. Motion and
//! undetected cuts make spectra differ, which keeps blocks: the filter fails towards the
//! unfiltered estimate.

// The FFT indexes fixed-size `B`x`B` arrays with computed offsets; an out-of-range index is a
// bug the spectrum test catches, not an input condition.
#![allow(clippy::indexing_slicing)]

use rayon::prelude::*;
use v_frame::plane::Plane;

const B: usize = super::BLOCK_SIZE;
const N: usize = B * B;
/// Columns kept of the real input's Hermitian spectrum: 0..=B/2.
const HALF: usize = B / 2 + 1;
/// Spectrum length per block.
const S: usize = HALF * B;
/// An empirical classification threshold, not a physical bound: on synthetic and Dune (2021)
/// footage, independent grain scored about 0.25 (1st percentile 0.20 for coarse AR grain at the
/// stability limit) and removed texture about 0.08.
const MIN_SPECTRAL_CHANGE: f32 = 0.15;

pub(super) struct PersistenceFilter {
    /// Residual power spectra of this and the previous frame's flat blocks, `S` per block; a
    /// block without one is marked in `*_valid`. Reused, so frames don't allocate.
    cur: Vec<f32>,
    cur_valid: Vec<bool>,
    prev: Vec<f32>,
    prev_valid: Vec<bool>,
    /// Block grid (columns, rows) the spectra were taken on.
    grid: (usize, usize),
    twiddles: [(f32, f32); B / 2],
}

impl PersistenceFilter {
    pub(super) fn new() -> Self {
        Self {
            cur: Vec::new(),
            cur_valid: Vec::new(),
            prev: Vec::new(),
            prev_valid: Vec::new(),
            grid: (0, 0),
            twiddles: std::array::from_fn(|k| {
                let a = -std::f64::consts::TAU * k as f64 / B as f64;
                (a.cos() as f32, a.sin() as f32)
            }),
        }
    }

    /// Forget the previous frame's spectra (a shot boundary); keeps the buffers.
    pub(super) fn reset(&mut self) {
        self.prev_valid.fill(false);
    }

    /// Clear the flag of every block in `flat` (255 = flat, indexed like `FlatBlockFinder::run`)
    /// that has no previous spectrum or whose residual persists. Returns the flat count left.
    pub(super) fn apply(
        &mut self,
        source: &Plane<u16>,
        denoised: &Plane<u16>,
        flat: &mut [u8],
    ) -> usize {
        let blocks = flat.len();
        let grid = (source.width().div_ceil(B), source.height().div_ceil(B));
        if self.grid != grid || self.prev_valid.len() != blocks {
            self.grid = grid;
            self.prev = vec![0.0; blocks * S];
            self.prev_valid = vec![false; blocks];
            self.cur = vec![0.0; blocks * S];
            self.cur_valid = vec![false; blocks];
        }
        let blocks_w = grid.0;
        let (width, height) = (source.width(), source.height());
        let twiddles = &self.twiddles;
        self.cur
            .par_chunks_exact_mut(S)
            .zip(self.cur_valid.par_iter_mut())
            .zip(flat.par_iter())
            .enumerate()
            .for_each(|(index, ((out, valid), &f))| {
                let (bx, by) = (index % blocks_w, index / blocks_w);
                *valid = f != 0 && (bx + 1) * B <= width && (by + 1) * B <= height;
                if *valid {
                    spectrum(twiddles, source, denoised, bx, by, out);
                }
            });
        let (cur, prev) = (&self.cur, &self.prev);
        flat.par_iter_mut()
            .zip(self.cur_valid.par_iter().zip(self.prev_valid.par_iter()))
            .enumerate()
            .for_each(|(index, (f, (&c, &p)))| {
                let block = index * S..(index + 1) * S;
                if !(c
                    && p
                    && spectral_change(&prev[block.clone()], &cur[block]) >= MIN_SPECTRAL_CHANGE)
                {
                    *f = 0;
                }
            });
        std::mem::swap(&mut self.cur, &mut self.prev);
        std::mem::swap(&mut self.cur_valid, &mut self.prev_valid);
        flat.iter().filter(|&&f| f != 0).count()
    }
}

/// Half power spectrum (`HALF` columns x `B` rows) of the block's residual after removing its
/// best-fit plane.
fn spectrum(
    twiddles: &[(f32, f32); B / 2],
    source: &Plane<u16>,
    denoised: &Plane<u16>,
    bx: usize,
    by: usize,
    out: &mut [f32],
) {
    let mut block = [0f32; N];
    fn row(plane: &Plane<u16>, bx: usize, y: usize) -> &[u16] {
        let g = plane.geometry();
        let start = g.data_origin() + y * g.stride() + bx * B;
        &plane.data()[start..start + B]
    }
    for (y, out) in block.as_chunks_mut::<B>().0.iter_mut().enumerate() {
        let y = by * B + y;
        for ((o, &s), &d) in out
            .iter_mut()
            .zip(row(source, bx, y))
            .zip(row(denoised, bx, y))
        {
            *o = f32::from(s) - f32::from(d);
        }
    }
    detrend(&mut block);
    // Rows: two real rows per complex FFT (row 2p real, 2p+1 imaginary), laid out
    // `[x][pair]` so each butterfly runs over all pairs at once.
    let (mut zr, mut zi) = ([0f32; N / 2], [0f32; N / 2]);
    for pair in 0..B / 2 {
        for x in 0..B {
            zr[x * (B / 2) + pair] = block[2 * pair * B + x];
            zi[x * (B / 2) + pair] = block[(2 * pair + 1) * B + x];
        }
    }
    fft_columns(twiddles, &mut zr, &mut zi, B / 2);
    // Split by Hermitian symmetry into `[y][k]`, columns 0..HALF.
    let (mut re, mut im) = ([0f32; S], [0f32; S]);
    for k in 0..HALF {
        let n = (B - k) % B;
        for pair in 0..B / 2 {
            let (zk, zn) = (k * (B / 2) + pair, n * (B / 2) + pair);
            re[2 * pair * HALF + k] = f32::midpoint(zr[zk], zr[zn]);
            im[2 * pair * HALF + k] = (zi[zk] - zi[zn]) / 2.0;
            re[(2 * pair + 1) * HALF + k] = f32::midpoint(zi[zk], zi[zn]);
            im[(2 * pair + 1) * HALF + k] = (zr[zn] - zr[zk]) / 2.0;
        }
    }
    fft_columns(twiddles, &mut re, &mut im, HALF);
    for ((o, r), i) in out.iter_mut().zip(&re).zip(&im) {
        *o = r * r + i * i;
    }
}

/// In-place radix-2 FFT along the first axis (length `B`) of `width` interleaved columns:
/// element `(i, c)` sits at `i * width + c`.
fn fft_columns(twiddles: &[(f32, f32); B / 2], re: &mut [f32], im: &mut [f32], width: usize) {
    let bits = B.trailing_zeros();
    for i in 0..B {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            for c in 0..width {
                re.swap(i * width + c, j * width + c);
                im.swap(i * width + c, j * width + c);
            }
        }
    }
    let mut len = 2;
    while len <= B {
        let step = B / len;
        for start in (0..B).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = twiddles[k * step];
                let (a, b) = ((start + k) * width, (start + k + len / 2) * width);
                let (re_a, re_b) = re.split_at_mut(b);
                let (im_a, im_b) = im.split_at_mut(b);
                for (((ra, ia), rb), ib) in re_a[a..a + width]
                    .iter_mut()
                    .zip(&mut im_a[a..a + width])
                    .zip(&mut re_b[..width])
                    .zip(&mut im_b[..width])
                {
                    let tr = wr * *rb - wi * *ib;
                    let ti = wr * *ib + wi * *rb;
                    *rb = *ra - tr;
                    *ib = *ia - ti;
                    *ra += tr;
                    *ia += ti;
                }
            }
        }
        len *= 2;
    }
}

/// Remove the least-squares plane `a + b x + c y` from a block.
fn detrend(block: &mut [f32; N]) {
    let centre = (B as f32 - 1.0) / 2.0;
    let c = |i: usize| i as f32 - centre;
    let ss = B as f32 * (0..B).map(|i| c(i) * c(i)).sum::<f32>();
    let (mut mean, mut gx, mut gy) = (0f32, 0f32, 0f32);
    for (i, &v) in block.iter().enumerate() {
        mean += v;
        gx += v * c(i % B);
        gy += v * c(i / B);
    }
    let (mean, gx, gy) = (mean / N as f32, gx / ss, gy / ss);
    for (i, v) in block.iter_mut().enumerate() {
        *v -= gy * c(i / B) + gx * c(i % B) + mean;
    }
}

/// Power-weighted mean of `|P_cur / (P_prev + P_cur) - 1/2|` over the non-DC bins.
fn spectral_change(prev: &[f32], cur: &[f32]) -> f32 {
    let (mut num, mut den) = (0f32, 0f32);
    for (&p, &c) in prev.iter().zip(cur).skip(1) {
        let w = p + c;
        if w > 0.0 {
            num += (c - w / 2.0).abs();
            den += w;
        }
    }
    if den > 0.0 { num / den } else { 0.5 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn twiddles() -> [(f32, f32); B / 2] {
        PersistenceFilter::new().twiddles
    }

    /// Flat denoised plane at 512 and a source with independent noise per call.
    fn noisy(w: usize, h: usize, seed: &mut u64) -> (Plane<u16>, Plane<u16>) {
        let build = || {
            v_frame::frame::FrameBuilder::new(
                w,
                h,
                v_frame::chroma::ChromaSubsampling::Monochrome,
                10,
            )
            .build::<u16>()
            .expect("frame")
            .y_plane
        };
        let mut source = build();
        let mut denoised = build();
        let values: Vec<u16> = std::iter::repeat_with(|| {
            *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            500 + (*seed >> 60) as u16
        })
        .take(w * h)
        .collect();
        source.copy_from_slice(&values).expect("size");
        denoised.copy_from_slice(&vec![507; w * h]).expect("size");
        (source, denoised)
    }

    /// 16x8 and 8x16 blocks: same count, different grid. The first frame at the new size has
    /// no history, the second does.
    #[test]
    fn grid_change_with_equal_block_count_drops_history() {
        let mut filter = PersistenceFilter::new();
        let mut seed = 1;
        let mut kept = |w: usize, h: usize| {
            let (s, d) = noisy(w, h, &mut seed);
            filter.apply(&s, &d, &mut [255; 128])
        };
        assert_eq!(kept(512, 256), 0);
        assert_eq!(kept(512, 256), 128);
        assert_eq!(kept(256, 512), 0);
        assert_eq!(kept(256, 512), 128);
    }

    #[test]
    fn reset_drops_history() {
        let mut filter = PersistenceFilter::new();
        let mut seed = 2;
        for expected in [0, 128] {
            let (s, d) = noisy(512, 256, &mut seed);
            assert_eq!(filter.apply(&s, &d, &mut [255; 128]), expected);
        }
        filter.reset();
        let (s, d) = noisy(512, 256, &mut seed);
        assert_eq!(filter.apply(&s, &d, &mut [255; 128]), 0);
    }

    #[test]
    fn half_spectrum_matches_the_direct_transform() {
        let mut block = [0f32; N];
        for (i, v) in block.iter_mut().enumerate() {
            *v = ((i * 7919 + 13) % 23) as f32 - 11.0;
        }
        let mut expected = [0f32; N];
        expected.copy_from_slice(&block);
        detrend(&mut expected);
        let mut source = v_frame::frame::FrameBuilder::new(
            B,
            B,
            v_frame::chroma::ChromaSubsampling::Monochrome,
            10,
        )
        .build::<u16>()
        .expect("frame");
        let denoised = source.clone();
        let base = denoised.y_plane.pixels().next().unwrap_or(0);
        let values: Vec<u16> = block
            .iter()
            .map(|&v| (f32::from(base) + 512.0 + v) as u16)
            .collect();
        source.y_plane.copy_from_slice(&values).expect("size");
        let mut den = source.y_plane.clone();
        den.copy_from_slice(&vec![512u16 + base; N]).expect("size");
        let mut out = [0f32; S];
        spectrum(&twiddles(), &source.y_plane, &den, 0, 0, &mut out);
        for v in 0..B {
            for u in 0..HALF {
                let (mut r, mut i) = (0f64, 0f64);
                for (n, &x) in expected.iter().enumerate() {
                    let a = -std::f64::consts::TAU * ((u * (n % B)) as f64 + (v * (n / B)) as f64)
                        / B as f64;
                    r += f64::from(x) * a.cos();
                    i += f64::from(x) * a.sin();
                }
                let want = r * r + i * i;
                let got = f64::from(out[v * HALF + u]);
                assert!(
                    (got - want).abs() <= 1e-3 * want.max(1.0),
                    "({u}, {v}): {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn detrend_removes_planes_only() {
        let mut block = [0f32; N];
        for (i, v) in block.iter_mut().enumerate() {
            *v = 3.0 + 0.5 * (i % B) as f32 - 0.25 * (i / B) as f32;
        }
        detrend(&mut block);
        assert!(block.iter().all(|v| v.abs() < 1e-4));
    }
}
