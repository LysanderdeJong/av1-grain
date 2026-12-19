//! Normal equations of the AR fit for one block, from exact integer sums.
//!
//! Every AR input is `source - denoised` at a fixed offset, minus the block's fitted plane at
//! that pixel. The plane is affine, so the per-pixel products expand into integer dot products
//! of shifted difference rows plus a closed-form correction per block. The integer part
//! vectorises; the old per-pixel f64 outer product did not.

use super::{INV_Q, util::DiffPlane};
use crate::util::{get_dbg, get_dbg_mut};

/// The co-located luma plane, for the extra chroma input.
pub(super) struct Alt<'a> {
    pub source: &'a [u16],
    pub denoised: &'a [u16],
    pub stride: usize,
    /// log2 chroma subsampling (x, y).
    pub dec: (usize, usize),
    pub plane: DiffPlane,
}

/// Block-local pixel window `[x0, x1) x [y0, y1)` the observations come from.
pub(super) struct Window {
    pub x0: usize,
    pub x1: usize,
    pub y0: usize,
    pub y1: usize,
}

/// One AR input: `scale * values - (alpha + beta * u + gamma * v)` at block-local `(u, v)`.
struct Input {
    start: usize,
    /// From fixed-point sample units to 8-bit codes.
    scale: f64,
    /// Values may exceed one 10-bit difference, so dot products need i64.
    wide: bool,
    alpha: f64,
    beta: f64,
    gamma: f64,
}

/// Fills the upper triangle of `a` (`n` x `n`) and `b` for the block's observations and returns
/// `(observations, residual_energy)`. `source` and `denoised` start at the plane's data origin.
#[allow(clippy::too_many_arguments)]
pub(super) fn block_equations(
    source: &[u16],
    denoised: &[u16],
    stride: usize,
    (x_o, y_o): (usize, usize),
    win: &Window,
    coords: &[[isize; 2]],
    plane: &DiffPlane,
    alt: Option<&Alt>,
    n: usize,
    a: &mut [f64],
    b: &mut [f64],
    values: &mut Vec<i16>,
) -> (usize, f64) {
    if win.x1 <= win.x0 || win.y1 <= win.y0 {
        return (0, 0f64);
    }
    let (w, h) = (win.x1 - win.x0, win.y1 - win.y0);
    let len = w * h;
    // Samples are 10-bit (8-bit codes x 4), so a tap difference is at most 1023 and a dot
    // product of two, at most 1023^2 per pixel, stays inside i32. The chroma luma term sums up
    // to four differences and takes the i64 path.
    debug_assert!(len <= 1024);
    // Every difference the taps reach, computed once: the window grown by the tap offsets.
    let taps = || coords.iter().chain(std::iter::once(&[0, 0]));
    let left = taps().map(|c| c[0]).min().unwrap_or(0);
    let right = taps().map(|c| c[0]).max().unwrap_or(0);
    let top = taps().map(|c| c[1]).min().unwrap_or(0);
    let bottom = taps().map(|c| c[1]).max().unwrap_or(0);
    let x_first = (x_o + win.x0) as isize + left;
    let y_first = (y_o + win.y0) as isize + top;
    let grown_w = (w as isize + right - left) as usize;
    let grown_h = (h as isize + bottom - top) as usize;
    values.clear();
    for y in 0..grown_h {
        let row = (y_first as usize + y) * stride + x_first as usize;
        let (s, d) = (
            get_dbg(source, row..row + grown_w),
            get_dbg(denoised, row..row + grown_w),
        );
        values.extend(
            s.iter()
                .zip(d)
                .map(|(&s, &d)| s.cast_signed() - d.cast_signed()),
        );
    }

    // Inputs: the AR taps, the luma term for chroma, then the target pixel last.
    let mut inputs = Vec::with_capacity(n + 1);
    for &[dx, dy] in taps() {
        if let Some(alt) = alt.filter(|_| inputs.len() == coords.len()) {
            inputs.push(alt_input(alt, (x_o, y_o), win, values));
        }
        let start = values.len();
        for y in 0..h {
            let row = (y as isize + dy - top) as usize * grown_w + (dx - left) as usize;
            values.extend_from_within(row..row + w);
        }
        inputs.push(Input {
            start,
            scale: INV_Q,
            wide: false,
            alpha: plane.at((x_o as isize + dx) as f64, (y_o as isize + dy) as f64),
            beta: plane.step(1, 0),
            gamma: plane.step(0, 1),
        });
    }
    debug_assert_eq!(inputs.len(), n + 1);

    // Per-input sums of value, value * u and value * v, as dot products with 1, u and v.
    let mut weights = Vec::with_capacity(3 * len);
    weights.resize(len, 1i16);
    for _ in win.y0..win.y1 {
        weights.extend((win.x0..win.x1).map(|u| u as i16));
    }
    for v in win.y0..win.y1 {
        weights.extend(std::iter::repeat_n(v as i16, w));
    }
    let (ones, rest) = weights.split_at(len);
    let (us, vs) = rest.split_at(len);
    let moments = inputs
        .iter()
        .map(|input| {
            let vals = get_dbg(values, input.start..input.start + len);
            [ones, us, vs].map(|weight| dot_any(vals, weight, input.wide) as f64 * input.scale)
        })
        .collect::<Vec<_>>();

    // Window sums of 1, u, v, u^2, u v, v^2.
    let sum_to = |end: usize| (end * end.saturating_sub(1) / 2) as f64;
    let sq_sum_to =
        |end: usize| (end.saturating_sub(1) * end * (2 * end).saturating_sub(1) / 6) as f64;
    let su1 = sum_to(win.x1) - sum_to(win.x0);
    let sv1 = sum_to(win.y1) - sum_to(win.y0);
    let suu1 = sq_sum_to(win.x1) - sq_sum_to(win.x0);
    let svv1 = sq_sum_to(win.y1) - sq_sum_to(win.y0);
    let (count, su, sv) = (len as f64, su1 * h as f64, sv1 * w as f64);
    let (suu, svv, suv) = (suu1 * h as f64, svv1 * w as f64, su1 * sv1);

    // Integer dot products of every input pair (upper triangle), four at a time where both
    // sides take the i32 path: one load of `p` feeds four products.
    let m = n + 1;
    let vals = |input: &Input| get_dbg(values, input.start..input.start + len);
    let mut dots = vec![0i64; m * m];
    for (i, p) in inputs.iter().enumerate() {
        let mut j = i;
        while j < m {
            let quad = get_dbg(&inputs, j..m.min(j + 4));
            if !p.wide && quad.len() == 4 && quad.iter().all(|q| !q.wide) {
                let products = dot4(vals(p), [0, 1, 2, 3].map(|k| vals(get_dbg(quad, k))));
                for (k, product) in products.into_iter().enumerate() {
                    *get_dbg_mut(&mut dots, i * m + j + k) = i64::from(product);
                }
                j += 4;
            } else {
                let q = get_dbg(&inputs, j);
                *get_dbg_mut(&mut dots, i * m + j) = dot_any(vals(p), vals(q), p.wide || q.wide);
                j += 1;
            }
        }
    }

    let product = |i: usize, j: usize| {
        let (p, q) = (get_dbg(&inputs, i), get_dbg(&inputs, j));
        let dot = *get_dbg(&dots, i * m + j);
        let [ps, psu, psv] = *get_dbg(&moments, i);
        let [qs, qsu, qsv] = *get_dbg(&moments, j);
        let plane_plane = p.alpha * q.alpha * count
            + (p.alpha * q.beta + p.beta * q.alpha) * su
            + (p.alpha * q.gamma + p.gamma * q.alpha) * sv
            + p.beta * q.beta * suu
            + (p.beta * q.gamma + p.gamma * q.beta) * suv
            + p.gamma * q.gamma * svv;
        dot as f64 * p.scale * q.scale
            - (q.alpha * ps + q.beta * psu + q.gamma * psv)
            - (p.alpha * qs + p.beta * qsu + p.gamma * qsv)
            + plane_plane
    };

    for i in 0..n {
        for j in i..n {
            *get_dbg_mut(a, i * n + j) += product(i, j);
        }
        *get_dbg_mut(b, i) += product(i, n);
    }
    (len, product(n, n))
}

/// The chroma luma term: mean co-located luma difference minus the luma block's plane.
fn alt_input(alt: &Alt, (x_o, y_o): (usize, usize), win: &Window, values: &mut Vec<i16>) -> Input {
    let start = values.len();
    let (sx, sy) = (1usize << alt.dec.0, 1usize << alt.dec.1);
    let w = win.x1 - win.x0;
    for y in win.y0..win.y1 {
        let row_start = values.len();
        values.resize(row_start + w, 0);
        for dy in 0..sy {
            let row = ((y_o + y) * sy + dy) * alt.stride + (x_o + win.x0) * sx;
            let source = get_dbg(alt.source, row..row + w * sx);
            let denoised = get_dbg(alt.denoised, row..row + w * sx);
            let pixels = source.chunks_exact(sx).zip(denoised.chunks_exact(sx));
            for (sum, (s, d)) in get_dbg_mut(values, row_start..).iter_mut().zip(pixels) {
                for (&s, &d) in s.iter().zip(d) {
                    *sum += s.cast_signed() - d.cast_signed();
                }
            }
        }
    }
    let (half_x, half_y) = (0.5f64 * alt.dec.0 as f64, 0.5f64 * alt.dec.1 as f64);
    Input {
        start,
        scale: INV_Q / (sx * sy) as f64,
        wide: true,
        alpha: alt
            .plane
            .at((x_o * sx) as f64 + half_x, (y_o * sy) as f64 + half_y),
        beta: alt.plane.step(sx as isize, 0),
        gamma: alt.plane.step(0, sy as isize),
    }
}

/// Integer dot product: the i32 SIMD path when the caller's bound allows it, else i64.
fn dot_any(a: &[i16], b: &[i16], wide: bool) -> i64 {
    if wide {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| i64::from(x) * i64::from(y))
            .sum()
    } else {
        i64::from(dot(a, b))
    }
}

/// Four integer dot products of `a` with each of `b`; the caller keeps every sum inside i32.
fn dot4(a: &[i16], b: [&[i16]; 4]) -> [i32; 4] {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was just checked.
        return unsafe { dot4_avx2(a, b) };
    }
    b.map(|b| dot(a, b))
}

/// [`dot4`] with AVX2: 16 lanes, `a` loaded once per step for all four products.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dot4_avx2(a: &[i16], b: [&[i16]; 4]) -> [i32; 4] {
    use std::arch::x86_64::{
        __m256i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_shuffle_epi32, _mm256_add_epi32,
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_setzero_si256,
    };

    let len = b.iter().fold(a.len(), |len, b| len.min(b.len()));
    let split = len - len % 16;
    let mut acc = [_mm256_setzero_si256(); 4];
    for i in (0..split).step_by(16) {
        // SAFETY: `i + 16 <= split <= len` for `a` and every `b`.
        unsafe {
            let x = _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>());
            for (acc, b) in acc.iter_mut().zip(b) {
                let y = _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>());
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(x, y));
            }
        }
    }
    let tail = get_dbg(a, split..len);
    [0, 1, 2, 3].map(|k| {
        let acc = *get_dbg(&acc, k);
        let mut sum = _mm_add_epi32(
            _mm256_castsi256_si128(acc),
            _mm256_extracti128_si256::<1>(acc),
        );
        sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b0100_1110>(sum));
        sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b1011_0001>(sum));
        let b_tail = get_dbg(get_dbg(&b, k), split..len);
        tail.iter()
            .zip(b_tail)
            .fold(_mm_cvtsi128_si32(sum), |total, (x, y)| {
                total + i32::from(*x) * i32::from(*y)
            })
    })
}

/// Integer dot product; the caller keeps the sum inside i32.
#[cfg(target_arch = "x86_64")]
pub(super) fn dot(a: &[i16], b: &[i16]) -> i32 {
    use std::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_cvtsi128_si32, _mm_loadu_si128, _mm_madd_epi16,
        _mm_setzero_si128, _mm_shuffle_epi32,
    };

    let len = a.len().min(b.len());
    let split = len - len % 8;
    // SAFETY: SSE2 is part of the x86_64 baseline, and every 8-lane load stays below `split`.
    let mut total = unsafe {
        let mut acc = _mm_setzero_si128();
        for i in (0..split).step_by(8) {
            let x = _mm_loadu_si128(a.as_ptr().add(i).cast::<__m128i>());
            let y = _mm_loadu_si128(b.as_ptr().add(i).cast::<__m128i>());
            acc = _mm_add_epi32(acc, _mm_madd_epi16(x, y));
        }
        acc = _mm_add_epi32(acc, _mm_shuffle_epi32::<0b0100_1110>(acc));
        acc = _mm_add_epi32(acc, _mm_shuffle_epi32::<0b1011_0001>(acc));
        _mm_cvtsi128_si32(acc)
    };
    for (x, y) in get_dbg(a, split..len).iter().zip(get_dbg(b, split..len)) {
        total += i32::from(*x) * i32::from(*y);
    }
    total
}

/// Integer dot product; the caller keeps the sum inside i32.
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn dot(a: &[i16], b: &[i16]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::{dot, dot4};

    #[test]
    fn four_way_dot_products_match_the_scalar_sums() {
        let mut seed = 0x2545_f491_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 2047) as i16 - 1023
        };
        for len in [0, 1, 7, 15, 16, 17, 31, 33, 169, 754, 1024] {
            let mut v = || {
                std::iter::repeat_with(&mut next)
                    .take(len)
                    .collect::<Vec<i16>>()
            };
            let (a, b) = (v(), [v(), v(), v(), v()]);
            let scalar = |b: &[i16]| -> i32 {
                a.iter()
                    .zip(b)
                    .map(|(&x, &y)| i32::from(x) * i32::from(y))
                    .sum()
            };
            let want = b.each_ref().map(|b| scalar(b));
            assert_eq!(dot4(&a, b.each_ref().map(Vec::as_slice)), want, "len {len}");
            assert_eq!(dot(&a, &b[0]), want[0], "len {len}");
        }
    }
}
