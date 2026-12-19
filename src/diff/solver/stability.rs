//! Whether an AR grain filter is safe to synthesise.
//!
//! `sum(|c|) < 1` guarantees stability but is far from necessary: real film grain fits mixed-sign
//! filters with an absolute sum of 2-3.5 that are stable and look right. Shrinking those to the
//! sum rule made every grain finer than the film. It is not sufficient either: a stable AR(1)
//! of 0.94 still amplifies 2.9x and decays over 16+ pixels. So for the lag-3 layout the impulse
//! response decides, run through the same raster-order recursion AV1 synthesis uses (same-row
//! taps included): it must stay bounded, compact and free of the low-frequency energy that
//! synthesises as blotches. Other layouts keep the sum rule.

use super::NOISE_MODEL_LAG;

/// Below this absolute coefficient sum a filter of an unknown layout is accepted.
const MAX_ABS_SUM: f64 = 0.95f64;
/// Rows of impulse response simulated below the impulse.
const ROWS: usize = 32;
/// Columns simulated, centred on the impulse.
const COLS: usize = 64;
/// Output std over input std. Film grain fits measure 1.2-1.6; a near-unit AR(1) 4.
const MAX_GAIN: f64 = 2.5f64;
/// Share of the response energy outside the first `ROWS / 2` rows and the central `COLS / 2`
/// columns. Stable grain filters decay within a few pixels; near-unstable ones do not.
const MAX_TAIL: f64 = 0.01f64;
/// Share of the variance that survives an 8x8 box average (white noise: 1/64). Film grain fits
/// measure 0.03-0.07; a blotchy 2D filter with taps 0.49/0.49 measures about 0.5.
const MAX_LOW_SHARE: f64 = 0.25f64;
const BOX: usize = 8;
/// Shrink step for a filter that fails the checks.
const SHRINK: f64 = 0.9f64;
/// More steps than any finite filter needs (0.9^400 is below 1e-18); then white noise.
const MAX_SHRINK_STEPS: usize = 400;

/// The `(dy, dx)` of each AR tap, in the order the coefficients are stored.
fn taps() -> impl Iterator<Item = (isize, isize)> {
    let lag = NOISE_MODEL_LAG as isize;
    (-lag..=0).flat_map(move |dy| {
        let max_dx = if dy == 0 { -1 } else { lag };
        (-lag..=max_dx).map(move |dx| (dy, dx))
    })
}

/// Fraction of the AR template's std that survives AV1's clipping of luma grain (#442): the
/// decoder builds a 73x82 template from Gaussian noise (std 32 in 8-bit grain units), runs the
/// AR filter in integer arithmetic and clips every value to [-128, 127], so the clipped values
/// feed back. A strong filter loses strength that the linear gain doesn't predict. Measured on
/// a fixed pseudo-random template set over the region dav1d samples (rows and columns 9..72);
/// 1 when nothing reaches the bounds, below 1 otherwise. `coeffs` are the emitted luma taps in
/// real units, `shift` the AR coefficient shift.
// ponytail: luma only. Chroma templates add the luma coupling before clipping; their gains and
// strengths are small enough not to clip in practice.
#[must_use]
#[allow(
    clippy::indexing_slicing,
    reason = "fixed 73x82 template; taps reach at most 3 rows up and 3 columns sideways"
)]
pub(super) fn template_clip(coeffs: &[f64], shift: u8) -> f64 {
    const H: usize = 73;
    const W: usize = 82;
    const TEMPLATES: usize = 16;
    let taps: Vec<((isize, isize), i64)> = taps()
        .zip(coeffs)
        .map(|(t, &c)| (t, (c * f64::from(1u16 << shift)).round() as i64))
        .filter(|&(_, c)| c != 0)
        .collect();
    if taps.is_empty() {
        return 1.0;
    }
    let round = 1i64 << (shift - 1);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut uniform = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let (mut clipped, mut free) = ([0f64; 2], [0f64; 2]);
    for _ in 0..TEMPLATES {
        let noise: Vec<i64> = std::iter::repeat_with(|| {
            let g =
                (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos() * 512.0;
            (g.round() as i64) >> 4
        })
        .take(H * W)
        .collect();
        for (clip, acc) in [(true, &mut clipped), (false, &mut free)] {
            let mut g = noise.clone();
            for y in 3..H {
                for x in 3..W - 3 {
                    let sum: i64 = taps
                        .iter()
                        .map(|&((dy, dx), c)| {
                            c * g[(y as isize + dy) as usize * W + (x as isize + dx) as usize]
                        })
                        .sum();
                    let v = g[y * W + x] + ((sum + round) >> shift);
                    g[y * W + x] = if clip { v.clamp(-128, 127) } else { v };
                }
            }
            for y in 9..72 {
                for &v in &g[y * W + 9..y * W + 72] {
                    acc[0] += v as f64;
                    acc[1] += (v * v) as f64;
                }
            }
        }
    }
    let n = (TEMPLATES * 63 * 63) as f64;
    let std = |[s, ss]: [f64; 2]| (ss / n - (s / n).powi(2)).max(0.0).sqrt();
    if std(free) > 0.0 {
        std(clipped) / std(free)
    } else {
        1.0
    }
}

fn tap_count() -> usize {
    taps().count()
}

/// Whether the measured response is within every limit.
#[must_use]
pub(super) fn within_limits(m: &Metrics) -> bool {
    m.gain <= MAX_GAIN && m.tail <= MAX_TAIL && m.low_share <= MAX_LOW_SHARE
}

/// Whether synthesising with `coeffs` gives bounded, compact, non-blotchy grain.
#[must_use]
pub(super) fn acceptable(coeffs: &[f64]) -> bool {
    if coeffs.iter().any(|c| !c.is_finite()) {
        return false;
    }
    if coeffs.len() != tap_count() {
        return coeffs.iter().map(|c| c.abs()).sum::<f64>() < MAX_ABS_SUM;
    }
    impulse_metrics(coeffs).is_some_and(|m| within_limits(&m))
}

/// One shrink step, shared by the float fit and the quantized table filters.
pub(super) fn shrink(coeffs: &mut [f64]) {
    for c in coeffs.iter_mut() {
        *c *= SHRINK;
    }
}

/// Shrinks `coeffs` in 10% steps until [`acceptable`]; non-finite coefficients become white
/// noise (all zero). Returns whether anything changed and, for the lag-3 layout, the metrics of
/// the final filter.
pub(super) fn stabilize(coeffs: &mut [f64]) -> (bool, Option<Metrics>) {
    if coeffs.iter().any(|c| !c.is_finite()) {
        coeffs.fill(0.0);
        return (true, impulse_metrics(coeffs));
    }
    let mut changed = false;
    for _ in 0..MAX_SHRINK_STEPS {
        if coeffs.len() == tap_count() {
            if let Some(m) = impulse_metrics(coeffs).filter(within_limits) {
                return (changed, Some(m));
            }
        } else if acceptable(coeffs) {
            return (changed, None);
        }
        shrink(coeffs);
        changed = true;
    }
    coeffs.fill(0.0);
    (true, impulse_metrics(coeffs))
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Metrics {
    pub gain: f64,
    pub tail: f64,
    pub low_share: f64,
}

/// Gain, tail share and low-frequency share of the filter's impulse response, or `None` when it
/// grows without bound inside the simulated window.
#[must_use]
pub(super) fn impulse_metrics(coeffs: &[f64]) -> Option<Metrics> {
    const LIMIT: f64 = 1.0e6f64;
    if coeffs.len() != tap_count() {
        return None;
    }
    let lag = NOISE_MODEL_LAG;
    let width = COLS + 2 * lag;
    let mut h = vec![0f64; (ROWS + lag) * width];
    let taps: Vec<(isize, isize, f64)> = taps()
        .zip(coeffs.iter().copied())
        .filter(|&(_, c)| c != 0.0)
        .map(|((dy, dx), c)| (dy, dx, c))
        .collect();
    let (y0, x0) = (lag, lag + COLS / 2);
    for y in lag..ROWS + lag {
        for x in lag..COLS + lag {
            let mut v = if (y, x) == (y0, x0) { 1.0 } else { 0.0 };
            for &(dy, dx, c) in &taps {
                let yy = y.checked_add_signed(dy)?;
                let xx = x.checked_add_signed(dx)?;
                v += c * h.get(yy * width + xx)?;
            }
            if !v.is_finite() || v.abs() > LIMIT {
                return None;
            }
            *h.get_mut(y * width + x)? = v;
        }
    }

    let at = |y: usize, x: usize| h.get((y + lag) * width + x + lag).copied().unwrap_or(0.0);
    let mut energy = 0f64;
    let mut core = 0f64;
    for y in 0..ROWS {
        for x in 0..COLS {
            let e = at(y, x) * at(y, x);
            energy += e;
            if y < ROWS / 2 && x.abs_diff(COLS / 2) < COLS / 4 {
                core += e;
            }
        }
    }
    if energy <= 0.0 {
        return None;
    }

    // Every 8x8 window that overlaps the response, via an integral image over a zero border.
    let (ph, pw) = (ROWS + 2 * BOX, COLS + 2 * BOX);
    let mut integral = vec![0f64; (ph + 1) * (pw + 1)];
    for y in 0..ph {
        let mut row = 0f64;
        for x in 0..pw {
            let inside = (BOX..ROWS + BOX).contains(&y) && (BOX..COLS + BOX).contains(&x);
            row += if inside { at(y - BOX, x - BOX) } else { 0.0 };
            let above = integral.get(y * (pw + 1) + x + 1).copied().unwrap_or(0.0);
            *integral.get_mut((y + 1) * (pw + 1) + x + 1)? = above + row;
        }
    }
    let sum = |y: usize, x: usize| integral.get(y * (pw + 1) + x).copied().unwrap_or(0.0);
    let mut low = 0f64;
    for y in 0..=ph - BOX {
        for x in 0..=pw - BOX {
            let s = sum(y + BOX, x + BOX) - sum(y, x + BOX) - sum(y + BOX, x) + sum(y, x);
            let mean = s / (BOX * BOX) as f64;
            low += mean * mean;
        }
    }

    Some(Metrics {
        gain: energy.sqrt(),
        tail: 1.0 - core / energy,
        low_share: low / energy,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_GAIN, MAX_LOW_SHARE, MAX_TAIL, acceptable, impulse_metrics, stabilize, tap_count, taps,
        template_clip,
    };

    fn filter(set: &[((isize, isize), f64)]) -> Vec<f64> {
        taps()
            .map(|t| set.iter().find(|(o, _)| *o == t).map_or(0.0, |(_, c)| *c))
            .collect()
    }

    const LEFT: (isize, isize) = (0, -1);
    const LEFT2: (isize, isize) = (0, -2);
    const TOP: (isize, isize) = (-1, 0);
    const TOP_LEFT: (isize, isize) = (-1, -1);

    /// Least-squares lag-3 fit to the film grain of Dune (2021) 4K at 2500 s (10-bit residual).
    const DUNE_2500: [f64; 24] = [
        0.0504, -0.0743, 0.0400, 0.0068, 0.1067, -0.0802, 0.0392, -0.0785, 0.1000, 0.0121, -0.1516,
        -0.2021, 0.1424, -0.0777, 0.0294, 0.0372, -0.2922, 0.5914, 0.1435, -0.0999, 0.0505, 0.0640,
        -0.2461, 0.6439,
    ];

    #[test]
    fn tap_layout_matches_the_noise_model() {
        assert_eq!(tap_count(), 24);
        assert_eq!(taps().last(), Some(LEFT));
        assert_eq!(taps().next(), Some((-3, -3)));
    }

    #[test]
    fn white_noise_measures_unit_gain_and_white_low_share() {
        let m = impulse_metrics(&filter(&[])).expect("bounded");
        assert!((m.gain - 1.0).abs() < 1e-12, "{m:?}");
        assert!(m.tail.abs() < 1e-12, "{m:?}");
        assert!((m.low_share - 1.0 / 64.0).abs() < 1e-12, "{m:?}");
    }

    /// Independent of `acceptable`: the final filter's own response is within every limit.
    fn assert_within_limits(c: &[f64], what: &str) {
        let m = impulse_metrics(c).unwrap_or_else(|| panic!("{what}: response grows: {c:?}"));
        assert!(m.gain <= MAX_GAIN, "{what}: gain {m:?}");
        assert!(m.tail <= MAX_TAIL, "{what}: tail {m:?}");
        assert!(m.low_share <= MAX_LOW_SHARE, "{what}: low share {m:?}");
    }

    #[test]
    fn film_grain_fit_is_kept_whole() {
        let mut c = DUNE_2500.to_vec();
        let abs_sum: f64 = c.iter().map(|x| x.abs()).sum();
        assert!(
            abs_sum > 3.0,
            "the fit is far above the old 0.95 rule: {abs_sum}"
        );
        let (changed, metrics) = stabilize(&mut c);
        assert!(!changed);
        let m = metrics.expect("lag-3 layout has metrics");
        assert!(m.gain < 1.7 && m.tail < 1e-3 && m.low_share < 0.1, "{m:?}");
        assert_eq!(c, DUNE_2500.to_vec());
    }

    #[test]
    fn stable_mixed_sign_filters_above_the_sum_rule_are_kept() {
        // Poles at |z| = 0.707: stable although sum(|c|) = 1.7.
        assert!(acceptable(&filter(&[(LEFT, 1.2), (LEFT2, -0.5)])));
        // Separable 0.7 x 0.7: sum(|c|) = 1.89.
        assert!(acceptable(&filter(&[
            (LEFT, 0.7),
            (TOP, 0.7),
            (TOP_LEFT, -0.49)
        ])));
    }

    #[test]
    fn filters_below_the_sum_rule_still_need_a_good_response() {
        // Stable, but amplifies 2.9x and decays over 16+ pixels: streaks.
        assert!(!acceptable(&filter(&[(LEFT, 0.94)])));
        // Stable, but 31% of the variance is low frequency: blotches.
        assert!(!acceptable(&filter(&[(LEFT, 0.47), (TOP, 0.47)])));
    }

    #[test]
    fn blotchy_near_unit_and_unstable_filters_are_rejected() {
        assert!(!acceptable(&filter(&[(LEFT, 0.49), (TOP, 0.49)])));
        assert!(!acceptable(&filter(&[(LEFT, 0.97)])));
        assert!(!acceptable(&filter(&[(LEFT, 1.05)])));
        assert!(!acceptable(&filter(&[(LEFT, 0.6), (TOP, 0.6)])));
        assert!(!acceptable(&filter(&[(LEFT, f64::NAN)])));
    }

    /// #442: white or weak filters never reach AV1's template bounds; a strong horizontal
    /// AR(1) does, and loses strength through the clipped values it feeds back.
    #[test]
    fn template_clipping_takes_strength_from_strong_filters_only() {
        let mut coeffs = [0f64; 24];
        assert_eq!(template_clip(&coeffs, 7), 1.0);
        coeffs[23] = 0.3;
        assert!(template_clip(&coeffs, 7) > 0.999);
        coeffs[23] = 0.88;
        let strong = template_clip(&coeffs, 7);
        assert!((0.85..0.97).contains(&strong), "{strong}");
        assert_eq!(template_clip(&coeffs, 7), strong, "deterministic");
    }

    #[test]
    fn rejected_filters_shrink_until_their_response_is_within_limits() {
        for set in [
            vec![(LEFT, 0.94)],
            vec![(LEFT, 0.97)],
            vec![(LEFT, 1.05)],
            vec![(LEFT, 0.47), (TOP, 0.47)],
            vec![(LEFT, 0.49), (TOP, 0.49)],
            vec![(LEFT, 0.6), (TOP, 0.6)],
        ] {
            let mut c = filter(&set);
            let (changed, metrics) = stabilize(&mut c);
            assert!(changed, "{set:?}");
            assert_within_limits(&c, &format!("{set:?}"));
            let m = metrics.expect("lag-3 layout has metrics");
            assert_eq!(Some(m.gain), impulse_metrics(&c).map(|x| x.gain));
        }
        let mut nan = filter(&[(LEFT, f64::NAN)]);
        assert!(stabilize(&mut nan).0);
        assert!(nan.iter().all(|c| *c == 0.0));
    }

    #[test]
    fn unknown_layouts_keep_the_sum_rule() {
        assert!(acceptable(&[0.5, 0.4]));
        assert!(!acceptable(&[1.2, -0.5]));
        let mut c = [0.6, 0.6];
        let (changed, metrics) = stabilize(&mut c);
        assert!(changed && metrics.is_none());
        assert!(c.iter().map(|x| x.abs()).sum::<f64>() < 0.95);
    }
}
