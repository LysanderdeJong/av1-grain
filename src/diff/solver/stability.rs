//! Whether an AR grain filter is safe to synthesise.
//!
//! `sum(|c|) < 1` guarantees stability but is far from necessary: real film grain fits mixed-sign
//! filters with an absolute sum of 2-3.5 that are stable and look right. Shrinking those to the
//! sum rule made every grain finer than the film. Filters below [`FAST_ACCEPT_ABS_SUM`] are
//! accepted as before; above it, the filter's impulse response, run through the same raster-order
//! recursion AV1 synthesis uses (same-row taps included), must stay bounded, compact and free of
//! the low-frequency energy that synthesises as blotches.

use super::NOISE_MODEL_LAG;

/// Below this absolute coefficient sum a filter is always stable; accept without simulating.
const FAST_ACCEPT_ABS_SUM: f64 = 0.95f64;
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

/// The `(dy, dx)` of each AR tap, in the order the coefficients are stored.
fn taps() -> impl Iterator<Item = (isize, isize)> {
    let lag = NOISE_MODEL_LAG as isize;
    (-lag..=0).flat_map(move |dy| {
        let max_dx = if dy == 0 { -1 } else { lag };
        (-lag..=max_dx).map(move |dx| (dy, dx))
    })
}

fn tap_count() -> usize {
    taps().count()
}

/// Whether synthesising with `coeffs` gives bounded, compact, non-blotchy grain.
#[must_use]
pub(super) fn acceptable(coeffs: &[f64]) -> bool {
    if coeffs.iter().any(|c| !c.is_finite()) {
        return false;
    }
    let abs_sum: f64 = coeffs.iter().map(|c| c.abs()).sum();
    if abs_sum < FAST_ACCEPT_ABS_SUM {
        return true;
    }
    // A layout we can't simulate keeps the conservative rule.
    if coeffs.len() != tap_count() {
        return false;
    }
    impulse_metrics(coeffs)
        .is_some_and(|m| m.gain <= MAX_GAIN && m.tail <= MAX_TAIL && m.low_share <= MAX_LOW_SHARE)
}

/// Shrinks `coeffs` in 10% steps until [`acceptable`]. Ends because every filter below the
/// fast-accept sum is accepted. Non-finite coefficients become white noise (all zero).
/// Returns whether anything changed.
pub(super) fn make_acceptable(coeffs: &mut [f64]) -> bool {
    if coeffs.iter().any(|c| !c.is_finite()) {
        coeffs.fill(0.0);
        return true;
    }
    let mut changed = false;
    while !acceptable(coeffs) {
        for c in coeffs.iter_mut() {
            *c *= SHRINK;
        }
        changed = true;
    }
    changed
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
    use super::{acceptable, impulse_metrics, make_acceptable, tap_count, taps};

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

    #[test]
    fn film_grain_fit_is_kept_whole() {
        let mut c = DUNE_2500.to_vec();
        let abs_sum: f64 = c.iter().map(|x| x.abs()).sum();
        assert!(
            abs_sum > 3.0,
            "the fit is far above the old 0.95 rule: {abs_sum}"
        );
        let m = impulse_metrics(&c).expect("bounded");
        assert!(m.gain < 1.7 && m.tail < 1e-3 && m.low_share < 0.1, "{m:?}");
        assert!(!make_acceptable(&mut c));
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
    fn blotchy_near_unit_and_unstable_filters_are_rejected() {
        // Low-frequency heavy: blotches.
        assert!(!acceptable(&filter(&[(LEFT, 0.49), (TOP, 0.49)])));
        // Near-unit AR(1): streaks that barely decay.
        assert!(!acceptable(&filter(&[(LEFT, 0.97)])));
        // Unstable.
        assert!(!acceptable(&filter(&[(LEFT, 1.05)])));
        assert!(!acceptable(&filter(&[(LEFT, 0.6), (TOP, 0.6)])));
        assert!(!acceptable(&filter(&[(LEFT, f64::NAN)])));
    }

    #[test]
    fn rejected_filters_shrink_until_acceptable() {
        for set in [
            vec![(LEFT, 0.6), (TOP, 0.6)],
            vec![(LEFT, 1.05)],
            vec![(LEFT, 0.49), (TOP, 0.49)],
        ] {
            let mut c = filter(&set);
            assert!(make_acceptable(&mut c));
            assert!(acceptable(&c), "{set:?} -> {c:?}");
            let shrunk: f64 = c.iter().map(|x| x.abs()).sum();
            let orig: f64 = filter(&set).iter().map(|x| x.abs()).sum();
            assert!(shrunk < orig);
        }
        let mut nan = filter(&[(LEFT, f64::NAN)]);
        assert!(make_acceptable(&mut nan));
        assert!(nan.iter().all(|c| *c == 0.0));
    }

    #[test]
    fn unknown_layouts_keep_the_sum_rule() {
        assert!(acceptable(&[0.5, 0.4]));
        assert!(!acceptable(&[1.2, -0.5]));
    }
}
