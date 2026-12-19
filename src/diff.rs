use std::borrow::Cow;

use anyhow::{Result, ensure};
use num_rational::Rational64;
use rayon::join;
use v_frame::{frame::Frame, pixel::Pixel};

use self::{
    persistence::PersistenceFilter,
    solver::{FlatBlockFinder, NoiseModel},
};
use crate::{
    GrainTableSegment,
    profile::{self, MetricId},
    util::{ESTIMATOR_BIT_DEPTH, frame_into_q2, same_layout, to_owned_q2},
};

mod persistence;
mod solver;

const BLOCK_SIZE: usize = 32;
const BLOCK_SIZE_SQUARED: usize = BLOCK_SIZE * BLOCK_SIZE;
/// Without boundaries, a segment holds at least this many frames before a noise change may
/// split it, so single-frame estimates can't flip the table every frame.
const MIN_SEGMENT_FRAMES: usize = 24;

pub struct DiffGenerator {
    fps: Rational64,
    source_bit_depth: usize,
    denoised_bit_depth: usize,
    frame_count: usize,
    prev_timestamp: u64,
    segment_frames: usize,
    /// Every frame of the current segment had identical source and denoised samples: measured
    /// absence of grain, not a missing estimate.
    segment_clean: bool,
    flat_block_finder: FlatBlockFinder,
    persistence: PersistenceFilter,
    noise_model: NoiseModel,
    grain_table: Vec<GrainTableSegment>,
    boundaries: Vec<usize>,
    frames_without_estimate: usize,
    /// Reused 10-bit conversions of the source and denoised frames.
    q2_buffers: [Option<Frame<u16>>; 2],
}

impl DiffGenerator {
    #[must_use]
    #[inline]
    pub fn new(fps: Rational64, source_bit_depth: usize, denoised_bit_depth: usize) -> Self {
        Self {
            frame_count: 0,
            fps,
            flat_block_finder: FlatBlockFinder::new(),
            persistence: PersistenceFilter::new(),
            noise_model: NoiseModel::new(),
            grain_table: Vec::new(),
            prev_timestamp: 0,
            segment_frames: 0,
            segment_clean: true,
            source_bit_depth,
            denoised_bit_depth,
            boundaries: Vec::new(),
            frames_without_estimate: 0,
            q2_buffers: [None, None],
        }
    }

    /// Start a new grain segment at each of these frame indices (for example shot starts)
    /// and nowhere else. Without boundaries, segments split where the noise changes.
    #[inline]
    pub fn set_boundaries(&mut self, mut frames: Vec<usize>) {
        frames.sort_unstable();
        frames.dedup();
        self.boundaries = frames;
    }

    /// Frames that added nothing to the noise model: too few flat blocks, or a failed solve.
    #[must_use]
    #[inline]
    pub const fn frames_without_estimate(&self) -> usize {
        self.frames_without_estimate
    }

    /// Processes the next frame and adds the results to the state of this
    /// `DiffGenerator`.
    ///
    /// # Errors
    /// - If the frames do not have the same resolution
    /// - If the frames do not have the same chroma subsampling
    #[inline]
    pub fn diff_frame<T: Pixel + Send + Sync, U: Pixel + Send + Sync>(
        &mut self,
        source: &Frame<T>,
        denoised: &Frame<U>,
    ) -> Result<()> {
        let (source_bd, denoised_bd) = (self.source_bit_depth, self.denoised_bit_depth);
        // Exact, before the 10-bit normalization rounds 12-bit codes together (#436).
        let identical = identical_samples(source, source_bd, denoised, denoised_bd);
        let mut buffers = std::mem::take(&mut self.q2_buffers);
        let result = {
            let [source_buf, denoised_buf] = &mut buffers;
            let (source, denoised) = profile::time(MetricId::FrameConvert, || {
                join(
                    || frame_into_q2(source, source_bd, source_buf),
                    || frame_into_q2(denoised, denoised_bd, denoised_buf),
                )
            });
            // The solver indexes both frames with one stride per plane. Borrowed 10-bit frames
            // keep their caller's padding, so frames laid out differently are copied to one
            // layout.
            let (source, denoised) = if same_layout(source, denoised) {
                (Cow::Borrowed(source), Cow::Borrowed(denoised))
            } else {
                join(
                    || Cow::Owned(to_owned_q2(source, ESTIMATOR_BIT_DEPTH)),
                    || Cow::Owned(to_owned_q2(denoised, ESTIMATOR_BIT_DEPTH)),
                )
            };
            self.diff_frame_internal(&source, &denoised, identical)
        };
        self.q2_buffers = buffers;
        result
    }

    /// Finalize the state of this `DiffGenerator` and return the resulting
    /// grain table segments.
    #[must_use]
    #[inline]
    pub fn finish(mut self) -> Vec<GrainTableSegment> {
        let grain_table = profile::time(MetricId::Finish, || {
            log::debug!("Updating final parameters");
            self.push_segment(i64::MAX as u64);
            self.grain_table
        });
        profile::print_report();
        grain_table
    }

    /// Close the current segment at `end`.
    /// - Source and denoised identical in every frame: no grain (measured absence).
    /// - No estimate otherwise (e.g. too textured for flat blocks): repeat the previous
    ///   segment's grain instead of writing none.
    fn push_segment(&mut self, end: u64) {
        let segment = match self.grain_table.last() {
            _ if self.segment_clean => {
                let mut segment = self
                    .noise_model
                    .get_grain_parameters(self.prev_timestamp, end);
                segment.scaling_points_y.clear();
                segment.scaling_points_cb.clear();
                segment.scaling_points_cr.clear();
                segment.chroma_scaling_from_luma = false;
                segment
            }
            Some(prev) if !self.noise_model.has_estimate() => GrainTableSegment {
                random_seed: 0,
                start_time: self.prev_timestamp,
                end_time: end,
                ..prev.clone()
            },
            _ => profile::time(MetricId::GrainParameters, || {
                self.noise_model
                    .get_grain_parameters(self.prev_timestamp, end)
            }),
        };
        self.grain_table.push(segment);
    }

    fn diff_frame_internal(
        &mut self,
        source: &Frame<u16>,
        denoised: &Frame<u16>,
        identical: bool,
    ) -> Result<()> {
        profile::time(MetricId::VerifyDimensions, || {
            verify_dimensions_match(source, denoised)
        })?;

        let (mut flat_blocks, _) = profile::time(MetricId::FlatBlockFinder, || {
            self.flat_block_finder
                .run(&source.y_plane, &denoised.y_plane)
        });
        // A new shot starts without spectral history: its first frame must not qualify by
        // differing from the previous shot's last one.
        if self.boundaries.binary_search(&self.frame_count).is_ok() {
            self.persistence.reset();
        }
        let num_flat_blocks = profile::time(MetricId::FlatBlockPersistence, || {
            self.persistence
                .apply(&source.y_plane, &denoised.y_plane, &mut flat_blocks)
        });
        log::debug!("Num flat blocks: {num_flat_blocks}");

        let cur_timestamp = self.frame_count as u64 * 10_000_000u64 * *self.fps.denom() as u64
            / *self.fps.numer() as u64;
        let has_boundaries = !self.boundaries.is_empty();
        if has_boundaries
            && self.segment_frames > 0
            && self.boundaries.binary_search(&self.frame_count).is_ok()
        {
            self.push_segment(cur_timestamp);
            self.noise_model.reset();
            self.prev_timestamp = cur_timestamp;
            self.segment_frames = 0;
            self.segment_clean = true;
        }

        log::debug!("Updating noise model");
        let allow_split = !has_boundaries && self.segment_frames >= MIN_SEGMENT_FRAMES;
        let status = profile::time(MetricId::NoiseModelUpdate, || {
            self.noise_model
                .update(source, denoised, &flat_blocks, allow_split)
        });

        match status {
            NoiseStatus::DifferentType => {
                log::debug!(
                    "Updating parameters for times {} to {}",
                    self.prev_timestamp,
                    cur_timestamp
                );
                self.push_segment(cur_timestamp);
                profile::time(MetricId::SaveLatest, || self.noise_model.save_latest());
                self.prev_timestamp = cur_timestamp;
                self.segment_frames = 0;
                self.segment_clean = true;
            }
            NoiseStatus::Error(err) => {
                log::debug!("No noise estimate for frame {}: {err:#}", self.frame_count);
                self.frames_without_estimate += 1;
            }
            NoiseStatus::Ok => {}
        }
        self.segment_frames += 1;
        self.segment_clean &= identical;
        log::debug!("Noise model updated for frame {}", self.frame_count);
        self.frame_count += 1;

        Ok(())
    }
}

#[derive(Debug)]
enum NoiseStatus {
    Ok,
    DifferentType,
    #[allow(dead_code)]
    Error(anyhow::Error),
}

impl PartialEq for NoiseStatus {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (&Self::Error(_), &Self::Error(_)) => true,
            _ => core::mem::discriminant(self) == core::mem::discriminant(other),
        }
    }
}

fn verify_dimensions_match(source: &Frame<u16>, denoised: &Frame<u16>) -> Result<()> {
    let res_1 = (source.y_plane.width(), source.y_plane.height());
    let res_2 = (denoised.y_plane.width(), denoised.y_plane.height());
    ensure!(
        res_1 == res_2,
        "Luma resolutions were not equal, {}x{} != {}x{}",
        res_1.0,
        res_1.1,
        res_2.0,
        res_2.1
    );

    let res_1 = (
        source.u_plane.as_ref().map(|p| p.width()),
        source.u_plane.as_ref().map(|p| p.height()),
    );
    let res_2 = (
        denoised.u_plane.as_ref().map(|p| p.width()),
        denoised.u_plane.as_ref().map(|p| p.height()),
    );
    ensure!(
        res_1 == res_2,
        "Chroma resolutions were not equal, {}x{} != {}x{}",
        res_1.0.unwrap_or(0),
        res_1.1.unwrap_or(0),
        res_2.0.unwrap_or(0),
        res_2.1.unwrap_or(0)
    );

    Ok(())
}

/// Source and denoised have the same visible samples in every plane, compared exactly at the
/// higher of the two bit depths. Stops at the first difference.
fn identical_samples<T: Pixel, U: Pixel>(
    source: &Frame<T>,
    source_bd: usize,
    denoised: &Frame<U>,
    denoised_bd: usize,
) -> bool {
    let bd = source_bd.max(denoised_bd);
    let (s_shift, d_shift) = (bd - source_bd, bd - denoised_bd);
    (0..3).all(|p| match (source.plane(p), denoised.plane(p)) {
        (Some(a), Some(b)) => {
            a.rows().len() == b.rows().len()
                && a.rows().zip(b.rows()).all(|(ra, rb)| {
                    ra.len() == rb.len()
                        && ra.iter().zip(rb).all(|(&x, &y)| {
                            u32::from(Into::<u16>::into(x)) << s_shift
                                == u32::from(Into::<u16>::into(y)) << d_shift
                        })
                })
        }
        (None, None) => true,
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use v_frame::{chroma::ChromaSubsampling, frame::FrameBuilder};

    use super::*;

    fn frame16(bit_depth: usize, values: impl Fn(usize) -> u16) -> Frame<u16> {
        let mut f: Frame<u16> =
            FrameBuilder::new(64, 32, ChromaSubsampling::Yuv420, bit_depth as u8)
                .build()
                .expect("frame");
        let y: Vec<u16> = (0..64 * 32).map(&values).collect();
        let c = vec![values(0); 32 * 16];
        f.y_plane.copy_from_slice(&y).expect("luma");
        for plane in [f.u_plane.as_mut(), f.v_plane.as_mut()] {
            plane.expect("chroma").copy_from_slice(&c).expect("chroma");
        }
        f
    }

    #[test]
    fn identity_is_exact_above_ten_bits() {
        let flat = frame16(12, |_| 2048);
        // 2047 and 2049 both round to 512 at 10 bits; they still differ.
        let jitter = frame16(12, |i| {
            if i % 3 == 0 {
                2047
            } else if i % 3 == 1 {
                2049
            } else {
                2048
            }
        });
        assert!(identical_samples(&flat, 12, &flat.clone(), 12));
        assert!(!identical_samples(&jitter, 12, &flat, 12));
    }

    #[test]
    fn identity_compares_mixed_depths_at_the_higher_one() {
        let ten = frame16(10, |i| 400 + (i % 7) as u16 * 4);
        let twelve = frame16(12, |i| (400 + (i % 7) as u16 * 4) << 2);
        assert!(identical_samples(&ten, 10, &twelve, 12));
        let off = frame16(12, |i| {
            ((400 + (i % 7) as u16 * 4) << 2) + u16::from(i == 5)
        });
        assert!(!identical_samples(&ten, 10, &off, 12));
    }

    /// A 12-bit shot whose source differs from the denoised by one code is not measured
    /// absence; one whose samples are identical is.
    #[test]
    fn twelve_bit_near_zero_residual_is_not_clean() {
        let run = |shot_b: &dyn Fn(usize) -> Frame<u16>| {
            let mut g = DiffGenerator::new(Rational64::new(24, 1), 12, 12);
            g.set_boundaries(vec![0, 4]);
            let mut seed = 1u64;
            let mut noise = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % 97) as u16
            };
            for i in 0..8 {
                let (src, den) = if i < 4 {
                    let n: Vec<u16> = std::iter::repeat_with(|| 2000 + noise())
                        .take(64 * 32)
                        .collect();
                    (
                        frame16(12, |j| n.get(j).copied().unwrap_or(0)),
                        frame16(12, |_| 2048),
                    )
                } else {
                    (shot_b(i), frame16(12, |_| 2048))
                };
                g.diff_frame(&src, &den).expect("same size");
            }
            g.finish()
        };
        let clean = run(&|_| frame16(12, |_| 2048));
        let [_, clean_b] = clean.as_slice() else {
            panic!("two shots: {clean:?}")
        };
        assert!(clean_b.scaling_points_y.is_empty());
        let jitter = run(&|i| frame16(12, move |j| 2047 + ((j + i) % 3) as u16));
        let [_, jitter_b] = jitter.as_slice() else {
            panic!("two shots: {jitter:?}")
        };
        assert!(!jitter_b.scaling_points_y.is_empty(), "{jitter_b:?}");
    }
}
