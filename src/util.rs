#[cfg(feature = "diff")]
use std::mem::size_of;
use std::slice::SliceIndex;

#[cfg(feature = "diff")]
use rayon::{prelude::*, scope};
#[cfg(feature = "diff")]
use v_frame::{frame::Frame, pixel::Pixel, plane::Plane};

/// Bits per sample inside the estimator: 8-bit codes with two fractional bits.
#[cfg(feature = "diff")]
pub const ESTIMATOR_BIT_DEPTH: usize = 10;

/// The frame as 10-bit samples. Lower bit depths shift up exactly; higher ones round, so a
/// 10-bit source keeps its full precision instead of being rounded to 8 bits first. 10-bit
/// frames are borrowed; others are converted into `buf`, which is reused while the frame size
/// stays the same: a fresh 4K allocation per frame costs its page faults every time.
#[cfg(feature = "diff")]
pub fn frame_into_q2<'a, T: Pixel + Send + Sync>(
    frame: &'a Frame<T>,
    bit_depth: usize,
    buf: &'a mut Option<Frame<u16>>,
) -> &'a Frame<u16> {
    assert!(
        (8..=16).contains(&bit_depth),
        "bit depth {bit_depth} is not supported"
    );
    assert!(
        size_of::<T>() == 2 || bit_depth == 8,
        "8-bit pixels carry bit depth 8"
    );
    if size_of::<T>() == 2 && bit_depth == ESTIMATOR_BIT_DEPTH {
        // SAFETY: `Pixel` is implemented only for u8 and u16, and the size check rules out u8.
        return unsafe { &*(frame as *const Frame<T>).cast::<Frame<u16>>() };
    }
    let fits = buf.as_ref().is_some_and(|b| {
        b.y_plane.width() == frame.y_plane.width()
            && b.y_plane.height() == frame.y_plane.height()
            && b.subsampling == frame.subsampling
    });
    if !fits {
        *buf = Some(new_q2_frame(frame));
    }
    let out = buf.as_mut().expect("filled above");
    convert_frame_to_q2(frame, out, bit_depth);
    out
}

/// The frame as a newly allocated 10-bit frame in the default layout.
#[cfg(feature = "diff")]
pub fn to_owned_q2<T: Pixel + Send + Sync>(frame: &Frame<T>, bit_depth: usize) -> Frame<u16> {
    let mut out = new_q2_frame(frame);
    convert_frame_to_q2(frame, &mut out, bit_depth);
    out
}

/// An empty 10-bit frame of `frame`'s size and subsampling, in the default layout.
#[cfg(feature = "diff")]
fn new_q2_frame<T: Pixel>(frame: &Frame<T>) -> Frame<u16> {
    v_frame::frame::FrameBuilder::new(
        frame.y_plane.width(),
        frame.y_plane.height(),
        frame.subsampling,
        ESTIMATOR_BIT_DEPTH as u8,
    )
    .build()
    .expect("frame should build")
}

/// Write `frame`'s visible pixels into `out` (same size) as 10-bit samples.
#[cfg(feature = "diff")]
fn convert_frame_to_q2<T: Pixel + Send + Sync>(
    frame: &Frame<T>,
    out: &mut Frame<u16>,
    bit_depth: usize,
) {
    use v_frame::chroma::ChromaSubsampling;

    if frame.subsampling == ChromaSubsampling::Monochrome {
        convert_plane_to_q2(&frame.y_plane, &mut out.y_plane, bit_depth);
    } else {
        let in_u = frame
            .u_plane
            .as_ref()
            .expect("unreachable due to subsampling check");
        let in_v = frame
            .v_plane
            .as_ref()
            .expect("unreachable due to subsampling check");
        let out_u = out
            .u_plane
            .as_mut()
            .expect("unreachable due to subsampling check");
        let out_v = out
            .v_plane
            .as_mut()
            .expect("unreachable due to subsampling check");
        scope(|s| {
            s.spawn(|_| convert_plane_to_q2(&frame.y_plane, &mut out.y_plane, bit_depth));
            s.spawn(|_| convert_plane_to_q2(in_u, out_u, bit_depth));
            s.spawn(|_| convert_plane_to_q2(in_v, out_v, bit_depth));
        });
    }
}

/// Whether every plane of `a` and `b` has the same stride and data origin, so one index
/// addresses the same pixel in both.
#[cfg(feature = "diff")]
#[must_use]
pub fn same_layout(a: &Frame<u16>, b: &Frame<u16>) -> bool {
    (0..3).all(|i| match (a.plane(i), b.plane(i)) {
        (Some(pa), Some(pb)) => {
            let (ga, gb) = (pa.geometry(), pb.geometry());
            ga.stride() == gb.stride()
                && ga.data_origin() == gb.data_origin()
                && pa.data().len() == pb.data().len()
        }
        (None, None) => true,
        _ => false,
    })
}

#[cfg(feature = "diff")]
fn convert_plane_to_q2<T: Pixel>(
    in_plane: &Plane<T>,
    out_plane: &mut Plane<u16>,
    bit_depth: usize,
) {
    let max = (1u32 << ESTIMATOR_BIT_DEPTH) - 1;
    let convert = |v: u16| -> u16 {
        if bit_depth <= ESTIMATOR_BIT_DEPTH {
            v << (ESTIMATOR_BIT_DEPTH - bit_depth)
        } else {
            // Round, don't truncate: truncation shifts every sample down by half a step.
            let shift = bit_depth - ESTIMATOR_BIT_DEPTH;
            let half = (1u32 << shift) >> 1;
            ((u32::from(v) + half) >> shift).min(max) as u16
        }
    };
    let rows: Vec<&[T]> = in_plane.rows().collect();
    out_plane
        .rows_mut()
        .collect::<Vec<_>>()
        .into_par_iter()
        .zip(rows)
        .for_each(|(out_row, in_row)| {
            for (o, i) in out_row.iter_mut().zip(in_row) {
                *o = convert((*i).into());
            }
        });
}

#[allow(
    clippy::inline_always,
    reason = "intended as a thin compile-time-elided wrapper"
)]
#[inline(always)]
#[cfg(debug_assertions)]
pub fn get_dbg<T, I: SliceIndex<[T]>>(arr: &[T], index: I) -> &<I as SliceIndex<[T]>>::Output {
    arr.get(index).expect("array index out of bounds")
}

#[allow(
    clippy::inline_always,
    reason = "intended as a thin compile-time-elided wrapper"
)]
#[inline(always)]
#[cfg(not(debug_assertions))]
pub fn get_dbg<T, I: SliceIndex<[T]>>(arr: &[T], index: I) -> &<I as SliceIndex<[T]>>::Output {
    // SAFETY: same bounds-checked contract as the debug build; release
    // callers uphold the documented index invariants.
    unsafe { arr.get_unchecked(index) }
}

#[allow(
    clippy::inline_always,
    reason = "intended as a thin compile-time-elided wrapper"
)]
#[inline(always)]
#[cfg(debug_assertions)]
pub fn get_dbg_mut<T, I: SliceIndex<[T]>>(
    arr: &mut [T],
    index: I,
) -> &mut <I as SliceIndex<[T]>>::Output {
    arr.get_mut(index).expect("array index out of bounds")
}

#[allow(
    clippy::inline_always,
    reason = "intended as a thin compile-time-elided wrapper"
)]
#[inline(always)]
#[cfg(not(debug_assertions))]
pub fn get_dbg_mut<T, I: SliceIndex<[T]>>(
    arr: &mut [T],
    index: I,
) -> &mut <I as SliceIndex<[T]>>::Output {
    // SAFETY: same bounds-checked contract as the debug build; release
    // callers uphold the documented index invariants.
    unsafe { arr.get_unchecked_mut(index) }
}

#[cfg(all(test, feature = "diff"))]
mod tests {
    use v_frame::{chroma::ChromaSubsampling, frame::FrameBuilder};

    use super::frame_into_q2;

    fn padded_frame(bit_depth: usize) -> v_frame::frame::Frame<u16> {
        let mut frame = FrameBuilder::new(8, 4, ChromaSubsampling::Yuv420, bit_depth as u8)
            .luma_padding_left(2)
            .luma_padding_right(4)
            .luma_padding_top(2)
            .luma_padding_bottom(2)
            .build::<u16>()
            .expect("valid frame");
        let max = (1usize << bit_depth) - 1;
        for plane_index in 0..3 {
            let plane = frame.plane_mut(plane_index).expect("plane exists");
            for (index, pixel) in plane.pixels_mut().enumerate() {
                *pixel = ((index * 37 + plane_index * 101) % (max + 1)) as u16;
            }
        }
        frame
    }

    #[test]
    fn ten_bit_frames_pass_through_unchanged() {
        let frame = padded_frame(10);
        let mut buf = None;
        let converted = frame_into_q2(&frame, 10, &mut buf);
        for plane_index in 0..3 {
            let input = frame.plane(plane_index).expect("plane exists");
            let output = converted.plane(plane_index).expect("plane exists");
            assert!(input.pixels().eq(output.pixels()));
        }
    }

    #[test]
    fn twelve_bit_frames_round_to_ten_bits_with_padding() {
        let frame = padded_frame(12);
        let mut buf = None;
        let converted = frame_into_q2(&frame, 12, &mut buf);
        for plane_index in 0..3 {
            let input = frame.plane(plane_index).expect("plane exists");
            let output = converted.plane(plane_index).expect("plane exists");
            assert_eq!(input.pixels().len(), output.pixels().len());
            for (i, o) in input.pixels().zip(output.pixels()) {
                assert_eq!(((i + 2) >> 2).min(1023), o);
            }
        }
    }

    #[test]
    fn eight_bit_frames_shift_up_exactly() {
        let mut frame = FrameBuilder::new(6, 4, ChromaSubsampling::Yuv420, 8)
            .build::<u8>()
            .expect("valid frame");
        for (index, pixel) in frame.y_plane.pixels_mut().enumerate() {
            *pixel = (index * 11 % 256) as u8;
        }
        let mut buf = None;
        let converted = frame_into_q2(&frame, 8, &mut buf);
        for (i, o) in frame.y_plane.pixels().zip(converted.y_plane.pixels()) {
            assert_eq!(u16::from(i) << 2, o);
        }
    }
}
