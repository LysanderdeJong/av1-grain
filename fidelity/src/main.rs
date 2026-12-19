//! Writes synthetic known-grain cases and the grain tables the fork and upstream av1-grain
//! v0.5.0 estimate for them. `score.py` then synthesises each table with dav1d and compares
//! it with the known grain.
//!
//! Usage: `grain-fidelity <run_dir> [case-name-filter]`
//!
//! Per case, `<run_dir>/<case>/`:
//! - `clean.y4m`: the picture without grain (texture the denoiser removed counts as picture),
//! - `source.y4m`: clean + grain; the true grain is `source - clean`,
//! - `fork.tbl`, `upstream.tbl`: the estimated tables,
//! - `meta.json`: `expect` ("grain" | "none"), `note`, `fork` (`frames`,
//!   `frames_without_estimate`, `identical_frames` (source == denoised), `segments`) and `upstream` (`segments`; upstream has no
//!   frame counter).
//!
//! The estimators get `source` and `denoised`. `denoised` is `clean`, except in the texture
//! cases, where the denoiser also removed the texture.

use std::{fs, io::Write, path::Path};

use av1_grain::v_frame::{
    chroma::ChromaSubsampling,
    frame::{Frame, FrameBuilder},
};
use num_rational::Rational64;

const W: usize = 512;
const H: usize = 256;
const CW: usize = W / 2;
const CH: usize = H / 2;
const FRAMES: usize = 24;
const STRIP_LEVELS: [u8; 8] = [32, 56, 80, 104, 128, 152, 176, 200];

/// Dune (2021) 4K least-squares lag-3 fit, `sum(|c|)` = 3.36 (known-truth K11).
const COARSE: [f64; 24] = [
    0.0504, -0.0743, 0.0400, 0.0068, 0.1067, -0.0802, 0.0392, -0.0785, 0.1000, 0.0121, -0.1516,
    -0.2021, 0.1424, -0.0777, 0.0294, 0.0372, -0.2922, 0.5914, 0.1435, -0.0999, 0.0505, 0.0640,
    -0.2461, 0.6439,
];
const LEFT: usize = 23;
const TOP: usize = 17;
const TOP_LEFT: usize = 16;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self((z ^ (z >> 31)).max(1))
    }

    fn uniform(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gaussian(&mut self) -> f64 {
        let u1 = 1.0 - self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Grain of one plane.
#[derive(Clone, Copy)]
enum Grain {
    None,
    White(f64),
    /// Lag-3 AR filter, scaled to this output std.
    Ar(&'static [f64; 24], f64),
}

#[derive(Clone, Copy)]
enum Picture {
    /// Eight vertical strips at `STRIP_LEVELS`.
    Strips,
    Flat(u8),
}

/// A sine grating of amplitude 8 (period 6 px, diagonal) over the left `coverage` of the frame,
/// removed by the denoiser. `moving` shifts it 1 px per frame.
#[derive(Clone, Copy)]
struct Texture {
    coverage: f64,
    moving: bool,
}

struct Case {
    name: &'static str,
    note: &'static str,
    picture: Picture,
    luma: Grain,
    chroma: Grain,
    texture: Option<Texture>,
    /// The same noise field in every frame (the seed ignores the frame index).
    frozen: bool,
}

fn cases() -> Vec<Case> {
    let mut sep = [0.0; 24];
    sep[LEFT] = 0.75;
    sep[TOP] = 0.75;
    sep[TOP_LEFT] = -0.5625;
    let sep: &'static [f64; 24] = Box::leak(Box::new(sep));
    let mut aniso = [0.0; 24];
    aniso[LEFT] = 0.8;
    let aniso: &'static [f64; 24] = Box::leak(Box::new(aniso));
    let mut precise = [0.0; 24];
    precise[LEFT] = 0.2;
    let precise: &'static [f64; 24] = Box::leak(Box::new(precise));
    let texture = |name, note, coverage, moving| Case {
        name,
        note,
        picture: Picture::Flat(128),
        luma: Grain::White(8f64.sqrt()),
        chroma: Grain::None,
        texture: Some(Texture { coverage, moving }),
        frozen: false,
    };
    // Chroma-threshold sweep: white luma std 3, white chroma std 3 * pct / 100.
    let sweep = |name, note, pct: f64| Case {
        name,
        note,
        picture: Picture::Strips,
        luma: Grain::White(3.0),
        chroma: Grain::White(3.0 * pct / 100.0),
        texture: None,
        frozen: false,
    };
    vec![
        Case {
            name: "k1_white",
            note: "white luma grain, std 3",
            picture: Picture::Strips,
            luma: Grain::White(3.0),
            chroma: Grain::None,
            texture: None,
            frozen: false,
        },
        Case {
            name: "k11_coarse",
            note: "coarse mixed-sign AR (Dune fit), std 4",
            picture: Picture::Strips,
            luma: Grain::Ar(&COARSE, 4.0),
            chroma: Grain::None,
            texture: None,
            frozen: false,
        },
        Case {
            name: "k13_silent_chroma",
            note: "precision-sensitive luma filter (single left tap 0.2), std 4; chroma untouched",
            picture: Picture::Strips,
            luma: Grain::Ar(precise, 4.0),
            chroma: Grain::None,
            texture: None,
            frozen: false,
        },
        Case {
            name: "k13_active_chroma",
            note: "K13 luma filter with white chroma std 1.0 (chroma active, despite the name): luma precision with active vs silent chroma",
            picture: Picture::Strips,
            luma: Grain::Ar(precise, 4.0),
            chroma: Grain::White(1.0),
            texture: None,
            frozen: false,
        },
        Case {
            name: "k17_anisotropic",
            note: "horizontal AR(1) 0.8, std 4: genuine anisotropic grain must qualify",
            picture: Picture::Strips,
            luma: Grain::Ar(aniso, 4.0),
            chroma: Grain::None,
            texture: None,
            frozen: false,
        },
        Case {
            name: "k18_near_limit",
            note: "separable AR 0.75 x 0.75 (gain 2.29), std 4: near the stability limits",
            picture: Picture::Strips,
            luma: Grain::Ar(sep, 4.0),
            chroma: Grain::None,
            texture: None,
            frozen: false,
        },
        sweep(
            "k19_chroma_10",
            "white luma std 3, white chroma std 0.30 (10% of luma); documents the estimator's 15%-of-luma chroma floor, does not require it",
            10.0,
        ),
        sweep(
            "k19_chroma_14",
            "white luma std 3, white chroma std 0.42 (14% of luma); documents the estimator's 15%-of-luma chroma floor, does not require it",
            14.0,
        ),
        sweep(
            "k19_chroma_15",
            "white luma std 3, white chroma std 0.45 (15% of luma); documents the estimator's 15%-of-luma chroma floor, does not require it",
            15.0,
        ),
        sweep(
            "k19_chroma_16",
            "white luma std 3, white chroma std 0.48 (16% of luma); documents the estimator's 15%-of-luma chroma floor, does not require it",
            16.0,
        ),
        sweep(
            "k19_chroma_20",
            "white luma std 3, white chroma std 0.60 (20% of luma); documents the estimator's 15%-of-luma chroma floor, does not require it",
            20.0,
        ),
        Case {
            name: "k20_clean",
            note: "source == denoised",
            picture: Picture::Strips,
            luma: Grain::None,
            chroma: Grain::None,
            texture: None,
            frozen: false,
        },
        Case {
            name: "k21_frozen_grain",
            note: "white luma std 3, the SAME noise field every frame (negative control: truth temporal lag-1 correlation ~1)",
            picture: Picture::Strips,
            luma: Grain::White(3.0),
            chroma: Grain::None,
            texture: None,
            frozen: true,
        },
        texture("k15_texture_000", "white std 2.83, no texture", 0.0, true),
        texture(
            "k15_texture_125",
            "white std 2.83, moving grating over 12.5% removed",
            0.125,
            true,
        ),
        texture(
            "k15_texture_500",
            "white std 2.83, moving grating over 50% removed",
            0.5,
            true,
        ),
        texture(
            "k15_texture_1000",
            "white std 2.83, moving grating everywhere removed",
            1.0,
            true,
        ),
        texture(
            "k16_static_texture_500",
            "white std 2.83, static grating over 50% removed",
            0.5,
            false,
        ),
    ]
}

fn picture(p: Picture) -> Vec<f64> {
    (0..W * H)
        .map(|i| match p {
            Picture::Strips => f64::from(STRIP_LEVELS[(i % W) / (W / STRIP_LEVELS.len())]),
            Picture::Flat(v) => f64::from(v),
        })
        .collect()
}

fn texture(t: Texture, frame: usize) -> Vec<f64> {
    let shift = if t.moving { frame } else { 0 };
    (0..W * H)
        .map(|i| {
            let (x, y) = (i % W, i / W);
            if (x as f64) < t.coverage * W as f64 {
                8.0 * (std::f64::consts::TAU * (x + y + shift) as f64 / 6.0).sin()
            } else {
                0.0
            }
        })
        .collect()
}

/// Lag-3 tap offsets `(dy, dx)` in table order.
fn taps() -> Vec<(isize, isize)> {
    (-3isize..=0)
        .flat_map(|dy| (-3isize..=if dy == 0 { -1 } else { 3 }).map(move |dx| (dy, dx)))
        .collect()
}

/// Causal AR field with unit innovations, run in from a margin.
fn ar_field(rng: &mut Rng, w: usize, h: usize, coeffs: &[f64; 24]) -> Vec<f64> {
    let taps = taps();
    let (m, fw, fh) = (24usize, w + 48, h + 24);
    let mut field = vec![0.0; fw * fh];
    for y in 3..fh {
        for x in 3..fw - 3 {
            let mut v = rng.gaussian();
            for (&(dy, dx), c) in taps.iter().zip(coeffs) {
                v += c * field[y.wrapping_add_signed(dy) * fw + x.wrapping_add_signed(dx)];
            }
            field[y * fw + x] = v;
        }
    }
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (y, x)))
        .map(|(y, x)| field[(y + m) * fw + x + m])
        .collect()
}

/// Stationary std of an AR field with unit innovations.
fn ar_gain(coeffs: &[f64; 24]) -> f64 {
    let f = ar_field(&mut Rng::new(1), 256, 256, coeffs);
    (f.iter().map(|v| v * v).sum::<f64>() / f.len() as f64).sqrt()
}

fn grain(g: Grain, rng: &mut Rng, w: usize, h: usize) -> Vec<f64> {
    match g {
        Grain::None => vec![0.0; w * h],
        Grain::White(std) => (0..w * h).map(|_| std * rng.gaussian()).collect(),
        Grain::Ar(coeffs, std) => {
            let scale = std / ar_gain(coeffs);
            ar_field(rng, w, h, coeffs)
                .into_iter()
                .map(|v| v * scale)
                .collect()
        }
    }
}

fn to_u8(v: &[f64]) -> Vec<u8> {
    v.iter()
        .map(|x| x.round().clamp(0.0, 255.0) as u8)
        .collect()
}

fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

fn frame(y: &[u8], c: [&[u8]; 2]) -> Frame<u8> {
    let mut f: Frame<u8> = FrameBuilder::new(W, H, ChromaSubsampling::Yuv420, 8)
        .build()
        .expect("frame builds");
    f.y_plane.copy_from_slice(y).expect("luma size");
    f.u_plane
        .as_mut()
        .expect("Cb")
        .copy_from_slice(c[0])
        .expect("Cb size");
    f.v_plane
        .as_mut()
        .expect("Cr")
        .copy_from_slice(c[1])
        .expect("Cr size");
    f
}

struct Y4m(fs::File);

impl Y4m {
    fn create(path: &Path) -> Self {
        let mut f = fs::File::create(path).expect("create y4m");
        writeln!(f, "YUV4MPEG2 W{W} H{H} F24:1 Ip A1:1 C420jpeg").expect("write");
        Self(f)
    }

    fn frame(&mut self, planes: [&[u8]; 3]) {
        self.0.write_all(b"FRAME\n").expect("write");
        for p in planes {
            self.0.write_all(p).expect("write");
        }
    }
}

fn run(case: &Case, dir: &Path) {
    fs::create_dir_all(dir).expect("case dir");
    let base = picture(case.picture);
    let flat_c = vec![128.0; CW * CH];
    let mut clean_y4m = Y4m::create(&dir.join("clean.y4m"));
    let mut source_y4m = Y4m::create(&dir.join("source.y4m"));
    let fps = Rational64::new(24, 1);
    let mut fork = av1_grain::DiffGenerator::new(fps, 8, 8);
    let mut upstream = av1_grain_upstream::DiffGenerator::new(fps, 8, 8);
    let mut identical_frames = 0;
    for i in 0..FRAMES {
        // A frozen case draws every frame's noise from the seed of frame 0.
        let frame_seed = if case.frozen { 0 } else { i as u64 };
        let seed = |plane: u64| Rng::new(frame_seed << 8 ^ plane ^ 0x437 << 40);
        let tex = case
            .texture
            .map_or_else(|| vec![0.0; W * H], |t| texture(t, i));
        let picture_y = add(&base, &tex);
        let source_y = add(&picture_y, &grain(case.luma, &mut seed(0), W, H));
        let source_c = [1, 2].map(|p| add(&flat_c, &grain(case.chroma, &mut seed(p), CW, CH)));
        let (clean_y, denoised_y, clean_c) = (to_u8(&picture_y), to_u8(&base), to_u8(&flat_c));
        let (source_y, source_c) = (to_u8(&source_y), source_c.map(|c| to_u8(&c)));
        clean_y4m.frame([&clean_y, &clean_c, &clean_c]);
        source_y4m.frame([&source_y, &source_c[0], &source_c[1]]);
        let src = frame(&source_y, [&source_c[0], &source_c[1]]);
        let den = frame(&denoised_y, [&clean_c, &clean_c]);
        if source_y == denoised_y && source_c.iter().all(|c| *c == clean_c) {
            identical_frames += 1;
        }
        fork.diff_frame(&src, &den).expect("fork diff");
        upstream.diff_frame(&src, &den).expect("upstream diff");
    }
    // `finish` consumes the generator, so the counter is read first.
    let fork_without_estimate = fork.frames_without_estimate();
    let fork_table = fork.finish();
    let upstream_table = upstream.finish();
    av1_grain::write_grain_table(dir.join("fork.tbl"), &fork_table).expect("fork table");
    av1_grain_upstream::write_grain_table(dir.join("upstream.tbl"), &upstream_table)
        .expect("upstream table");
    let expect = if matches!((case.luma, case.chroma), (Grain::None, Grain::None)) {
        "none"
    } else {
        "grain"
    };
    let fork_json = format!(
        "{{\"frames\": {FRAMES}, \"frames_without_estimate\": {fork_without_estimate}, \"identical_frames\": {identical_frames}, \"segments\": {}}}",
        fork_table.len()
    );
    let upstream_json = format!("{{\"segments\": {}}}", upstream_table.len());
    fs::write(
        dir.join("meta.json"),
        format!(
            "{{\"expect\": \"{expect}\", \"note\": \"{}\", \"fork\": {fork_json}, \"upstream\": {upstream_json}}}\n",
            case.note
        ),
    )
    .expect("meta");
}

fn main() {
    let mut args = std::env::args().skip(1);
    let run_dir = args
        .next()
        .expect("usage: grain-fidelity <run_dir> [filter]");
    let filter = args.next().unwrap_or_default();
    for case in cases().iter().filter(|c| c.name.contains(&filter)) {
        eprintln!("{}", case.name);
        run(case, &Path::new(&run_dir).join(case.name));
    }
}
