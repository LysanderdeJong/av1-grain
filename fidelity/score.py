#!/usr/bin/env python3
"""Score av1-grain grain tables against known input grain (issue #437).

Run with:
    uv run --with numpy python score.py <run_dir> --grav1synth <grav1synth.exe> [--out report.md]

Each case directory <run_dir>/<case>/ holds clean.y4m, source.y4m, one or more
*.tbl grain tables and an optional meta.json. The true grain is source - clean.
The synthesized grain is dav1d(grain on) - dav1d(grain off) for the output of
grav1synth applying each table to a clean AV1 encode of clean.y4m.

meta.json carries what main.rs writes: "expect", "note", "nominal_chroma_ratio", "shot_starts",
and the estimator counters "fork" (frames, frames_without_estimate, identical_frames, segments,
per_segment) and "upstream" (segments only).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

FFMPEG = "ffmpeg"
BIN_WIDTH = 16
MIN_BIN_SAMPLES = 2000
TILE = 64
N_RADIAL = 8
REP_LEVELS = (32, 64, 96, 128, 160, 192)
FALSE_GRAIN_STD = 0.5
FALSE_GRAIN_TEXT = f"synth std > {FALSE_GRAIN_STD:g} in Y, Cb or Cr"
ESTIMATORS = ("fork", "upstream")  # table stems whose estimator counters main.rs records
PLANES = ("Y", "Cb", "Cr")
CFL_FIELD = 5  # token index of chroma_scaling_from_luma in a `p` line (token 0 is `p`)
RANGE_NAMES = ("low", "mid", "high")  # |f| < 0.125, 0.125 <= |f| < 0.25, 0.25 <= |f| <= 0.5
SECTOR_NAMES = ("0°", "45°", "90°", "135°")  # 0° is 0 ±22.5, angles folded to [0, 180)
NAN = float("nan")

_FREQ = np.fft.fftfreq(TILE)
_FY, _FX = np.meshgrid(_FREQ, _FREQ, indexing="ij")  # axis 0 = fy (rows), axis 1 = fx (columns)
_RAD = np.hypot(_FX, _FY)
_WIN = np.outer(np.hanning(TILE), np.hanning(TILE))
RAD_EDGES = np.linspace(0.0, float(_RAD.max()), N_RADIAL + 1)
_ANGLE = np.degrees(np.mod(np.arctan2(_FY, _FX), np.pi))  # folded to [0, 180)
_RANGE_MASKS = (
    (_RAD > 0) & (_RAD < 0.125),          # low (excludes DC)
    (_RAD >= 0.125) & (_RAD < 0.25),      # mid
    (_RAD >= 0.25) & (_RAD <= 0.5),       # high
)
_SECTOR_MASKS = (
    (_ANGLE < 22.5) | (_ANGLE >= 157.5),   # 0 ±22.5
    (_ANGLE >= 22.5) & (_ANGLE < 67.5),    # 45
    (_ANGLE >= 67.5) & (_ANGLE < 112.5),   # 90
    (_ANGLE >= 112.5) & (_ANGLE < 157.5),  # 135
)


def run(cmd: list[str]) -> bytes:
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"command failed ({res.returncode}): {subprocess.list2cmdline(cmd)}\n{err}")
    return res.stdout


# ---------------------------------------------------------------- video I/O

def frame_bytes(w: int, h: int) -> int:
    return w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)


def split_planes(raw: np.ndarray, w: int, h: int):
    """raw: uint8 (F, frame_bytes) -> Y (F,h,w), U (F,ch,cw), V (F,ch,cw)."""
    cw, ch = (w + 1) // 2, (h + 1) // 2
    ys, cs = w * h, cw * ch
    n = raw.shape[0]
    y = raw[:, :ys].reshape(n, h, w)
    u = raw[:, ys:ys + cs].reshape(n, ch, cw)
    v = raw[:, ys + cs:ys + 2 * cs].reshape(n, ch, cw)
    return y, u, v


def read_y4m(path: Path):
    data = path.read_bytes()
    end = data.find(b"\n")
    if end < 0 or not data.startswith(b"YUV4MPEG2"):
        raise ValueError(f"{path}: not a Y4M file")
    w = h = None
    colour = "420"
    for tok in data[:end].decode("ascii", "replace").split()[1:]:
        if tok[0] == "W":
            w = int(tok[1:])
        elif tok[0] == "H":
            h = int(tok[1:])
        elif tok[0] == "C":
            colour = tok[1:]
    if w is None or h is None:
        raise ValueError(f"{path}: Y4M header lacks W or H")
    if not colour.startswith("420"):
        raise ValueError(f"{path}: need 4:2:0, header says C{colour}")
    fsize = frame_bytes(w, h)
    pos = end + 1
    frames = []
    while pos < len(data):
        if not data.startswith(b"FRAME", pos):
            raise ValueError(f"{path}: bad FRAME marker at byte {pos}")
        nl = data.find(b"\n", pos)
        if nl < 0:
            raise ValueError(f"{path}: unterminated FRAME line")
        pos = nl + 1
        if pos + fsize > len(data):
            raise ValueError(f"{path}: truncated frame")
        frames.append(np.frombuffer(data, np.uint8, fsize, pos))
        pos += fsize
    if not frames:
        raise ValueError(f"{path}: no frames")
    return (w, h), split_planes(np.stack(frames), w, h)


def decode(mkv: Path, grain: bool, w: int, h: int):
    cmd = [FFMPEG, "-nostdin", "-v", "error", "-c:v", "libdav1d"]
    if not grain:
        cmd += ["-filmgrain", "0"]
    cmd += ["-i", str(mkv), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    buf = run(cmd)
    fsize = frame_bytes(w, h)
    if not buf or len(buf) % fsize:
        raise RuntimeError(f"{mkv}: decoded {len(buf)} bytes, not a multiple of {fsize}")
    return split_planes(np.frombuffer(buf, np.uint8).reshape(-1, fsize), w, h)


def ensure_clean_av1(case: Path) -> Path:
    src = case / "clean.y4m"
    out = case / "clean_av1.mkv"
    if out.exists() and out.stat().st_mtime > src.stat().st_mtime:
        return out
    run([FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(src), "-c:v", "libsvtav1",
         "-preset", "8", "-crf", "4", "-svtav1-params", "film-grain=0", str(out)])
    return out


def apply_table(grav1synth: str, table: Path, clean_av1: Path, out: Path) -> None:
    run([grav1synth, "apply", "-y", "-g", str(table), "-o", str(out), str(clean_av1)])


# ---------------------------------------------------------------- metrics

def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    a -= a.mean()
    b -= b.mean()
    den = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    return float(np.dot(a, b)) / den if den > 0 else NAN


def covariance(a: np.ndarray, b: np.ndarray) -> float:
    """Population covariance. It is 0, not NaN, when one side is constant (silent chroma)."""
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    return float(np.mean((a - a.mean()) * (b - b.mean())))


def ratio(a: float, b: float) -> float:
    return a / b if b > 0 else NAN


def std_by_level(grain: np.ndarray, clean_y: np.ndarray) -> dict:
    """{bin: (std, n)} for clean-luma bins of width 16 with >= MIN_BIN_SAMPLES."""
    bins = clean_y.astype(np.int32) // BIN_WIDTH
    out = {}
    for b in range(256 // BIN_WIDTH):
        m = bins == b
        n = int(np.count_nonzero(m))
        if n >= MIN_BIN_SAMPLES:
            out[b] = (float(grain[m].std()), n)
    return out


def gauss_blur(g: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian over the last two axes, radius 3*sigma, reflect padding."""
    r = int(math.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x * x / (2 * sigma * sigma))
    k /= k.sum()
    h, w = g.shape[-2:]
    pad = [(0, 0)] * (g.ndim - 2) + [(r, r), (r, r)]
    xp = np.pad(g, pad, mode="reflect")
    tmp = sum(k[i] * xp[..., i:i + w] for i in range(len(k)))
    return sum(k[j] * tmp[..., j:j + h, :] for j in range(len(k)))


def shape_ratio(g: np.ndarray) -> float:
    band_coarse = gauss_blur(g, 1.0) - gauss_blur(g, 2.0)   # 1-2 px DoG
    band_fine = gauss_blur(g, 0.5) - gauss_blur(g, 1.0)     # 0.5-1 px DoG
    fine = band_fine.std()
    return float(band_coarse.std() / fine) if fine > 0 else float("nan")


def tile_power(g: np.ndarray) -> np.ndarray:
    """Mean |FFT|^2 of Hann-windowed TILE x TILE luma tiles (axis 0 = rows, axis 1 = columns)."""
    n, h, w = g.shape
    ty, tx = h // TILE, w // TILE
    if ty == 0 or tx == 0:
        raise ValueError(f"grain frames {w}x{h} smaller than a {TILE}px tile")
    tiles = (g[:, :ty * TILE, :tx * TILE]
             .reshape(n, ty, TILE, tx, TILE)
             .transpose(0, 1, 3, 2, 4)
             .reshape(-1, TILE, TILE))
    return (np.abs(np.fft.fft2(tiles * _WIN)) ** 2).mean(axis=0)


def radial_power(power: np.ndarray) -> list[float]:
    out = []
    for i in range(N_RADIAL):
        m = (_RAD > RAD_EDGES[i]) & (_RAD <= RAD_EDGES[i + 1])  # excludes DC
        out.append(float(power[m].mean()))
    return out


def angular_shares(power: np.ndarray) -> np.ndarray:
    """Share of power in each orientation sector, one row per radial range (NaN if no power)."""
    shares = np.full((len(RANGE_NAMES), len(SECTOR_NAMES)), NAN)
    for r, rmask in enumerate(_RANGE_MASKS):
        sums = np.array([power[rmask & smask].sum() for smask in _SECTOR_MASKS])
        total = float(sums.sum())
        if total > 0:
            shares[r] = sums / total
    return shares


def angular_max_diff(shares: list, ref: list) -> float:
    d = np.abs(np.asarray(shares, dtype=np.float64) - np.asarray(ref, dtype=np.float64))
    return float(np.nanmax(d)) if np.isfinite(d).any() else NAN


def aligned_luma_chroma(gy: np.ndarray, gc: np.ndarray):
    """2x2-averaged luma grain and chroma grain, cropped to the same (n, ch, cw) size."""
    n, h, w = gy.shape
    h2, w2 = h // 2, w // 2
    l2 = gy[:, :2 * h2, :2 * w2].reshape(n, h2, 2, w2, 2).mean(axis=(2, 4))
    ch, cw = min(h2, gc.shape[1]), min(w2, gc.shape[2])
    return l2[:, :ch, :cw], gc[:, :ch, :cw]


def luma_chroma_corr(gy: np.ndarray, gc: np.ndarray) -> float:
    return pearson(*aligned_luma_chroma(gy, gc))


def luma_chroma_cov(gy: np.ndarray, gc: np.ndarray) -> float:
    return covariance(*aligned_luma_chroma(gy, gc))


def lag1_temporal(gy: np.ndarray) -> float:
    """Correlation of each luma grain frame with the next, pooled over pixels and frame pairs."""
    return pearson(gy[:-1], gy[1:]) if gy.shape[0] > 1 else NAN


def measure(gy: np.ndarray, gu: np.ndarray, gv: np.ndarray, clean_y: np.ndarray) -> dict:
    per_frame_std = gy.reshape(gy.shape[0], -1).std(axis=1)
    mean_std = float(per_frame_std.mean())
    power = tile_power(gy)
    return {
        "bins": std_by_level(gy, clean_y),
        "std_y": float(gy.std()),
        "std_cb": float(gu.std()),
        "std_cr": float(gv.std()),
        "lag_h": pearson(gy[:, :, :-1], gy[:, :, 1:]),
        "lag_v": pearson(gy[:, :-1, :], gy[:, 1:, :]),
        "temporal_lag1": lag1_temporal(gy),
        "shape": shape_ratio(gy),
        "radial": radial_power(power),
        "angular": angular_shares(power).tolist(),
        "corr_cb": luma_chroma_corr(gy, gu),
        "corr_cr": luma_chroma_corr(gy, gv),
        "cov_cb": luma_chroma_cov(gy, gu),
        "cov_cr": luma_chroma_cov(gy, gv),
        "temporal": float(per_frame_std.std() / mean_std) if mean_std > 0 else NAN,
    }


# ---------------------------------------------------------------- tables and outcomes

def points_nonzero(points: list[tuple[int, int]]) -> bool:
    return any(y != 0 for _, y in points)


def seg_nonzero(seg: dict) -> bool:
    return any(points_nonzero(seg["points"][p]) for p in PLANES)


def parse_table(path: Path) -> dict:
    """ar_coeff_shift values, and one record per segment (`E` line): its scaling points per plane
    as (x, y) pairs, and whether chroma follows luma (`p` line)."""
    shifts: set[int] = set()
    segments: list[dict] = []
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "E":
            segments.append({"from_luma": False, "points": {p: [] for p in PLANES}})
        elif tok[0] == "p":  # p <lag> <ar_coeff_shift> ...
            shifts.add(int(tok[2]))
            segments[-1]["from_luma"] = int(tok[CFL_FIELD]) != 0
        elif tok[0] in ("sY", "sCb", "sCr"):  # sY <count> x0 y0 x1 y1 ...
            vals = [int(v) for v in tok[2:]]
            segments[-1]["points"][tok[0][1:]] = list(zip(vals[0::2], vals[1::2]))
    return {
        "ar_shift": sorted(shifts),
        "segments": segments,
        "nonzero": any(seg_nonzero(s) for s in segments),
    }


def classify(nonzero: bool, counters: dict | None) -> str:
    """Outcome of one table. `counters` is the estimator's {frames, frames_without_estimate}."""
    if nonzero:
        return "measured grain"
    if not counters or "frames" not in counters or "frames_without_estimate" not in counters:
        return "unknown"
    if (counters.get("identical_frames") == counters["frames"]
            or counters["frames_without_estimate"] < counters["frames"]):
        return "measured absence"
    return "no trustworthy observations"


def plane_outcomes(segments: list[dict], counters: dict | None) -> dict[str, str]:
    """Outcome of each plane. A chroma plane reads `from luma` when every segment sets
    chroma_scaling_from_luma; otherwise its own scaling points decide, as in classify()."""
    out = {}
    for plane in PLANES:
        scaled = segments
        if plane != "Y":
            scaled = [s for s in segments if not s["from_luma"]]
            if not scaled:
                out[plane] = "from luma"
                continue
        out[plane] = classify(any(points_nonzero(s["points"][plane]) for s in scaled), counters)
    return out


def segment_outcomes(segments: list[dict], per_segment: list[dict]) -> list[str]:
    """Outcome of each fork segment. `inherited`: no frame of the segment had an estimate, not
    every frame was identical, and the scaling curves equal the previous segment's (the estimator
    copied them from it)."""
    out = []
    for k, (seg, c) in enumerate(zip(segments, per_segment)):
        inherited = (k > 0
                     and c["frames_without_estimate"] == c["frames"]
                     and c["identical_frames"] < c["frames"]
                     and seg["points"] == segments[k - 1]["points"])
        out.append("inherited" if inherited else classify(seg_nonzero(seg), c))
    return out


def false_grain_verdict(std_y: float, std_cb: float, std_cr: float) -> str:
    """The one place the false-grain threshold is applied: names the planes above it."""
    over = [name for name, std in (("Y", std_y), ("Cb", std_cb), ("Cr", std_cr))
            if std > FALSE_GRAIN_STD]
    return f"FALSE GRAIN ({', '.join(over)})" if over else "ok"


# ---------------------------------------------------------------- scoring

def load_meta(case: Path) -> dict:
    meta = {"expect": "grain", "note": ""}
    mp = case / "meta.json"
    if mp.exists():
        meta.update(json.loads(mp.read_text(encoding="utf-8")))
    if meta["expect"] not in ("grain", "none"):
        raise ValueError(f"{mp}: expect must be 'grain' or 'none', got {meta['expect']!r}")
    return meta


def score_case(case: Path, grav1synth: str) -> dict:
    meta = load_meta(case)
    (w, h), (cy, cu, cv) = read_y4m(case / "clean.y4m")
    (ws, hs), (sy, su, sv) = read_y4m(case / "source.y4m")
    if (ws, hs) != (w, h) or sy.shape[0] != cy.shape[0]:
        raise ValueError(f"{case}: source.y4m does not match clean.y4m in size or frame count")
    n_frames = cy.shape[0]

    def grain(a, b):
        return a.astype(np.int16).astype(np.float64) - b.astype(np.int16).astype(np.float64)

    truth = measure(grain(sy, cy), grain(su, cu), grain(sv, cv), cy)

    clean_av1 = ensure_clean_av1(case)
    tables = {}
    for tbl in sorted(case.glob("*.tbl")):
        out = case / f"{tbl.stem}_grain.mkv"
        apply_table(grav1synth, tbl, clean_av1, out)
        on = decode(out, True, w, h)
        off = decode(out, False, w, h)
        if on[0].shape[0] != n_frames or off[0].shape[0] != n_frames:
            raise RuntimeError(f"{out}: decoded {on[0].shape[0]}/{off[0].shape[0]} frames, expected {n_frames}")
        m = measure(grain(on[0], off[0]), grain(on[1], off[1]), grain(on[2], off[2]), cy)
        m["radial_ratio"] = [s / t if t > 0 else NAN for s, t in zip(m["radial"], truth["radial"])]
        m["angular_max_diff"] = angular_max_diff(m["angular"], truth["angular"])
        m.update(parse_table(tbl))
        counters = meta.get(tbl.stem) if tbl.stem in ESTIMATORS else None
        m["outcome"] = classify(m["nonzero"], counters)
        m["outcome_planes"] = plane_outcomes(m["segments"], counters)
        m["outcome_segments"] = None
        per_segment = (counters or {}).get("per_segment")
        if len(meta.get("shot_starts", [0])) > 1 and per_segment is not None:
            if len(per_segment) != len(m["segments"]):
                raise ValueError(f"{tbl}: {len(m['segments'])} segments, meta.json lists {len(per_segment)}")
            m["outcome_segments"] = segment_outcomes(m["segments"], per_segment)
        tables[tbl.stem] = m
    return {"meta": meta, "truth": truth, "tables": tables, "frames": n_frames, "size": (w, h)}


# ---------------------------------------------------------------- report

def fmt(v, spec: str = ".3f") -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and math.isnan(v):
        return "nan"
    return format(v, spec)


def fmt_shares(row) -> str:
    return "/".join(fmt(s, ".2f") for s in row)


def fmt_shifts(shifts: list[int]) -> str:
    return "/".join(str(s) for s in shifts) if shifts else "-"


def representative_bins(keys: list[int]) -> list[int]:
    picked: list[int] = []
    for t in REP_LEVELS:
        if not keys:
            break
        b = min(keys, key=lambda k: abs(BIN_WIDTH * k + BIN_WIDTH / 2 - t))
        if b not in picked:
            picked.append(b)
    return picked


def render_case(name: str, res: dict) -> str:
    meta, truth, tables = res["meta"], res["truth"], res["tables"]
    expect = meta["expect"]
    cols = ["truth"] + list(tables)
    starts = meta.get("shot_starts", [0])
    lines = [
        f"## {name}",
        "",
        f"- expect: `{expect}`",
        f"- note: {meta.get('note') or '(none)'}",
        f"- frames: {res['frames']}, size: {res['size'][0]}x{res['size'][1]}",
    ]
    if len(starts) > 1:
        lines.append(f"- shot starts (fork estimator boundaries): {', '.join(map(str, starts))}")
    lines.append("")
    if not tables:
        lines += ["No `*.tbl` files found in this case.", ""]

    rows: list[tuple[str, list[str]]] = []

    def val_row(label: str, key: str, spec: str = ".3f"):
        rows.append((label, [fmt(truth[key], spec)] + [fmt(m[key], spec) for m in tables.values()]))

    def table_row(label: str, cell):
        rows.append((label, ["-"] + [cell(m) for m in tables.values()]))

    for b in representative_bins(sorted(truth["bins"])):
        lo = BIN_WIDTH * b
        n = truth["bins"][b][1]
        rows.append((f"Y std [{lo}-{lo + BIN_WIDTH - 1}] (n={n})",
                     [fmt(truth["bins"][b][0])]
                     + [fmt(m["bins"][b][0]) if b in m["bins"] else "-" for m in tables.values()]))
    val_row("Y std (all)", "std_y")
    val_row("Cb std", "std_cb")
    val_row("Cr std", "std_cr")
    nominal = meta.get("nominal_chroma_ratio")
    for plane in ("Cb", "Cr"):
        rows.append((f"nominal {plane}/Y std ratio (case)",
                     [fmt(nominal, ".4f")] + ["-"] * len(tables)))
    for plane in ("Cb", "Cr"):
        key = f"std_{plane.lower()}"
        rows.append((f"measured {plane}/Y std ratio",
                     [fmt(ratio(truth[key], truth["std_y"]), ".4f")]
                     + [fmt(ratio(m[key], m["std_y"]), ".4f") for m in tables.values()]))
    val_row("lag-1 horizontal (Y)", "lag_h")
    val_row("lag-1 vertical (Y)", "lag_v")
    val_row("shape ratio DoG(1-2)/DoG(0.5-1) (Y)", "shape")
    for i in range(N_RADIAL):
        rows.append((f"radial power synth/true [{RAD_EDGES[i]:.3f}-{RAD_EDGES[i + 1]:.3f}] c/px",
                     ["-"] + [fmt(m["radial_ratio"][i]) for m in tables.values()]))
    for r, rname in enumerate(RANGE_NAMES):
        rows.append((f"angular share {rname} {'/'.join(SECTOR_NAMES)}",
                     [fmt_shares(truth["angular"][r])]
                     + [fmt_shares(m["angular"][r]) for m in tables.values()]))
    table_row("angular max abs diff vs truth (all shares)", lambda m: fmt(m["angular_max_diff"]))
    val_row("corr(Cb, 2x2 Y grain)", "corr_cb")
    val_row("cov(Cb, 2x2 Y grain)", "cov_cb", ".4f")
    val_row("corr(Cr, 2x2 Y grain)", "corr_cr")
    val_row("cov(Cr, 2x2 Y grain)", "cov_cr", ".4f")
    val_row("temporal stability (Y)", "temporal")
    val_row("lag-1 temporal corr (Y, frame t vs t+1)", "temporal_lag1")
    table_row("ar_coeff_shift (p line)", lambda m: fmt_shifts(m["ar_shift"]))
    table_row("outcome", lambda m: m["outcome"])
    for plane in PLANES:
        table_row(f"outcome {plane}", lambda m, p=plane: m["outcome_planes"][p])
    if len(starts) > 1:
        for k in range(len(starts)):
            table_row(f"outcome (segment {k + 1})",
                      lambda m, k=k: m["outcome_segments"][k] if m["outcome_segments"] else "-")
    if expect == "none":
        table_row(f"verdict ({FALSE_GRAIN_TEXT})",
                  lambda m: false_grain_verdict(m["std_y"], m["std_cb"], m["std_cr"]))

    lines.append("| metric | " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * (len(cols) + 1))
    for label, vals in rows:
        lines.append("| " + " | ".join([label] + vals) + " |")
    lines.append("")

    for stem, m in tables.items():
        if expect == "grain" and m["outcome"] != "measured grain":
            lines.append(f"- `{stem}`: NO ESTIMATE ({m['outcome']}): no nonzero scaling point, "
                         "error vs truth not reported")
        elif expect == "grain":
            errs = [abs(m["bins"][b][0] / truth["bins"][b][0] - 1)
                    for b in truth["bins"] if b in m["bins"] and truth["bins"][b][0] > 0]
            mean_err = sum(errs) / len(errs) if errs else NAN
            lines.append(
                f"- `{stem}`: mean abs(synth/true - 1) over {len(errs)} std-by-level bins = {fmt(mean_err)}; "
                f"shape diff (synth - truth) = {fmt(m['shape'] - truth['shape'])}; "
                f"lag-1 h diff = {fmt(m['lag_h'] - truth['lag_h'])}; "
                f"lag-1 v diff = {fmt(m['lag_v'] - truth['lag_v'])}")
        else:
            lines.append(f"- `{stem}`: synth std Y/Cb/Cr = {fmt(m['std_y'])}/{fmt(m['std_cb'])}/{fmt(m['std_cr'])} "
                         f"-> {false_grain_verdict(m['std_y'], m['std_cb'], m['std_cr'])}")
    lines.append("")
    return "\n".join(lines)


def find_cases(run_dir: Path) -> list[Path]:
    cases = [p for p in sorted(run_dir.iterdir())
             if p.is_dir() and (p / "clean.y4m").exists() and (p / "source.y4m").exists()]
    if not cases:
        raise SystemExit(f"no case directories (clean.y4m + source.y4m) under {run_dir}")
    return cases


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score grain tables against known film grain.")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--grav1synth", required=True, help="path to grav1synth.exe")
    ap.add_argument("--out", type=Path, default=None, help="report path (default <run_dir>/report.md)")
    args = ap.parse_args(argv)

    run_dir = args.run_dir.resolve()
    out = args.out.resolve() if args.out else run_dir / "report.md"
    sections = []
    for case in find_cases(run_dir):
        print(f"scoring {case.name} ...", file=sys.stderr)
        sections.append(render_case(case.name, score_case(case, args.grav1synth)))
    text = f"# Film-grain fidelity report\n\nRun: `{run_dir}`\n\n" + "\n".join(sections)
    out.write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
