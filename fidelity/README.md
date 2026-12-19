# Grain fidelity harness

Synthetic clips with known grain, run through this crate's estimator and upstream av1-grain v0.5.0 (`3af392b`), then scored against the known grain after synthesis by dav1d, an independent AV1 decoder (shot-encoder #437).

```sh
cargo run --release -- <run_dir> [case-filter]      # writes cases + fork.tbl / upstream.tbl
uv run --with numpy python score.py <run_dir> --grav1synth <grav1synth.exe>   # writes <run_dir>/report.md
```

Needs ffmpeg with `libsvtav1` and `libdav1d`, and a grav1synth binary (it only inserts the table; dav1d synthesizes).

Per case, the report gives truth and each table:
- luma std by level, shape ratio (1-2 px vs 0.5-1 px DoG), radial power ratio, lag-1 correlation (horizontal, vertical).
- angular shares of the luma tile power: for each radial range (low |f| < 0.125, mid 0.125-0.25, high 0.25-0.5 cycles/px), the share in four sectors (0° ±22.5, 45°, 90°, 135°, angles folded to [0, 180)), and the max abs difference from truth.
- Cb/Cr: Pearson correlation and covariance with the 2x2-averaged luma grain. Covariance is 0 when chroma is silent; correlation is `nan`.
- Temporal: per-frame std variation, and the lag-1 correlation of luma grain (frame t vs t+1, pooled). The `k21_frozen_grain` control has truth ~1.
- `ar_coeff_shift` from each table's `p` line.
- Outcome per table:
  - `measured grain`: some luma or chroma scaling point is nonzero.
  - `measured absence`: no nonzero point, and at least one frame gave an estimate or every frame's source equals its denoised frame (#436).
  - `no trustworthy observations`: no nonzero point, and no frame gave an estimate.
  - `unknown`: the estimator has no counter (upstream records segments only; extra tables such as `fork_main.tbl` have none).

  A grain case whose outcome is not `measured grain` prints `NO ESTIMATE (<outcome>)` instead of the error. `inherited` (a segment copied from an earlier shot) needs multi-shot cases, not covered here.
- "none" cases flag `FALSE GRAIN` when synthesized luma std exceeds `FALSE_GRAIN_STD` (score.py).

`meta.json` per case: `expect`, `note`, `fork` {`frames`, `frames_without_estimate`, `identical_frames` (source == denoised), `segments`}, `upstream` {`segments`}. The counter is read before `finish()`.

Chroma sweep: `k19_chroma_NN` has luma std 3 and chroma std 3 x NN/100. These document the estimator's 15%-of-luma chroma floor (`CHROMA_SHARE_OF_LUMA`); they do not require it.

Policy for estimator changes:
- Performance: tables byte-identical.
- Correctness: closer to known truth here, with the differences documented.
- Algorithmic: compare upstream, current fork, these cases and real footage.

Extra tables (e.g. a `main` build's `fork.tbl` copied in as `fork_main.tbl`) are scored side by side.
