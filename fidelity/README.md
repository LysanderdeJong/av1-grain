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
- Chroma/luma std ratio: `nominal Cb/Y` and `nominal Cr/Y` (the case's nominal stds, shot A) and `measured Cb/Y`, `measured Cr/Y` (std ratio of the grain in each column). The k19 sweep is calibrated so the measured truth ratio lands within 0.3 pp of nominal.
- Temporal: per-frame std variation, and the lag-1 correlation of luma grain (frame t vs t+1, pooled). The `k21_frozen_grain` control has truth ~1.
- `ar_coeff_shift` from each table's `p` line.
- Outcome per table, and per plane (`outcome Y`, `outcome Cb`, `outcome Cr`):
  - `measured grain`: some scaling point is nonzero (for a plane: that plane's points).
  - `measured absence`: no nonzero point, and at least one frame gave an estimate or every frame's source equals its denoised frame (#436).
  - `no trustworthy observations`: no nonzero point, and no frame gave an estimate.
  - `unknown`: the estimator has no counter (upstream records segments only; extra tables such as `fork_main.tbl` have none).
  - `from luma`: chroma planes only, when `chroma_scaling_from_luma` (the `p` line) is set in every segment, so chroma follows luma.

  A grain case whose outcome is not `measured grain` prints `NO ESTIMATE (<outcome>)` instead of the error.
- Two-shot cases: `outcome (segment N)` rows give each fork segment's outcome, split at the shot starts. `inherited` (a segment copied from the previous one) when the segment had no estimate for any frame, was not all identical, and its scaling curves equal the previous segment's; otherwise the classes above. The other metrics stay whole-clip.
- "none" cases flag `FALSE GRAIN` and name the planes (Y, Cb, Cr) whose synthesized std exceeds `FALSE_GRAIN_STD` (score.py).

`meta.json` per case: `expect`, `note`, `nominal_chroma_ratio` (shot A: nominal chroma std / luma std, `null` when luma is silent), `shot_starts` (first frame of each shot), `fork` {`frames`, `frames_without_estimate`, `identical_frames` (source == denoised), `segments`, `per_segment` (`frames`, `frames_without_estimate`, `identical_frames` of each segment, split at the shot starts)}, `upstream` {`segments`}. The counters are read before `finish()`.

Chroma sweep: `k19_chroma_NN` has luma std 3 and nominal chroma std 3 x NN/100. `calibrated_chroma` (main.rs) bisects the generated chroma std so the 8-bit chroma grain std, measured as score.py measures it, is NN% of the 8-bit luma grain std. These document the estimator's 15%-of-luma chroma floor (`CHROMA_SHARE_OF_LUMA`); they do not require it.

Two-shot cases: `k22_texture_after_grain` (shot A white std 3, shot B the `k15_texture_1000` content) and `k23_clean_after_grain` (shot B source == denoised). Each shot is 24 frames and shot B starts at frame 24. The fork estimator gets `set_boundaries([0, 24])`; upstream v0.5.0 has no such method, so its table is not split at the shot start.

Policy for estimator changes:
- Performance: tables byte-identical.
- Correctness: closer to known truth here, with the differences documented.
- Algorithmic: compare upstream, current fork, these cases and real footage.

Extra tables (e.g. a `main` build's `fork.tbl` copied in as `fork_main.tbl`) are scored side by side.
