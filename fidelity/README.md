# Grain fidelity harness

Synthetic clips with known grain, run through this crate's estimator and upstream av1-grain v0.5.0 (`3af392b`), then scored against the known grain after synthesis by dav1d, an independent AV1 decoder (shot-encoder #437).

```sh
cargo run --release -- <run_dir> [case-filter]      # writes cases + fork.tbl / upstream.tbl
uv run --with numpy python score.py <run_dir> --grav1synth <grav1synth.exe>   # writes <run_dir>/report.md
```

Needs ffmpeg with `libsvtav1` and `libdav1d`, and a grav1synth binary (it only inserts the table; dav1d synthesizes).

Per case, the report gives truth and each table: luma std by level, lag-1 correlation, shape ratio (1-2 px vs 0.5-1 px band), radial power ratio, luma/chroma correlation and temporal stability. "none" cases flag `FALSE GRAIN`.

Policy for estimator changes:
- Performance: tables byte-identical.
- Correctness: closer to known truth here, with the differences documented.
- Algorithmic: compare upstream, current fork, these cases and real footage.

Extra tables (e.g. a `main` build's `fork.tbl` copied in as `fork_main.tbl`) are scored side by side.
