# MonoTCP-TTP v2 — Archival Artifact & Reproducibility Package

Archival companion repository for the manuscript:

> **Physics-Structured Non-Convex Bi-Monotone Distributional Modeling of Chunk Transmission Times in Adaptive Video Streaming**
> Prepared for submission to *Computer Networks* (Elsevier; single-anonymized review).

## Contents

- `src/monotcp_ttp/` — Model architectures (`MonoTCP-TTP (3a)` reflected/bounded CMNN primary, `MonoTCP-TTP (3b)` spline variant, 20 external baselines, 4 structural ablations), causal feature pipeline, unified discrete generalized-inverse evaluator (`ε_tie = 1e-12`), and native C/CUDA acceleration.
- `configs/split_lock.json` — Locked 53-day `gs://puffer-data-release` cohort split (`paper4_puffer_split_lock_v2.1_option_a`, zero cross-cohort `session_id` overlap).
- `planning/PREREG.json` — Original pre-registered Stage 3 protocol (`B = 2,000`, `m = 300`, 5 seeds `{42..46}`), alongside design and theory audit records.
- `scripts/` — Training/evaluation (`run_experiment.py`), post-Stage-3-locked supplementary precision replay (`run_supplementary_precision.py`), programmatic figure/table exporters (`generate_figures.py`, `export_latex_tables.py`), and manuscript numeric auditor (`audit_manuscript_numbers.py`).
- `manuscript/` — Main LaTeX source & compiled PDF (`MONOTCP_PAPER.{tex,pdf}`), Supplement (`MONOTCP_SUPPLEMENT.{tex,pdf}`), BibTeX (`references.bib`), Elsevier highlights (`highlights.txt`), frozen Stage 3 tables (`tab1`–`tabs2`) and supplementary precision tables (`tabs4`–`tabs6`), and lightweight frozen JSON summaries (`manuscript/data/`).
- `figures/` — Vector PDF and 300 DPI PNG manuscript figures (`fig1`–`fig4`).
- `reviews/FINAL_PRESUBMISSION_AUDIT.json` — Independent CPU audit receipt cataloging all 43 track-day shards (28 `paper4_supp_v2` + 15 retrospectively verified earlier-format shards; exact GCS object generations and SHA-256 digests).
- `tests/` — Offline unit and regression suite (`27/27` pytest passing; full-directory `ruff` clean).

## Large External Data & Checkpoints

- Raw Puffer telemetry is publicly archived at `gs://puffer-data-release`.
- Trained 5-seed checkpoints (30 `.pt` files) and per-day `.npz` shards are archived externally and referenced via SHA-256 manifests in `reviews/FINAL_PRESUBMISSION_AUDIT.json`.

## Quick Verification

```bash
ruff check .
pytest -v tests/
python3 scripts/export_latex_tables.py
python3 scripts/audit_manuscript_numbers.py
```
