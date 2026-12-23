# Curated final results (public GitHub subset)

This directory contains only the compact final results selected for the GitHub repository. Full raw archives (per-request events/requests/nsys/sqlite/snapshots) are kept outside Git.

- `performance_step4/` — Step 4 controlled performance summary (`README.md`, `results_summary.json`, `code_params_manifest.json`, `reproduce.sh`, three figures under `figures/`).
- `w1_chunked_prefill.md`, `w2_correctness.md`, `w3_correctness.md`, `w5_summary.md` — selected historical summaries from the single-card 3050 phase.

The authoritative consolidated report is `docs/FINAL-REPORT.md`.

Note: the GitHub subset intentionally does not include the 199 MB raw `reports/dual-4090-a` archive, historical nsys/sqlite files, model weights, or runtime logs. Paths referenced inside historical summaries point to the original local research archive and are retained for provenance only.
