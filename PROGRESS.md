# PROGRESS.md — Step Checklist

Project status: **analysis and final report complete.** Remaining: slides, demo video, submission.

## Done
- [x] Phase 0 — Setup: agent rules, folder layout, `requirements.txt`, `.gitignore`, environment (Python 3.12)
- [x] Phase 1 — Data understanding: EDA, leakage review (`duration` excluded), class imbalance, timeline (`notebooks/01`, `02`; `EDA_SUMMARY.md`)
- [x] Phase 2 — Shared setup in `src/`: settings, loading, features, chronological 60/20/20 split, 8 stream windows
- [x] Phase 3 — Models: Logistic Regression baseline, model comparison, shortlist of Logistic Regression and Linear SVM (`notebooks/03`, `05`)
- [x] Phase 4 — Drift detection: PSI and KS, customer vs. economic features, trigger rule PSI > 0.25 (`notebooks/04`)
- [x] Phase 5 — Scenarios: real replay, stationary, sudden and gradual covariate shift
- [x] Phase 6 — Strategies and main experiment: static, periodic, drift-triggered; 3 seeds (`notebooks/06b_experiment_v2.ipynb` → `results/results_v2.csv`). The original `06_experiment.ipynb` reused rows between retraining and scoring and is superseded.
- [x] Phase 7 — Evaluation: results analysis, bootstrap intervals, error analysis (`notebooks/07_results.ipynb`, `RESULTS_SUMMARY.md`, `results/tables/`, `figures/14_*` to `figures/23_*`)
- [x] Phase 9.1 — Final report (IEEE, 12 pages): `Report/main.pdf` (source `Report/main.tex`)
- [x] Phase 9.4 — Repository cleanup: README (setup, data, run order, tests, layout), superseded notes marked

## Not done / not planned
- [ ] Phase 8 — Optional extensions (concept drift, SHAP, Streamlit viewer): not done
- [ ] 9.1 — Turnitin check (< 25% overlap) and team confirmations in the report (author details, AI-use disclosure for coding)
- [ ] 9.2 — Final slides
- [ ] 9.3 — Demo video (12–15 minutes)
- [ ] Submission (due Tuesday 2026-12-01, 5 PM)
