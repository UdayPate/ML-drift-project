# DATA 245 Project: Classical ML Robustness Under Data Drift

## Project overview
**Research question:** When data changes over time, can drift-triggered retraining maintain better predictive performance than static or periodically retrained classical ML models?

**Main finding:** On the UCI Bank Marketing data (41,188 rows), the three strategies (static, periodic and drift-triggered retraining) performed alike for Logistic Regression. Retraining helped only the weaker Linear SVM, and the drift alarm fired in every real-replay window, so alarms did not mean performance had dropped.

**Report:** [Report/main.pdf](Report/main.pdf) (plain-language results: `RESULTS_SUMMARY.md`).

**Team:** Uday Patel, Tanya Shah, Rutuja Saste, Himja Patel.

Project rules and step order: see `AGENTS.md`, `PROGRESS.md`, and `DECISIONS.md`.

## 1. Setup (Python 3.12)
The virtual environment lives **outside** the repository (never committed). Run these from the repository root.

Mac / Linux / WSL:
```bash
python3.12 -m venv ~/venvs/ml-drift
source ~/venvs/ml-drift/bin/activate      # run this in every new terminal
pip install -r requirements.txt
```
Optional (all platforms), only if Jupyter picks the wrong Python: `python -m ipykernel install --user --name python3 --display-name "Python 3"`. This **replaces** any existing "python3" Jupyter kernel for your user account.

Windows PowerShell:
```powershell
py -3.12 -m venv $HOME\venvs\ml-drift
& $HOME\venvs\ml-drift\Scripts\Activate.ps1   # run this in every new terminal
pip install -r requirements.txt
```
(If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.)

## 2. Get the data (not stored in Git)
1. Download from UCI: https://archive.ics.uci.edu/dataset/222/bank+marketing
2. Unzip `bank+marketing.zip`, then unzip `bank-additional.zip` inside it.
3. Copy **`bank-additional-full.csv`** (41,188 rows) into `data/raw/`.
   Do not use `bank-full.csv` (older version, no economic features) or `bank-additional.csv` (10% sample).
4. Load with `pd.read_csv("../data/raw/bank-additional-full.csv", sep=";")` — the file is semicolon-separated.
5. Do not open the file in Excel (it can change the file).
6. Verify the file (expected: 41,188 rows, 4,640 yes):
   - Mac / Linux / WSL: `sha256sum data/raw/bank-additional-full.csv`
   - Windows PowerShell: `Get-FileHash data\raw\bank-additional-full.csv -Algorithm SHA256`

   Expected SHA-256: `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`

## 3. Notebook run order
Run notebooks from inside `notebooks/` (they use `../data/...`, `../figures/...` and `../results/...` paths), in this order:

| # | Notebook | Purpose |
|---|----------|---------|
| 1 | `01_EDA.ipynb` | Exploratory data analysis; creates `data/processed/` |
| 2 | `02_leakage_review.ipynb` | Leakage review (`duration` excluded) |
| 3 | `03_baseline_logreg.ipynb` | Logistic Regression baseline on the development set |
| 4 | `04_drift_and_scenarios.ipynb` | Drift detection (PSI/KS) and the four scenarios |
| 5 | `05_models.ipynb` | Model comparison and shortlist |
| 6 | `06b_experiment_v2.ipynb` | Main experiment; writes `results/results_v2.csv` (**replaces `06_experiment.ipynb`**, which is kept only for the audit trail) |
| 7 | `07_results.ipynb` | Results analysis; writes `results/tables/07_*.csv` and `figures/14_*` to `figures/23_*` |

```bash
source ~/venvs/ml-drift/bin/activate
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_EDA.ipynb   # run top to bottom, no clicking
# repeat for each notebook above; or interactively: jupyter lab
```
`--inplace` overwrites the notebook with its new outputs. Notebook 07 reads the saved `results/results_v2.csv` (and `results/results.csv` for the old-versus-new comparison), so it can be run without re-running 06b.

## 4. Run the tests
From the repository root, with the environment active:
```bash
python -m pytest tests -q
```
(`python -m unittest discover -s tests -v` also works.) The tests build their own small data and do not need the dataset.

## 5. Repo layout
```
data/raw/        bank-additional-full.csv (local only, ignored by Git)
notebooks/       01_EDA ... 07_results (06_experiment.ipynb is superseded by 06b) — run from inside notebooks/
src/             shared code: settings, data, features, drift, scenarios, strategies, metrics
tests/           pytest checks for leakage, ordering and no row reuse
results/         results_v2.csv (primary), results.csv (original design), tables/07_*.csv
figures/         saved plots for slides and the report
Report/          main.tex, main.pdf (final IEEE report), figures/, make_report_figures.py
docs/            course work plan
*.md             RESULTS_SUMMARY.md (current), DECISIONS.md, LEARNING_LOG.md, PROGRESS.md, AGENTS.md and older notes
```
Older notes `STRATEGIES_EXPERIMENT_SUMMARY.md`, `DRIFT_SCENARIOS_SUMMARY.md` and `EXPERIMENT_DESIGN.md` are marked superseded at the top.

## Data notes
- `duration` is leakage (only known after the call) → excluded
- Rows are in time order (May 2008 – Nov 2010); there is no date column
- Missing values are coded as `"unknown"`; `pdays = 999` means never contacted before
