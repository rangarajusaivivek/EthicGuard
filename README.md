# EthicGuard

Measuring the accuracy–privacy–explainability tradeoff in insider threat detection,
on the CERT Insider Threat Test Dataset r6.2.

## Status: code rebuilt, experiments not yet run

The v4 manuscript's results are unverifiable (the original code was lost) and are not
claimed anywhere. This repository is the v5 rebuild. **No result is published here until
it comes from a run of this code on CERT r6.2.** Running the tests uses a tiny synthetic
fixture in the CERT file layout; anything computed from it is stamped "NOT results".

## Pipeline

| Stage | What it does | Where it runs |
|---|---|---|
| 1. Features | 23 per-user-day log counts (logon, removable device, file, email, HTTP) + 30-day email-sentiment slope (VADER) = 24 structured features, each a z-score against the user's own previous 90 days, clipped to [-1, 1]. Each user-day's sent-email keyword text → frozen RoBERTa-base embedding (768) → PCA to 64, fitted on training days only. Fused vector: 88 dims, every coordinate in [-1, 1]. | `preprocess` on a laptop; `embed` on a GPU |
| 2. Privacy | Feature-level Gaussian mechanism, ε = 1, δ = 1e-5, analytic σ (Balle & Wang 2018). Reported at **record level** (one user-day) and **user level** (all of a user's days). σ and sensitivity are written to `results/run_meta.json`. | `run_experiments` |
| 3. Detection + explanation | Isolation Forest (ECDF-scaled) + MLP head on the same privatised vectors; ensemble weight chosen on validation average precision; threshold τ set on validation benign scores for a 5% target FPR. SHAP (KernelExplainer) for flagged test alerts, top-5 features in plain language. | `run_experiments` |

Split: chronological by calendar day, 70 / 15 / 15. SMOTE is applied **after** the split,
to training rows only (minority raised to 10% of majority). Five seeds (0–4); each seed
changes model initialisation, SMOTE, Isolation Forest and the DP noise draw (the split is
fixed). Paired t-tests with Bonferroni correction in `make_tables`.

### Deliberate deviations from the v4 design (and why)

- **The RoBERTa encoder is frozen, not fine-tuned.** v4 trained a "fine-tuned RoBERTa
  classifier" on raw email text *and* claimed feature-level DP. Those cannot both hold:
  a classifier fine-tuned on raw text sees unprivatised data. Here the supervised
  component is an MLP head on the privatised fused vectors, so every learned component is
  post-processing of the DP release.
- **No named-entity recognition.** CERT's email `content` field is a space-separated list
  of keywords, not prose, so NER (and to a lesser degree sentiment) has little to work on.
  Sentiment is kept as one feature and reported as such.
- **CERT r6.2 is not what v4's Table I described.** r6.2 has 4,000 users and 5 insiders
  over 516 days; v4 listed 1,000 users and 70 insiders. `preprocess_meta.json` records
  the real counts from the files you actually downloaded.

## Reproduce

1. **Get CERT r6.2** (free, no request needed): KiltHub, doi:10.1184/R1/12841247.v1.
   Download `r6.2.tar.bz2` and `answers.tar.bz2`, extract both (about 100 GB unpacked).
   Record the download date and the file checksums in your notes.
2. **Step 1 — laptop, CPU, a few hours:**
   ```
   pip install -r requirements-preprocess.txt
   python -m ethicguard.preprocess --cert <r6.2 folder> --answers <answers folder> --out work
   ```
   *Labels only:* if `work/` was built before the labelling fix (commit after 83d446b), run
   `python -m ethicguard.relabel --answers <answers folder> --work work` (seconds). It rebuilds
   `labels.parquet` and the label counts in `preprocess_meta.json`, prints every changed
   (user, day) with its split, and refuses to change a validation or test label.
   Labelling rule: the account where the insider's action was logged is labelled; an action
   under another account counts only after the insider logged on to that PC the same day
   (credential misuse); viewing or receiving an email never counts.
3. **Steps 2–4 — GPU:** upload `work/` to Google Drive as `MyDrive/EthicGuard/work` and
   run `notebooks/EthicGuard_colab.ipynb` on a GPU runtime. It runs the tests, embeds,
   runs every configuration × 5 seeds, and writes `results/` and `tables/tables.md`.
4. Every number in the paper is a cell of `tables/tables.md`.

Tests (any machine, ~10 s): `pip install -r requirements.txt && python -m pytest -q tests`

## Paper

Sole author: Sai Vivek Rangaraju (Independent Researcher). Not submitted anywhere.
