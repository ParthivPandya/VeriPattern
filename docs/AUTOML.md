# Verified AutoML (`veripattern automl`)

Give VeriPattern a table and a target. It profiles the data, picks a validation strategy that respects the structure you declare, compares candidate models against a baseline, audits the winner for leakage, scores it once on an untouched holdout, and writes a deployable package. It stops and asks when the data is ambiguous.

> **Scope today (source checkout, not yet released):** single-table tabular **classification and regression**, with optional entity (`--groups`) or time-ordered (`--time`) validation. Clustering, anomaly detection, forecasting-specific models, recommendation, images, audio and databases are **not** built by this command. Text and date columns are not used as features.

```bash
veripattern profile data.csv                       # target candidates and open questions
veripattern profile data.csv --target churn        # roles, task, class balance, warnings
veripattern automl data.csv --target churn --out churn_model/
veripattern automl data.csv --target churn --groups customer_id --out churn_model/
veripattern automl sales.csv --target units --time week --out sales_model/
```

## What it decides, and how

| Step | Behaviour |
|---|---|
| Data understanding | Column roles (numeric, categorical, boolean, date, text, ID-like, constant, mostly missing), task inference, class balance, duplicate rows. |
| Questions | If a date-like or entity-like column exists and you did not declare `--time` or `--groups`, status is `NEEDS_INPUT` and nothing is trained. `--accept-defaults` proceeds with a random split and records that choice. |
| Validation | `--groups`: whole entities held out, `GroupKFold`. `--time`: last 20% held out, `TimeSeriesSplit`. Otherwise stratified or plain shuffled K-fold. Group and time together is rejected. |
| Preprocessing | Median imputation with missing indicators and scaling for numbers; constant-fill and one-hot (rare levels pooled) for categories. Fit inside each fold. |
| Imbalance | Minority class under 20%: class-weighted models and balanced accuracy. |
| Candidates | Linear, random forest and histogram gradient boosting, plus a baseline. A candidate must beat the baseline by more than one standard error. |
| Selection | The simplest candidate within one standard error of the best. A small random search then tunes it; tuning is kept only if CV improves. |
| Leakage audit | The selected pipeline is audited with VeriPattern's own checks. A failure gives `BLOCKED` and **no package**. |
| Final check | One untouched holdout, with a bootstrap 95% interval, a baseline score, and (for binary classes) the Brier score. Not beating the baseline gives `NO_DEFENSIBLE_MODEL`. |

Statuses: `READY`, `NEEDS_INPUT`, `NO_DEFENSIBLE_MODEL`, `BLOCKED`. The command exits `1` unless `READY` (`--report-only` to override).

## What you get

`model.joblib`, `predict.py` (score a CSV), `serve.py` (FastAPI API with `/health` and `/predict`, API-key auth that fails closed, and a row limit), `uncertainty.json` (regression only), `MODEL_CARD.md`, `report.json`, `evidence_card.json` and `.html`, `reproducibility.json` (versions, seed, data hash, feature list), `requirements.txt`, and `checksums.sha256`.

## Limits you should know

- The holdout score is one observed estimate, not a guarantee. A `leakage_assessment` of `INSUFFICIENT_EVIDENCE` means the fast audit found nothing, not that none exists; the known XOR and nonlinear misses apply (see [Benchmarks](BENCHMARKS.md)).
- `report.json` `checks` holds holdout stress tests (10% missing values, noise at 0.1 std; default tolerance 10% relative degradation), binary-classification calibration (ECE, threshold 0.1) and, for regression, a split-conformal 90% interval whose coverage is verified on held-out rows. These are single-holdout estimates. Subgroup fairness and drift behaviour stay `not_evaluated` in the evidence card. The model card's intended use is left for you to fill in.
- `model.joblib` is a pickle. Load it only when its hash matches `checksums.sha256`, in a matching environment. Set `VERIPATTERN_API_KEY` before serving; without it `serve.py` returns 503 unless `VERIPATTERN_ALLOW_ANONYMOUS=1` (local use only). Add TLS and rate limiting yourself.
- The search space is small by design; this is not a replacement for a long AutoML search on large data. Models are fit on the development split and evaluated on the holdout; the shipped model is not refit on the holdout.
- `veripattern.trainguard.auto_train` now accepts `groups=` or `time=` (grouped or time-ordered folds); without them it still uses shuffled K-fold. `automl` remains the full pipeline.
