# CI/CD Quality Gates (GitHub Actions, GitLab CI, Azure DevOps)

VeriPattern ships ready-to-use quality gate configurations across all three major CI/CD platforms.

## Validate a data or model release

These commands are available from the current source checkout. Install with
`python -m pip install -e ".[cli,parquet]"`.

```bash
veripattern dataset-readiness approved.parquet candidate.parquet --max-missing-increase 0.05 --out readiness.json
veripattern model-compare holdout.csv --target actual --baseline current_prediction --candidate new_prediction --metric accuracy --segment-by region --min-rows 30 --max-regression 0.02 --out comparison.json
```

- **Dataset readiness** compares parsed dtypes and observed null rates against a
  reviewed snapshot. It blocks removed columns, changed dtypes, and null-rate
  increases larger than the threshold. Additional columns are informational.
  Use Parquet if CSV type inference would make your comparison unstable.
- **Model comparison** reads actual values and both models' predictions from
  each holdout row. Join predictions by a stable row ID beforehand; the command
  cannot verify their provenance. Use `accuracy` for class predictions or `mae`
  for regression and forecasting. The maximum regression is an absolute
  difference in metric units (0.02 accuracy is two percentage points).
  Every requested segment is checked even when the overall model improves.
  Small segments are reported as insufficient evidence, not silently dropped.
  Reports include segment names; use reviewable categories rather than
  personal identifiers when archiving reports.
  These are observed point estimates, not statistical significance or proof
  that performance will generalize.
- Both commands write a JSON verdict and exit `1` for `BLOCK` or
  `INSUFFICIENT_EVIDENCE`. Add `--report-only` to collect the verdict without
  blocking CI. Invalid inputs still exit nonzero. These are separate from the
  leakage action below; run them as CLI steps when you need them.

## Audit LLM fine-tuning data, share evidence, and comment on pull requests

Also source-checkout commands. Reports hold row positions and scores, never your text.

```bash
veripattern text-overlap train.parquet eval.parquet --column prompt --threshold 0.8 --out overlap.json
veripattern text-overlap train.parquet benchmark.parquet --column question   # benchmark contamination
veripattern image-overlap train_images/ eval_images/ --max-hamming 4          # needs Pillow
veripattern llm-config-check approved_run.json candidate_run.json             # base model, tokenizer, chat template, LoRA
veripattern evidence-card --name churn --version 3 --artifact model.joblib --dvc-lock dvc.lock \
  --mlflow-run mlruns/0/<run_id> --items leakage_items.json --out card.json --html card.html
veripattern audit-diff main_report.json pr_report.json --markdown comment.md
gh pr comment "$PR_NUMBER" --body-file comment.md
```

- `text-overlap` finds lexical n-gram overlap (Jaccard). It does not find paraphrases or translations, and a pass is not proof of no contamination.
- `image-overlap` uses a 64-bit perceptual hash: it finds resized or recompressed copies, not crops or rotations.
- `llm-config-check` blocks changed provenance fields and reports absent ones as insufficient evidence.
- `evidence-card` lists ten standard sections; any section without evidence is shown as `missing`, never omitted. `verified` means recorded and passed its own check, not independently reviewed. Evidently reports are not ingested yet.

## 1. GitHub Actions

Start report-only and archive the decision on every run. On GitHub, replace
`OWNER/REPO@RELEASE_TAG` and `X.Y.Z` with the matching published GitHub tag and PyPI
version that include this action contract. From a checked-out source tree, use
`./.github/actions/veripattern-gate` instead.

```yaml
- uses: OWNER/REPO/.github/actions/veripattern-gate@RELEASE_TAG
  with:
    package-version: "X.Y.Z"
    dataset-path: data/train.csv
    target: label
    test-data: data/test.csv
    non-temporal: "true"
    independent-entities: "true"
    report-only: "true"
    output-path: veripattern-gate.sarif
- uses: actions/upload-artifact@v5
  if: always()
  with:
    name: leakage-audit
    path: veripattern-gate.sarif
```

For dependent or temporal data, omit the IID declarations and pass `groups`
and/or `timestamp`. A missing explicitly named column is a configuration error.
`report-only` changes the exit code, not the serialized `BLOCK` decision; it only
applies to the dataset gate, never to an optional `model-evidence-dir` gate.
The action writes SARIF but does not publish to GitHub Code Scanning by itself.
Set `fail-on-incomplete: "true"` only after checking coverage for your workflow.

To try the same path without GitHub, install `.[cli,parquet]` from a checkout
and run `python examples/audit_quickstart.py --parquet --output audit-demo`.

### Adopt blocking without hiding existing debt

Save an initial gate report with `--format json --report-only`. Review it like
code, then pass the reviewed file as `--baseline baseline.json` (action input:
`baseline`). Only unchanged failing findings are accepted from the baseline;
new, worsened, or otherwise changed failures still block. A baseline is not
proof of approval: protect the file through code review and never regenerate
it automatically in the gate job. Structural temporal errors and requested
evidence completeness are enforced independently.

Use `--verified-only` (action input: `verified-only`) to keep checks marked
heuristic advisory while still recording them. Compare full JSON audit or gate
reports with `veripattern audit-diff before.json after.json --out changes.json`.
An omitted or unevaluated check is `unverified`, not `resolved`.

Export the actual split indices and pass `--fold-contract folds.json` (action
input: `fold-contract`). For example:

```json
{
  "folds": [{"name": "first", "train": [0, 1], "validation": [3, 4]}],
  "feature_available_at": {"balance": "balance_posted_at"},
  "label_end_column": "outcome_observed_at"
}
```

Pass `--timestamp` for a temporal contract and `--groups` for entity separation.
Positions are zero-based in the input file, not DataFrame index labels. Do
not reorder or filter the input between exporting the indices and auditing it.
Use `"allow_known_entities": true` only for temporal evaluation of known
entities; it does not relax chronology or label-window checks.

## 2. GitLab CI

Copy [`templates/ci/gitlab-ci-veripattern.yml`](https://github.com/ParthivPandya/VeriPattern/blob/main/templates/ci/gitlab-ci-veripattern.yml) into `.gitlab-ci.yml` (or `include:` it). It runs:

1. `veripattern audit` producing a `veripattern-audit.sarif` artifact.
2. `veripattern gate` and (when `MODEL_EVIDENCE_DIR` exists) `veripattern model verify` + `veripattern model gate --strict`.

## 3. Azure DevOps

Copy [`templates/ci/azure-pipelines-veripattern.yml`](https://github.com/ParthivPandya/VeriPattern/blob/main/templates/ci/azure-pipelines-veripattern.yml) into `azure-pipelines.yml`. It installs `veripattern[cli]`, executes leakage + validation + model-evidence gates, and publishes SARIF/JSON artifacts on both pass and failure.

## Policy Configuration (`veripattern.toml`)

For the GitLab and Azure examples, replace the `X.Y.Z` version placeholder
with the exact published version you validated.

All three CI gates read thresholds, governed suppressions, and `[model_gate]`
rules from `veripattern.toml`. Suppressions require a reason, owner, issue
reference, and unexpired ISO date. An active suppression remains a warning in
the report; rejected suppressions leave the original finding in effect.

## Three-team report-only pilot

A pilot is a two-week trial with three volunteer ML teams outside VeriPattern.
Each team tries a report-only check on one pipeline they already maintain.
They keep their data and reports in their own environment. The goal is to
learn what helped them make a decision, not to collect their datasets or ask
them to replace their existing tools. Have the pipeline owner review findings
before changing CI or training.

| Feedback field | What to record |
|---|---|
| Setup | An anonymous team code, workflow type, tested version and setup minutes |
| Time to first useful finding | Minutes from starting installation to the first owner-confirmed actionable result; record “none by day 14” if none |
| False alarms | Confirmed false alarms / findings reviewed; count unverified findings separately |
| Retention | Whether the check is still enabled on day 14 and why |
| Next improvement | Biggest blocker, one suggested change, and whether the team consents to sharing an anonymized summary |

Ask for feedback after the first run and again on day 14. Prioritize recurring
setup blockers or false alarms over feature requests from a single team.
**Status: not started. No outreach, enrolled teams, or results yet.**
