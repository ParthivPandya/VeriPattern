# CI/CD Quality Gates (GitHub Actions, GitLab CI, Azure DevOps)

VeriPattern ships ready-to-use quality gate configurations across all three major CI/CD platforms.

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

Recruit one team with grouped tabular data, one with forecasting data, and one
with an existing tabular CI gate. Ask each consenting team to run report-only
on one pipeline they already maintain for two weeks. Have them review findings
with the pipeline owner before making changes. No one needs to send their
dataset, feature names, model files, reports, or logs to participate.

| Feedback field | What to record |
|---|---|
| Setup | An anonymous team code, workflow type, tested version and setup minutes |
| Time to first useful finding | Minutes from starting installation to the first owner-confirmed actionable result; record “none by day 14” if none |
| False alarms | Confirmed false alarms / findings reviewed; count unverified findings separately |
| Retention | Whether the check is still enabled on day 14 and why |
| Next improvement | Biggest blocker, one suggested change, and whether the team consents to sharing an anonymized summary |

Ask for feedback after the first run and again on day 14. Prioritize recurring
setup blockers or false alarms over feature requests from a single team.
**Status: recruiting; no teams or results confirmed.**
