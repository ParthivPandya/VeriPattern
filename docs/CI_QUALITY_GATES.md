# CI/CD Quality Gates (GitHub Actions, GitLab CI, Azure DevOps)

VeriPattern ships ready-to-use quality gate configurations across all three major CI/CD platforms.

## 1. GitHub Actions

Use the composite action at `.github/actions/veripattern-gate/action.yml`:

```yaml
- uses: ParthivPandya/VeriPattern/.github/actions/veripattern-gate@v0.9.1
  with:
    data: data/train.csv
    target: label
    test-data: data/test.csv
    config: veripattern.toml
    model-evidence-dir: artifacts/model-evidence
```

## 2. GitLab CI

Copy [`templates/ci/gitlab-ci-veripattern.yml`](https://github.com/ParthivPandya/VeriPattern/blob/main/templates/ci/gitlab-ci-veripattern.yml) into `.gitlab-ci.yml` (or `include:` it). It runs:

1. `veripattern audit` producing a `veripattern-audit.sarif` artifact.
2. `veripattern gate` and (when `MODEL_EVIDENCE_DIR` exists) `veripattern model verify` + `veripattern model gate --strict`.

## 3. Azure DevOps

Copy [`templates/ci/azure-pipelines-veripattern.yml`](https://github.com/ParthivPandya/VeriPattern/blob/main/templates/ci/azure-pipelines-veripattern.yml) into `azure-pipelines.yml`. It installs `veripattern[cli]`, executes leakage + validation + model-evidence gates, and publishes SARIF/JSON artifacts on both pass and failure.

## Policy Configuration (`veripattern.toml`)

All three CI gates read thresholds, governed suppressions (with mandatory ISO expiry and owner metadata), and `[model_gate]` rules from `veripattern.toml`.
