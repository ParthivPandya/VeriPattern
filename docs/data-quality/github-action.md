# GitHub Action (F19)

> **Status: implemented in this repository, executed locally, not verified on a GitHub-hosted runner.** The action's script logic (argument building, input validation, exit-code handling, injection safety) is tested by running it against recording stubs (`tests/test_github_action.py`). That is not the same as a successful workflow run, which has not been done. Also, the separate `veripattern-action` repository sketched in the roadmap does not exist; the action lives under `.github/actions/veripattern-data-quality`.

```yaml
- uses: actions/checkout@v7
- uses: actions/setup-python@v7
  with:
    python-version: "3.12"
- name: Validate datasets
  uses: ParthivPandya/VeriPattern/.github/actions/veripattern-data-quality@main
  with:
    dataset: data/customers.csv
    contract: contracts/customers.yaml
    package-version: "0.13.0"
    fail-on: error
```

| Input | Required | Meaning |
|---|---|---|
| `dataset`, `contract` | yes | file paths in the workspace |
| `package-version` | yes | **exact** released version (`0.13.0`, `0.14.0rc1`); `latest`, ranges and anything else are refused before installing |
| `fail-on` | no (`error`) | `none`, `info`, `warning`, `error` or `critical` |
| `strict` | no | forbid type coercion and unexpected columns |
| `require-approved` | no | fail if the contract still has unapproved constraints. **Needs a release newer than 0.13.0** |
| `report-path` | no | validation report (JSON) |
| `previous-dataset`, `key`, `fail-on-breaking`, `diff-report-path` | no | also run `veripattern diff` against an earlier version. **Needs a release newer than 0.13.0** (the diff command is unreleased) |

Design notes: inputs reach the script only through environment variables, never by interpolation into shell text, so a hostile input value is one argument, not code (tested). The validation exit code takes precedence over the diff's; both steps always run. Install is `veripattern[dq]==<version>`.

Use it for ML datasets, data repositories, CSV reference tables, AI training datasets and transformation outputs. For leakage gating of ML evaluation, the existing `veripattern-gate` action remains the right tool.
