# Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError` / old behaviour after cloning | An older `veripattern` is installed in site-packages. Use `pip install -e .` or set `PYTHONPATH=src`. |
| `OptionalDependencyError: ... PyYAML` | Reading YAML needs `pip install "veripattern[yaml]"` (JSON contracts need nothing). Same pattern for `polars`, `arrow`, `excel` extras; `dq` installs them together. |
| `import veripattern` takes ~10 s | The legacy top-level imports the audit stack eagerly (decision D-04). Import once per process; CLI commands pay it per invocation. |
| `ContractError: ... unknown key 'typ'. Did you mean 'type'?` | Contract files are strictly validated; fix the reported location. All problems are listed. |
| Validation reports `RULES_NOT_APPROVED` warning | The contract still has inferred proposals. Approve (`contract approve`) or reject them. |
| Pattern from JSON Schema behaves differently | JSON Schema `pattern` is an unanchored search, VeriPattern's is a full match; the conversion report says which was applied. |
| `Regex ... nested quantifier` or `... repeats an alternation` error | The pattern can backtrack exponentially. Rewrite it without nested repetition (`(a+)+`) and without a repeated alternation whose branches start the same way (`(a|aa)+`); `(?:a|b)+`, `(?:ab|cd)+` and `(?:-(?:ab|a))+` are fine. |
| `valid=True` but `status` is `valid_with_unenforced_constraints` | The contract has unapproved proposals, so those checks did not run. Approve or reject them, or validate with `require_approved=True` / `--require-approved` to fail instead. |
| `regex` returns `partial` with `set_aside` values | Rare formats (each under 2 % beside a format covering 90 %+) were set aside as likely noise. Pass `noise_floor=None` to include them, or raise the floor. |
| Discovery/inference is slow | Use `sample=`/`--sample N`; `discover` on wide, long data is the most expensive call (see [performance](../performance.md)). |
| `regex` exits 1 with "no reliable expression" | Either too few or contradictory examples (insufficient evidence), or the values have no shared format (`reason: "unstructured"` in the JSON output: no format covers 50 % of the examples and the expression would describe under 75 %). This is a deliberate refusal, not a failure. Add examples, or pass a larger `max_alternatives` to force an (overfitted) expression. |
| Dates not standardised by `repair` | Ambiguous formats (`01/02/2024`) are never guessed. Configure `RepairConfig(date_formats={...})`. |
| Drift reports nothing on small data | Below `min_rows` (30) no statistical conclusions are drawn; see report notes. |
| Windows console shows odd characters | Use `-f json` for machine output, or set `PYTHONUTF8=1`. |
| Exit code 3 from a pipeline | Input could not be read (missing file, unsupported or corrupt format); stderr has the reason. `-v` prints a traceback for exit code 4. |
