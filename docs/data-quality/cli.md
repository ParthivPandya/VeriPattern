# Command-line reference

New data-quality commands are available at the top level and, for the four names that already existed in the legacy CLI, **only** under `veripattern dq`:

| Command | Purpose |
|---|---|
| `veripattern scan SOURCE` | one-pass profile + candidate patterns |
| `veripattern regex EXAMPLES [--negatives F] [--level conservative\|balanced\|broad] [--dialect python\|pcre\|javascript\|rust] [--named-groups]` | infer a regex from lines of examples (a file, one per line) |
| `veripattern fingerprint SOURCE [--privacy structure\|standard\|detailed] -o base.vpf` | privacy-preserving fingerprint |
| `veripattern report SOURCE [--contract C] [--baseline B.vpf]` | combined profile / contract / drift report |
| `veripattern ml-check SOURCE --target T [--task] [--time-column] [--id-column] [--test F] [--validation F]` | ML readiness |
| `veripattern llm-check SOURCE --format chat [--max-tokens N] [--split name=path] [--require-metadata license]` | LLM dataset checks |
| `veripattern repair SOURCE [--dry-run \| --apply --approve OP... --by NAME -o OUT] [--plan PLAN.json]` | repair suggestions |
| `veripattern patterns list\|describe NAME` | semantic pattern registry |
| `veripattern contract infer\|approve\|validate\|diff\|json-schema` | contracts (`validate` and `dq validate` accept `--require-approved` to fail while proposals remain unapproved) |
| `veripattern diff OLD NEW [--key COL]... [--fail-on-breaking] [--sample N] [--no-patterns]` | dataset diff: rows added/removed/modified, columns, formats, breaking changes ([diff](diff.md)) |
| `veripattern dq discover\|profile\|validate\|compare\|...` | data-quality versions of `discover`, `profile`, `validate`, `compare` (legacy commands of the same name are unchanged) |

Common options: `-o/--output`, `-f/--format text|json|html|markdown`, `--fail-on {info,warning,error,critical}` (or drift severity), `--config FILE` (JSON; YAML with PyYAML) with precedence *command line > config file > defaults*, `--sample N`, `--include/--exclude COL`, `-q/--quiet`, `-v/--verbose` (tracebacks), `--no-color` (output is never coloured).

## Streams and exit codes

Machine-readable output (JSON, regex text, fingerprints) goes to **stdout**; progress and diagnostics go to **stderr**, so `veripattern fingerprint data.csv > base.vpf` is safe in pipelines.

| Code | Meaning |
|---|---|
| 0 | success, no findings at or above the threshold |
| 1 | findings reached the `--fail-on` threshold (or no reliable regex, drift above threshold, breaking contract change with `--fail-on-breaking`) |
| 2 | usage or configuration error |
| 3 | input/file error (missing file, unsupported format, corrupt fingerprint) |
| 4 | unexpected internal error (use `-v` for the traceback) |

Examples:

```text
veripattern scan data.csv --fail-on warning
veripattern dq validate data.csv --contract customers.yaml --format json -o report.json
veripattern fingerprint train.csv -o base.vpf && veripattern dq compare base.vpf new.csv --fail-on high
veripattern contract infer data.csv -o proposal.yaml
veripattern contract diff v1.yaml v2.yaml --fail-on-breaking
veripattern regex ids.txt --level conservative
veripattern repair messy.csv --apply --approve reversible -o clean.csv
```

Run any command with `--help` for the exact options (the capability list in [GENERATED_CAPABILITIES](../GENERATED_CAPABILITIES.md) is generated from the CLI).
