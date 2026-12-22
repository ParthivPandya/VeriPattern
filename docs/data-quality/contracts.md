# Data contracts

```python
contract = vp.contract.infer(df, dataset="customers")   # PROPOSAL: nothing enforced yet
contract.preview()
contract.approve("age", ["type", "min", "max"], by="alice", reason="reviewed with the data owner")
contract.approve_all(by="alice")                         # or everything at once
contract.save("customers.yaml")                          # .yaml/.yml/.json
report = contract.validate(new_df)                       # ValidationResult
```

## Format (`contract_format: 1`)

```yaml
dataset: customers
version: 1
owner: data-platform
columns:
  customer_id:
    type: string          # string | integer | number | boolean | date | datetime | decimal
    nullable: false
    pattern: "^CUS-[0-9]{6}$"
    description: Customer identifier
  age:
    type: integer
    min: 18
    max: 100
    severity: warning     # per-column severity
  email:
    semantic_type: email
  legacy_flag:
    required: false
    deprecated: {replacement: status, message: Use status}
    inferred:             # observations: NOT enforced until approved
      allowed: [0, 1]
constraints:              # dataset-level: unique | compare | when | at_least_one
  - {type: unique, columns: [customer_id]}
```

Supported constraints: presence/`required`, `type`, `semantic_type`, `nullable`, `unique`, `allowed`/`forbidden`, `min`/`max`/`gt`/`lt`, length limits, `pattern`/`patterns` (alternatives), `prefix`/`suffix`/`charset`, conditional and cross-column dataset constraints, severity, description, owner, tags, deprecation, metadata, contract version, approvals.

## Inferred vs approved

`infer` writes **observations** under `inferred:` with notes in `observed:` ("min/max are the observed extremes, not business limits", "all observed values are distinct; this does not prove future values must be unique"). An observed maximum age of 67 does not make 68 invalid. `validate` enforces approved constraints only and adds a `RULES_NOT_APPROVED` warning when proposals exist; `include_inferred=True` checks proposals as **warnings**. `approve(columns, keys, by=, reason=)` is attributable; `reject` discards a proposal. Inference covers per-column constraints; composite/cross-column rules are authored.

**A contract with unapproved proposals can report `valid=True` only because those checks never ran.** Every result therefore carries `status` (`invalid`, `valid`, or `valid_with_unenforced_constraints`), `fully_enforced` and `unenforced_constraints` (also in `to_dict()` and `summary`); `valid` itself is unchanged. For a hard gate use `contract.validate(data, require_approved=True)` (or `veripattern dq validate ... --require-approved`): the same condition then becomes an error and `valid` is False until every proposal is approved or rejected.

## Loading, errors and safety

Contracts are data: JSON, or YAML parsed with `yaml.safe_load` (needs `pip install "veripattern[yaml]"`; writing YAML needs nothing). No code is executed and custom predicates are not allowed in files. Regular expressions in a contract are untrusted input and are checked at load time (length limit, nested quantifiers such as `(a+)+`, and repeated ambiguous alternation such as `(a|aa)+`); an unsafe pattern is reported with its location (`columns.a.pattern: unsafe regular expression: ...`). The engine applies the same check to compiled patterns, which closed a gap where contract patterns reached the engine already compiled and bypassed the checks. Invalid contracts raise `ContractError` with a location (`columns.age.typ: unknown key 'typ'. Did you mean 'type'?`, `columns.a.pattern: invalid regular expression`, `constraints[0]: refers to column 'x' which is not defined`), reporting additional problems too.

## Comparison and migration

`old.compare(new)` classifies every change: **breaking** (column removed, type changed incompatibly, nullable false->true, unique removed, guarantee removed), **potentially_breaking** (bounds loosened, allowed values added, int->number widening, required->optional, semantic type changed), **requires_review** (any pattern change: regex languages cannot be compared in general; severity or dataset-level changes), **compatible** (constraints tightened, columns added), **informational** (description, owner, version). Every change carries migration guidance. CLI: `veripattern contract diff old.yaml new.yaml --fail-on-breaking`.

## Interoperability

* **JSON Schema (2020-12)**: `contract.to_json_schema()` and `vp.contract.from_json_schema(schema)` return `(result, report)`. The report lists everything lossy or unsupported (uniqueness, severity, owners, dataset-level constraints, date bounds, unknown keywords). JSON Schema `pattern` is an unanchored *search* while VeriPattern patterns match the *whole value*; both directions convert and report it.
* **Pandera, Pydantic, Open Data Contract Standard**: not implemented. Their semantics were not verified closely enough to translate without losing meaning (see [decisions](../development/DECISIONS.md) D-07).

CLI: `veripattern contract infer|approve|validate|diff|json-schema`, `veripattern dq validate data.csv --contract c.yaml`.
