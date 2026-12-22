# Natural-language rules

Pipeline: text -> interpretation -> structured rule -> schema validation -> **human review** -> deterministic execution. No LLM is needed to validate data.

```python
rules = vp.from_text("""
    Customer IDs must start with CUS-
    followed by six digits.
    Age must be between 18 and 100.
    Email cannot be empty.
    Order amount must be positive.
""", columns=["customer_id", "age", "email", "order_amount"])
rules.preview()                         # NOTHING IS ENFORCED until approved
skipped = rules.approve_all(by="alice") # confident statements only; returns indices needing individual review
rules.approve([2], by="alice")          # explicit decision for an uncertain one
rules[0].rule["pattern"] = "^CUS-[0-9]{8}$"   # editable structured representation
report = rules.validate(df)             # deterministic engine
contract = rules.to_contract("orders")  # approved -> enforced; pending -> unenforced proposals
```

## Deterministic mode (documented grammar)

`<column> must be|should be|has to be ... ` with: `between A and B` (inclusive), `greater than`/`more than`/`above`/`over`, `at least`/`no less than`, `less than`/`fewer than`/`below`/`under`, `at most`/`no more than`/`up to`, `positive`, `negative`, `non-negative`, `not empty|null|missing|blank` (also `cannot be`, `can't be`, `must not be`), `required`, `unique`, `one of a, b or c`, `start with X [followed by <n> digits|letters]`, `end with X`, `contain <n> digits`, `exactly/at least/at most <n> characters (long)`, `between A and B characters`, `match the pattern '<regex>'`, `a valid email|url|uuid|<registered semantic type>`, `an integer|number|text|boolean|date`, `after|before <ISO date>`. Several clauses can be joined with `and`.

* Numbers may be words (`six`); column names are matched to `columns=` (plural and snake_case variants, fuzzy match flagged for confirmation).
* **Unsupported clauses are reported, never guessed.** Pronouns ("it must be positive") and unknown semantic types need clarification (`status = needs_clarification`, cannot be approved).
* **Ambiguity is explicit**: "must contain six digits" could mean exactly or at least; it is interpreted as exactly six digits and flagged for individual review. Assumptions (inclusive ranges, case-sensitive matches, `positive` means > 0) are listed with each rule.
* **Contradictions** (`age >= 65` and `age <= 18`, `min_length > max_length`, allowed values outside the bounds, two different minimums) are detected and block approval.

## AI-assisted mode (optional)

No AI client ships with VeriPattern and nothing is sent anywhere by default. `from_text(text, mode="ai", interpreter=my_interpreter)` needs an interpreter you control (`.interpret(text, context)` or a callable). It receives **only the text and the column names** (no data) and must return JSON: a list of `{"column", "constraints", "assumptions", "ambiguities", "confidence"}`, optionally `{"rules": [...], "clarifications": [...]}`. Output is schema-validated and restricted to the supported constraint types (invalid regexes, unknown rule types, extra keys such as `"execute"` are rejected with `RuleInterpretationError`); it is never executed, `eval`'d or imported. Every AI interpretation needs individual approval (`approve_all` skips them). `use_ai_for_unsupported=True` with the deterministic mode sends **only the sentences the grammar could not interpret**.

An example interpreter wrapping a provider client of your choice is a few lines; the interpreter is responsible for any network call, credentials and data-handling policy.
