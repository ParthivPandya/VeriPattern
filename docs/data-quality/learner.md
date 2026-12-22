# Pattern learner (F15)

`vp.PatternLearner` is the interpretable, LLM-free learner behind [`infer_regex`](discovery.md), exposed as an estimator you can fit, update, query and explain.

```python
import veripattern as vp

learner = vp.PatternLearner()
learner.fit(["AB-2024-001", "CD-2025-002", "EF-2026-003"])
print(learner.explain())
```

```text
Learned 1 format(s) covering 3 of 3 example(s) (100%); evidence: insufficient.

Segment 1:
Two uppercase alphabetic characters

Separator:
Hyphen

Segment 2:
Four numeric characters

Separator:
Hyphen

Segment 3:
Three numeric characters

Regular expression: ^[A-Z]{2}-[0-9]{4}-[0-9]{3}$
...
```

## API

| Call | Meaning |
|---|---|
| `fit(examples, negatives=None)` | learn from scratch (replaces earlier state); `negatives` must not match |
| `partial_fit(examples, negatives=None)` | add examples and re-derive the pattern from everything seen |
| `regex_`, `result_`, `n_examples_`, `n_distinct_` | the expression, the full `InferredRegex`, counts |
| `matches(value)`, `predict(values)`, `score(values)` | full-match tests (never partial matching) |
| `explain()` | plain-English, segment-by-segment description with assumptions and warnings |
| `segments()`, `to_dict(include_examples=False)` | structured form; example values are excluded by default |

Constructor options mirror `infer_regex`: `level`, `max_alternatives`, `noise_floor`, `dialect`, `named_groups`, `max_value_length`, `min_samples`, plus `max_distinct` (bound on remembered distinct values).

## How it learns

The same algorithm as `infer_regex` (see [discovery](discovery.md)): tokenise each value into character-class runs, cluster values with the same structure, merge formats that differ by an optional block, merge letter/digit interleavings that have no stable literal, set rare formats aside as noise, and decline when no dominant format exists. Every generalisation is listed as an assumption.

## What to know

* **`partial_fit` is incremental in data, not in computation.** It accumulates distinct values and re-derives the pattern, so each update costs about as much as a fit on the distinct values seen. `fit(a + b)` and `fit(a).partial_fit(b)` give the same result (tested), and example order does not matter.
* **Evidence is a sample-size indicator**, not statistical confidence: three examples are reported as `insufficient`.
* **Learned patterns are hypotheses.** Observed lengths bound the expression (`[0-9]{4}` rejects a 5-digit value), noise below 2 % beside a dominant format is set aside and reported, and a segment with two or three observed values is learned as exactly those values.
* Free text is declined (`regex_` is `None`) and `explain()` says why.

## Research directions (not implemented)

Grammar induction over the token alignment, a minimum-description-length criterion to choose generalisation levels, probabilistic generalisation with calibrated confidence, and a truly online update. The current algorithm is heuristic and was evaluated only on [synthetic data](../benchmarks/pattern-inference-accuracy.md); treat it as a solid, explainable baseline, not a published method.
