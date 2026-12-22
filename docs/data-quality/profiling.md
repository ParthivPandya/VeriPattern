# Profiling and reports

```python
report = vp.profile(df_or_records_or_path, mode="standard")    # quick | standard | detailed
report.show()
report.to_html("profile.html"); report.to_json("profile.json"); report.to_markdown()
```

| Mode | Adds |
|---|---|
| `quick` | counts, missing, types, basic numeric stats |
| `standard` (default) | formats (masks), whitespace, capitalisation, quantiles, IQR outliers, duplicate rows, quality score |
| `detailed` | relationships: duplicate columns, functional dependencies, strong correlations; rare categories; more quantiles |

`sample=N, seed=` profiles a deterministic sample and marks the profile **approximate**. Column statistics: missing, empty, unique/cardinality, constant/near-constant, mixed types, length min/max/mean, most common and rare formats, numeric min/max/mean/median/std/quantiles, infinities, potential outliers (Tukey rule; a heuristic), date ranges.

## Quality score

`score = sum(weight_i * component_i) / sum(weight_i)` with components `completeness` (1 - missing cells / cells), `uniqueness` (1 - duplicate rows / rows), `consistency` (mean dominant-format share of text columns) and `type_purity` (share of non-mixed columns); defaults 0.35/0.20/0.30/0.15, configurable via `ProfileConfig(weights=...)`. Components unavailable in the chosen mode are omitted and the weights renormalised. **The score never hides critical problems**: with an empty dataset or duplicate column names the status is `critical` and the score is capped at `critical_score_cap` (0.5). Issues are listed separately with severities.

## Reports

Terminal text, dictionary, JSON (strict), HTML (self-contained, escaped, restrictive CSP), Markdown, and a Jupyter-friendly `_repr_html_`. **No raw values** by default: formats are shown as masks (`A{3}-9{6}`); pass `include_values=True` to add top values. `veripattern report data.csv --format html [--contract c.yaml] [--baseline old.csv]` produces a combined page (profile + validation + drift).

The pre-existing `veripattern profile` / `veripattern.data_profile.profile_dataset` (ML column roles, task, class balance) is unchanged.
