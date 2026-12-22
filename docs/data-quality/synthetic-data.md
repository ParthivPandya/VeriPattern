# Synthetic data from discovered patterns (F16)

```python
import veripattern as vp

profile = vp.discover(df)
synthetic = profile.generate(rows=10_000, seed=42, reference=df)   # reference is optional but recommended
print(synthetic.report.format())
frame = synthetic.to_pandas()          # also .records(), .to_dict(), .to_csv(path)
```

Uses: software and pipeline tests, demos, API and database development.

> **This is not a privacy guarantee.** Formats and literal segments come from the real data, values are neither anonymised nor differentially private, and the copy check only finds exact matches against the reference you give it. Do not share synthetic data derived from sensitive data on the strength of this tool alone.

## What is generated

Each column is generated independently from what discovery retained:

| Column | How |
|---|---|
| null rate | the original share of missing values |
| text with discovered formats | a format is chosen by support and a string is sampled from its regex (`CUS-[0-9]{6}` gives `CUS-582810`) |
| native ints / floats | uniform in the observed range (floats rounded to 4 decimals) |
| native booleans | 50/50 (the share is not retained) |
| native dates / datetimes | uniform between the observed minimum and maximum |
| ISO dates stored as text | valid calendar dates between 2000-01-01 and 2030-12-31 (the range is not retained; the report lists this assumption) |
| unique-looking columns | unique values; never an original value when `reference=` is given |
| free text, no format | **not generated** (empty, with a warning) |

Output is deterministic for a given profile, `rows` and `seed`. Regexes are sampled with a small sampler for the subset VeriPattern itself produces (classes, groups, alternation, `? * + {n,m}`); anything else is refused rather than guessed.

## The copy check

With `reference=` (the original data, a path or a DataFrame), every generated row is compared with the original rows. Rows that would equal an original row are regenerated (up to 25 attempts) and unique-looking columns never reuse an original value. The report lists row copies that remain, regenerated rows, and per-column value overlap. Low-entropy columns (two plans, ages 18-90) overlap by construction and are reported, not treated as defects; if the value space is too small to avoid copies the report says so. Without a reference, the report states plainly that nothing was checked.

## Fidelity limits

Discovery does not retain category vocabularies, value frequencies, correlations between columns or text content, so none are reproduced. A categorical `plan` column is regenerated as strings of the discovered shape; a column with two or three observed values is learned as exactly those values by the regex rule. This is structure-faithful test data, not a statistical clone.

## Performance

Measured once, three columns, this machine: 10,000 rows in about 1 s (with reference) and 100,000 rows in about 6-11 s. A unique-looking column whose format has too few possible values stops retrying once its value space is exhausted and the report notes the repeats ([performance](../performance.md)).
