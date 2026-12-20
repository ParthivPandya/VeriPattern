# VeriPattern *(formerly UPI)*

**The verification-first orchestration layer for machine learning**

VeriPattern orchestrates the path from raw data to a defensible model: it profiles data, picks a leakage-aware validation strategy, compares candidates against a baseline, audits the winner, and packages the result with its evidence (see [Orchestration](ORCHESTRATION.md) and [AutoML](AUTOML.md)). It also helps teams decide whether a dataset is ready, whether an evaluation
is valid, whether a model should replace the current one, and whether a pattern
works on new data. It runs locally and complements your training stack.
Start with [release checks](CI_QUALITY_GATES.md#validate-a-data-or-model-release)
or [pattern transfer](API_REFERENCE.md#evaluate-pattern-reuse-from-the-cli).
See [the benchmarks](BENCHMARKS.md) for measured results and known misses.

---

## Quick Install

```bash
# Minimal local-first core (`veripattern.audit` + core validation)
pip install veripattern

# Modular optional extras
pip install "veripattern[cli]"       # Typer + Rich CLI
pip install "veripattern[api]"       # FastAPI REST API + httpx registry client
pip install "veripattern[gbdt]"      # XGBoost & LightGBM adapters (macOS: `brew install libomp`)
pip install "veripattern[ml]"        # PyTorch MLP adapter
pip install "veripattern[postgres]"  # PostgreSQL + pgvector backend
pip install "veripattern[duckdb]"    # DuckDB occurrence analytics backend
pip install "veripattern[mcp]"       # FastMCP server for AI agents
pip install "veripattern[s3]"        # S3-compatible artifact storage
pip install "veripattern[all]"       # All optional extras
```

## Dataset & Pipeline Audit (`veripattern.audit`)

```python
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import veripattern

bc = load_breast_cancer(as_frame=True)
df_train, df_test = train_test_split(bc.frame, test_size=0.25, stratify=bc.target, random_state=42)

# Table and split audit (L1-L8 taxonomy, no discovery)
rep = veripattern.audit(df_train, target="target", test_data=df_test, non_temporal=True, independent_entities=True)
assert not rep.has_failures

# Real sklearn Pipeline audit + structure-preserving permutation backstop (19 perms -> p_min=0.05)
pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
pipe_rep = veripattern.audit(
    pipe, bc.data, bc.target, cv=5, profile="permutation", n_permutations=19,
    non_temporal=True, independent_entities=True,
)
assert pipe_rep.permutation_report is not None and not pipe_rep.permutation_report.contamination_suspected
```

## Explore the Documentation

- **[Public Trust & Evidence Center](TRUST_AND_EVIDENCE.md) & [Replication Programme](REPLICATION_PROGRAMME.md):** Verified implementation states, honest published benchmark misses, security posture, and community submission workflow.
- **[API Reference](API_REFERENCE.md):** `veripattern.audit`, `veripattern.analyze`, `LeakageAuditor` (`L1–L8`), `audit_text_splits`, `audit_image_splits`, `export_sarif`, `export_model_info_sheet`, `ExperimentRegistry` holdout reuse tracking, and CLI/REST/SDK reference.
- **[Benchmarks](BENCHMARKS.md) & [Competitive Benchmark Report](COMPETITIVE_BENCHMARK_REPORT.md):** Real public datasets (`breast_cancer`, `wine`, `diabetes`, `digits`, OpenML IDs `31`/`37`), 12-case L1–L8 literature leakage detection (`12/12` caught + published XOR miss), latency vs plain `sklearn` CV (`2.27x`), and ablation baselines.
- **[Architecture Gap Analysis](ARCHITECTURE_GAP_ANALYSIS.md) & [Feature Support Matrix](FEATURE_SUPPORT_MATRIX.md):** Transparent maturity labels distinguishing beta-tested modules from remaining `v1.0` governance gates.
- **[Migration Guide](MIGRATION_GUIDE.md):** Upgrading smoothly from `upi-engine` (`UPI`) to `veripattern` (`VeriPattern`).
