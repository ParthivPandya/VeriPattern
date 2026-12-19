# VeriPattern Independent Community Replication Programme

**Objective:** Allow independent researchers, ML engineers, and organizations to submit third-party replication reports (both successful and **failed/contradicting** replications) backed by portable `veripattern-evidence/` bundles.

## Reproduce the leakage audit independently

Pick an unseen public tabular or panel dataset. Record the source, license, split
procedure, file hashes, and expected outcome **before** running the audit. Run
the clean split and a labeled leakage variant separately. Example (replace the
hashes with your recorded values):

```bash
python scripts/run_independent_audit.py train.parquet holdout.parquet \
  --dataset-id example-v1 --train-sha256 TRAIN_SHA256 --holdout-sha256 HOLDOUT_SHA256 \
  --target label --timestamp predicted_at --groups account_id \
  --expect clean --output result.json
```

Install `.[parquet]` for Parquet. For IID datasets, replace the timestamp and
group options with `--non-temporal --independent-entities` only if justified.
The runner records the complete report, runtime with tracing enabled, and
Python-traced heap (not peak process RSS). It labels incomplete evidence
inconclusive. Share a sanitized report and methodology via a challenge submission;
do not submit private data. File hashes alone do not prove cohort independence.
Maintainers should publish independently reproduced misses alongside successes.

---

## 1. Replication Submission Workflow

```
SUBMISSION ──▶ AUTOMATED_VALIDATION ──▶ PROVENANCE_CHECK ──▶ INDEPENDENT_REVIEW ──▶ APPROVED / REJECTED
```

1. **Submission (`ReplicationSubmission`):** Identify `original_experiment_id`, `pattern_id`, `replication_dataset_id`, `replication_author`, `evaluation_methodology`, `evidence_bundle_path`, `is_independent`, `reproduces_original`, `contradicts_original`, and observed metrics/limitations.
2. **Automated Validation:** Run `veripattern evidence verify <bundle_dir>` verifying all required manifest, schema, split, leakage, metric, and `checksums.sha256` files cleanly.
3. **Provenance Check:** Verify cohort/source disjointness, HMAC key-scoped `overlap_status`, chronological alignment, and absence of shared splits or training leakage.
4. **Independent Review:** An external registered reviewer (`TrustedKeyStore.register_auditor`) reviews methodology, negative results, and counterexamples via `ReplicationProgrammeRegistry.record_independent_review(...)`.
5. **Preserve Negative & Contradicting Results:** Approved **failed** or **contradicting** replications remain permanently surfaced by `ReplicationProgrammeRegistry.list_replications()` under `failed_or_contradicted` and trigger pattern contradiction / revalidation flags instead of disappearing from logs.
