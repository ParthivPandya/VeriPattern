# Compatibility & Migration Policy (`v0.13.0` → `v1.0.0`)

## Versioning Guarantees (SemVer 2.0.0)

- **Patch releases (`0.9.x`):** Bug fixes, security fixes, documentation updates, and backward-compatible additive fields only.
- **Minor releases (`0.x.0`):** New features and optional adapters; any breaking schema or public API change requires an explicit migration path and a `CHANGELOG.md` entry.
- **Major releases (`1.0.0+`):** Once `v1.0.0` is tagged, public evidence schemas (`universal-evidence-v1.0.0.schema.json`, `model-evidence-v1.0.0.schema.json`, `pattern-envelope-v1.1.0.schema.json`) and core APIs (`audit`, `analyze`, `TrainingSession`, `verify_evidence_bundle`, `evaluate_model_gate`) are frozen for backward compatibility within the major version.

## Deprecation Policy

- Deprecated symbols (including legacy `upi` / `UPITabularPreprocessor` / `UPIPatternFeatureTransformer` aliases and `LabelPermutationReport.leak_suspected`) emit clear documentation notices and remain functional for at least **two minor releases** prior to removal in a major version.
- Removal of deprecated public APIs is tracked in `docs/MIGRATION_GUIDE.md`.

## Automated Schema Migrations

Use `veripattern.core.migrations`:

- `migrate_envelope(payload, target_version="1.1.0")` for Pattern Envelopes.
- `migrate_evidence_envelope(payload, target_version="1.0.0")` for legacy `0.9.0` flat audit/model evidence records.
- `check_schema_compatibility(found_version)` to verify direct vs. migratable compatibility before loading archived bundles.

## Canonical Exported Schemas

Generated from Pydantic v2 models under `schemas/`:

- `schemas/universal-evidence-v1.0.0.schema.json`
- `schemas/model-evidence-v1.0.0.schema.json`
- `schemas/pattern-envelope-v1.1.0.schema.json`

Evidence exported by current development builds separates `installed_record_sha256`
and `runtime_environment_sha256` from `wheel_sha256` and
`dependency_lock_hash`. The latter two remain unset unless an actual artifact
digest is known; older bundles may have stored proxy fingerprints under these names.
