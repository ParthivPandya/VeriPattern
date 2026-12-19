"""Canonical 8-type ML Leakage Taxonomy mapping aligned with Kaufman et al. (2012) and Kapoor & Narayanan (2023)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LeakageTaxonomyCategory:
    """Structured definition of a canonical ML leakage family."""

    taxonomy_id: str
    name: str
    description: str
    literature_ref: str


LEAKAGE_TAXONOMY: dict[str, LeakageTaxonomyCategory] = {
    "L1": LeakageTaxonomyCategory(
        taxonomy_id="L1",
        name="Target & Proxy Column Leakage",
        description="Features engineered from, deterministically coupled to, or leaked directly from post-outcome targets.",
        literature_ref="Kaufman et al. (2012); Kapoor & Narayanan (2023)",
    ),
    "L2": LeakageTaxonomyCategory(
        taxonomy_id="L2",
        name="Temporal & Future-Information Leakage",
        description="Lookahead variables, reversed/unsorted timestamps, future-fill imputation, or unaligned forecast horizons.",
        literature_ref="Kaufman et al. (2012)",
    ),
    "L3": LeakageTaxonomyCategory(
        taxonomy_id="L3",
        name="Pre-Split Preprocessing & Normalization Leakage",
        description="Scalers, imputers, PCA, or tokenizers fitted across combined train and held-out splits.",
        literature_ref="Kapoor & Narayanan (2023) - Clean Separation / Preprocessing",
    ),
    "L4": LeakageTaxonomyCategory(
        taxonomy_id="L4",
        name="Pre-Split Feature Selection Leakage",
        description="Supervised feature filtering, ranking, or pattern discovery executed prior to outer fold splitting.",
        literature_ref="Hastie, Tibshirani & Friedman (ESL Ch. 7.10.2)",
    ),
    "L5": LeakageTaxonomyCategory(
        taxonomy_id="L5",
        name="Target Encoding & Full-Data Aggregation Leakage",
        description="Group-wise target means, count encodings, or aggregate statistics computed on full data without fold isolation.",
        literature_ref="Prokhorenkova et al. (CatBoost Ordered Target Statistics)",
    ),
    "L6": LeakageTaxonomyCategory(
        taxonomy_id="L6",
        name="Duplicate, Near-Duplicate & Oversampling Leakage",
        description="Exact duplicates, near-identical perturbations, or pre-split SMOTE neighbors crossing train/test boundaries.",
        literature_ref="Kapoor & Narayanan (2023) - No Duplicates / No Pre-Split Sampling",
    ),
    "L7": LeakageTaxonomyCategory(
        taxonomy_id="L7",
        name="Group / Entity Overlap & Sliding-Window Non-Independence",
        description="Shared subjects/patients/entities across splits or adjacent overlapping sliding windows split non-chronologically.",
        literature_ref="Roberts et al. (2017) Block Cross-Validation",
    ),
    "L8": LeakageTaxonomyCategory(
        taxonomy_id="L8",
        name="Repeated Holdout Adaptation & Split Covariate Shift",
        description="Adaptive overfitting from repeatedly reusing a test holdout, or severe covariate distribution mismatch between train and deployment splits.",
        literature_ref="Dwork et al. (2015) Reusable Holdout; Adversarial Validation",
    ),
}

CHECK_TO_TAXONOMY_ID: dict[str, str] = {
    "target_leakage": "L1",
    "interaction_proxy": "L1",
    "future_leakage": "L2",
    "point_in_time_contract": "L2",
    "fold_boundary_contract": "L7",
    "horizon_contamination": "L2",
    "global_preprocessing_leakage": "L3",
    "feature_selection_leakage": "L4",
    "target_encoding_leakage": "L5",
    "train_test_overlap": "L6",
    "duplicate_rows": "L6",
    "oversampling_leakage": "L6",
    "group_overlap": "L7",
    "rolling_window_leakage": "L7",
    "adversarial_drift": "L8",
    "holdout_reuse_leakage": "L8",
}


def get_taxonomy_for_check(check_id: str) -> LeakageTaxonomyCategory:
    """Return the canonical L1-L8 leakage taxonomy category for an auditor check ID."""
    tax_id = CHECK_TO_TAXONOMY_ID.get(check_id, "L1")
    return LEAKAGE_TAXONOMY[tax_id]
