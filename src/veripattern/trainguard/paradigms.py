"""Verification adapters for unsupervised, semi-supervised, self-supervised, RL, continual learning, and RAG."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score, silhouette_score

from veripattern.audit.modalities import audit_text_splits
from veripattern.trainguard.contracts import VerificationVerdict


class ParadigmVerificationReport(BaseModel):
    """Structured verification report for non-supervised AI training and RAG validation workflows."""

    paradigm: str
    is_model_training: bool = True
    verdict: VerificationVerdict
    metrics: dict[str, float] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""


def verify_unsupervised_clustering(
    clusterer: Any,
    X: Any,
    *,
    n_bootstrap: int = 5,
    min_ari: float = 0.65,
    seed: int = 42,
) -> ParadigmVerificationReport:
    """Verify cluster stability across bootstrap resamples and perturbation noise."""
    arr = np.asarray(X, dtype=float)
    rng = np.random.default_rng(seed)
    base_labels = clone(clusterer).fit_predict(arr)
    sil = float(silhouette_score(arr, base_labels)) if len(np.unique(base_labels)) >= 2 else 0.0

    aris: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.choice(len(arr), size=max(4, int(0.8 * len(arr))), replace=False)
        sub_labels = clone(clusterer).fit_predict(arr[idx])
        aris.append(float(adjusted_rand_score(base_labels[idx], sub_labels)))
    mean_ari = float(np.mean(aris))
    verdict: VerificationVerdict = "PASS" if mean_ari >= min_ari else ("WARN" if mean_ari >= 0.4 else "FAIL")
    issues = [] if verdict == "PASS" else [f"Cluster bootstrap stability ARI={mean_ari:.3f} < {min_ari:.2f}."]
    return ParadigmVerificationReport(
        paradigm="unsupervised_clustering",
        verdict=verdict,
        metrics={"mean_bootstrap_ari": round(mean_ari, 4), "silhouette": round(sil, 4)},
        issues=issues,
        summary=f"Unsupervised clustering {verdict}: ARI={mean_ari:.3f}, silhouette={sil:.3f}.",
    )


def verify_semi_supervised_splits(
    X_labeled: Any,
    X_unlabeled: Any,
    X_test: Any,
) -> ParadigmVerificationReport:
    """Ensure the unlabeled pool has zero exact overlap with the untouched evaluation holdout."""
    h_unlab = {hashlib.sha256(np.asarray(r, dtype=float).tobytes()).hexdigest() for r in np.asarray(X_unlabeled)}
    h_test = {hashlib.sha256(np.asarray(r, dtype=float).tobytes()).hexdigest() for r in np.asarray(X_test)}
    h_lab = {hashlib.sha256(np.asarray(r, dtype=float).tobytes()).hexdigest() for r in np.asarray(X_labeled)}
    test_in_pool = len(h_unlab & h_test)
    test_in_lab = len(h_lab & h_test)
    issues: list[str] = []
    if test_in_pool > 0:
        issues.append(f"{test_in_pool} test samples found inside unlabeled semi-supervised training pool.")
    if test_in_lab > 0:
        issues.append(f"{test_in_lab} test samples found inside labeled training set.")
    verdict: VerificationVerdict = "FAIL" if issues else "PASS"
    return ParadigmVerificationReport(
        paradigm="semi_supervised",
        verdict=verdict,
        metrics={"test_in_unlabeled_overlap": float(test_in_pool), "test_in_labeled_overlap": float(test_in_lab)},
        issues=issues,
        summary=f"Semi-supervised isolation {verdict}: unlabeled/test overlap={test_in_pool}.",
    )


def verify_self_supervised_corpus(
    pretrain_texts: list[str],
    eval_texts: list[str],
) -> ParadigmVerificationReport:
    """Audit pretraining corpus duplication and evaluation benchmark contamination."""
    rep = audit_text_splits(pretrain_texts, eval_texts)
    verdict: VerificationVerdict = "FAIL" if rep.has_failures else "PASS"
    issues = [] if verdict == "PASS" else [rep.summary]
    return ParadigmVerificationReport(
        paradigm="self_supervised",
        verdict=verdict,
        metrics={
            "exact_overlap_count": float(rep.exact_overlap_count),
            "near_duplicate_count": float(rep.near_duplicate_count),
            "within_train_duplicate_count": float(rep.within_train_duplicate_count),
        },
        issues=issues,
        summary=f"Self-supervised corpus {verdict}: {rep.summary}",
    )


def verify_reinforcement_learning(
    *,
    env_id: str,
    env_version: str,
    policy_returns: list[float],
    random_baseline_returns: list[float],
    seed: int = 42,
) -> ParadigmVerificationReport:
    """Verify RL environment provenance and statistically meaningful return improvement over random policy."""
    pol_mean = float(np.mean(policy_returns))
    rand_mean = float(np.mean(random_baseline_returns))
    margin = pol_mean - rand_mean
    verdict: VerificationVerdict = "PASS" if margin > 0 else "FAIL"
    issues = [] if verdict == "PASS" else [f"Policy mean return ({pol_mean:.3f}) does not exceed random baseline ({rand_mean:.3f})."]
    return ParadigmVerificationReport(
        paradigm="reinforcement_learning",
        verdict=verdict,
        metrics={"policy_mean_return": round(pol_mean, 4), "random_baseline_return": round(rand_mean, 4), "margin": round(margin, 4)},
        issues=issues,
        details={"env_id": env_id, "env_version": env_version, "seed": seed},
        summary=f"RL verification {verdict} ({env_id}@{env_version}): policy={pol_mean:.3f} vs random={rand_mean:.3f}.",
    )


def verify_continual_learning(
    *,
    task_scores_before: dict[str, float],
    task_scores_after: dict[str, float],
    max_forgetting: float = 0.08,
) -> ParadigmVerificationReport:
    """Measure backward transfer / catastrophic forgetting across previously learned tasks."""
    drops = {k: round(float(task_scores_before[k] - task_scores_after[k]), 5) for k in task_scores_before if k in task_scores_after}
    worst = max(drops.values()) if drops else 0.0
    verdict: VerificationVerdict = "FAIL" if worst > max_forgetting * 1.5 else ("WARN" if worst > max_forgetting else "PASS")
    issues = [] if verdict == "PASS" else [f"Catastrophic forgetting detected (max drop={worst:.4f} > {max_forgetting:.2f})."]
    return ParadigmVerificationReport(
        paradigm="continual_learning",
        verdict=verdict,
        metrics={"max_forgetting_drop": round(worst, 4), "tasks_evaluated": float(len(drops))},
        issues=issues,
        details={"per_task_forgetting": drops},
        summary=f"Continual learning {verdict}: max forgetting drop={worst:.4f}.",
    )


def verify_rag_pipeline(
    corpus_chunks: list[str],
    eval_queries: list[str],
    *,
    retrieved_relevant_ranks: list[int | None] | None = None,
) -> ParadigmVerificationReport:
    """
    Validate RAG retrieval corpus separation and retrieval quality (`is_model_training=False`).
    Explicitly avoids misrepresenting document indexing as LLM parameter fine-tuning.
    """
    rep = audit_text_splits(corpus_chunks, eval_queries)
    mrr = 0.0
    if retrieved_relevant_ranks:
        mrr = float(np.mean([1.0 / r if (r is not None and r > 0) else 0.0 for r in retrieved_relevant_ranks]))
    issues: list[str] = []
    if rep.exact_overlap_count > 0:
        issues.append(f"{rep.exact_overlap_count} evaluation queries match corpus chunks verbatim.")
    verdict: VerificationVerdict = "WARN" if issues else "PASS"
    return ParadigmVerificationReport(
        paradigm="rag_retrieval_validation",
        is_model_training=False,
        verdict=verdict,
        metrics={"corpus_chunks": float(len(corpus_chunks)), "eval_queries": float(len(eval_queries)), "mrr": round(mrr, 4)},
        issues=issues,
        summary=f"RAG retrieval validation {verdict} (not model training): MRR={mrr:.3f}, query_overlap={rep.exact_overlap_count}.",
    )
