"""LLM fine-tuning dataset auditing, LoRA/QLoRA/TRL provenance capture, and independent verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from veripattern.audit.modalities import ModalitySplitAuditReport, audit_text_splits
from veripattern.trainguard.adapters import VeriPatternHFTrainCallback
from veripattern.trainguard.contracts import ModelArtifactManifest, TrainingHistory
from veripattern.trainguard.monitoring import TrainingMonitor


class LLMFineTuneSpec(BaseModel):
    """Explicit provenance contract for LLM SFT / LoRA / QLoRA / preference fine-tuning."""

    base_model_id: str
    base_model_revision: str = "main"
    architecture: str = "causal_lm"
    tokenizer_revision: str = "main"
    chat_template_sha256: str | None = None
    peft_method: str | None = None  # None | lora | qlora
    lora_config: dict[str, Any] = Field(default_factory=dict)
    quantization_config: dict[str, Any] = Field(default_factory=dict)
    max_seq_length: int | None = None
    hyperparameters: dict[str, Any] = Field(default_factory=dict)


class LLMPromptAuditReport(BaseModel):
    """Dataset quality, prompt-completion overlap, and benchmark contamination audit for LLM corpora."""

    passed: bool
    has_failures: bool
    train_count: int
    eval_count: int
    prompt_completion_leakage_count: int = 0
    benchmark_contamination_count: int = 0
    split_audit: ModalitySplitAuditReport | None = None
    warnings: list[str] = Field(default_factory=list)
    summary: str = ""


class LLMFineTuneReport(BaseModel):
    """Traceable LLM fine-tuning evidence report separating base model, adapter weights, and audit status."""

    spec: LLMFineTuneSpec
    dataset_fingerprint: str
    dataset_audit: LLMPromptAuditReport
    trainable_parameters: int | None = None
    total_parameters: int | None = None
    trainable_ratio_pct: float | None = None
    training_history: TrainingHistory
    artifact_manifest: ModelArtifactManifest
    evaluation_metrics: dict[str, float] = Field(default_factory=dict)
    overall_verdict: str = "PASS"
    summary: str = ""


def _record_text(item: Any, *, prompt_field: str, completion_field: str, text_field: str) -> tuple[str, str, str]:
    if isinstance(item, dict):
        if prompt_field in item or completion_field in item:
            p = str(item.get(prompt_field, ""))
            c = str(item.get(completion_field, ""))
            return p, c, f"{p}\n{c}".strip()
        txt = str(item.get(text_field, item.get("sentence", "")))
        return txt, "", txt
    s = str(item)
    return s, "", s


def audit_llm_dataset(
    train_records: list[Any],
    eval_records: list[Any] | None = None,
    *,
    prompt_field: str = "prompt",
    completion_field: str = "completion",
    text_field: str = "text",
    benchmark_samples: list[str] | None = None,
) -> LLMPromptAuditReport:
    """
    Audit LLM fine-tuning corpora for prompt/completion verbatim leakage, train-vs-eval
    exact/near-duplicate contamination, and evaluation benchmark overlap.
    """
    tr_prompts, tr_comps, tr_full = [], [], []
    pc_leak = 0
    for r in train_records:
        p, c, full = _record_text(r, prompt_field=prompt_field, completion_field=completion_field, text_field=text_field)
        tr_prompts.append(p)
        tr_comps.append(c)
        tr_full.append(full)
        if p and c and len(c.strip()) >= 16 and c.strip().lower() in p.strip().lower():
            pc_leak += 1

    split_rep: ModalitySplitAuditReport | None = None
    ev_full: list[str] = []
    if eval_records:
        ev_full = [
            _record_text(r, prompt_field=prompt_field, completion_field=completion_field, text_field=text_field)[2]
            for r in eval_records
        ]
        split_rep = audit_text_splits(tr_full, ev_full)

    bench_hits = 0
    if benchmark_samples:
        bench_rep = audit_text_splits(tr_full, benchmark_samples)
        bench_hits = bench_rep.exact_overlap_count + bench_rep.near_duplicate_count

    warnings: list[str] = []
    if pc_leak > 0:
        warnings.append(f"{pc_leak} training samples embed the completion verbatim inside the prompt.")
    if bench_hits > 0:
        warnings.append(f"{bench_hits} training samples overlap with supplied benchmark evaluation samples.")

    has_failures = bool((split_rep and split_rep.has_failures) or bench_hits > 0 or pc_leak > 0)
    passed = not has_failures
    summary = (
        f"LLM Corpus Audit {'PASS' if passed else 'FAIL'} | train={len(train_records)}, eval={len(ev_full)}, "
        f"prompt_completion_leaks={pc_leak}, benchmark_contamination={bench_hits}"
    )
    return LLMPromptAuditReport(
        passed=passed,
        has_failures=has_failures,
        train_count=len(train_records),
        eval_count=len(ev_full),
        prompt_completion_leakage_count=pc_leak,
        benchmark_contamination_count=bench_hits,
        split_audit=split_rep,
        warnings=warnings,
        summary=summary,
    )


def _count_params(model: Any) -> tuple[int | None, int | None]:
    if hasattr(model, "get_nb_trainable_parameters"):
        try:
            trainable, total = model.get_nb_trainable_parameters()
            return int(trainable), int(total)
        except (TypeError, ValueError, RuntimeError, AttributeError):
            return None, None
    if hasattr(model, "parameters"):
        try:
            params = list(model.parameters())
            total = sum(int(p.numel()) for p in params)
            trainable = sum(int(p.numel()) for p in params if getattr(p, "requires_grad", False))
            return trainable, total
        except (TypeError, ValueError, RuntimeError, AttributeError):
            return None, None
    return None, None


def fine_tune_llm(
    *,
    model: Any = None,
    trainer: Any = None,
    tokenizer: Any = None,
    train_dataset: Any,
    eval_dataset: Any | None = None,
    spec: LLMFineTuneSpec | None = None,
    prompt_field: str = "prompt",
    completion_field: str = "completion",
    text_field: str = "text",
    benchmark_samples: list[str] | None = None,
    fail_on_leakage: bool = True,
    evidence_dir: str | Path | None = None,
    **train_kwargs: Any,
) -> LLMFineTuneReport:
    """
    Auditable LLM fine-tuning wrapper for Hugging Face Transformers / PEFT (LoRA/QLoRA) / TRL.
    Enforces prompt/eval/benchmark leakage checks before `trainer.train()`, instruments
    training logs via `VeriPatternHFTrainCallback`, and captures base-model/tokenizer/LoRA provenance.
    """
    tr_list = list(train_dataset)
    ev_list = list(eval_dataset) if eval_dataset is not None else None
    audit_rep = audit_llm_dataset(
        tr_list,
        ev_list,
        prompt_field=prompt_field,
        completion_field=completion_field,
        text_field=text_field,
        benchmark_samples=benchmark_samples,
    )
    if fail_on_leakage and audit_rep.has_failures:
        raise RuntimeError(f"LLM fine-tuning blocked by corpus leakage audit: {audit_rep.summary}")

    eff_spec = spec or LLMFineTuneSpec(
        base_model_id=str(getattr(getattr(model, "config", None), "_name_or_path", "custom_llm")),
        architecture=type(model).__name__ if model is not None else "custom_trainer",
    )
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        eff_spec.chat_template_sha256 = hashlib.sha256(str(tokenizer.chat_template).encode("utf-8")).hexdigest()

    ds_hash = hashlib.sha256(json.dumps([str(x) for x in tr_list[:2000]], sort_keys=True).encode("utf-8")).hexdigest()

    monitor = TrainingMonitor(framework="transformers+peft")
    cb = VeriPatternHFTrainCallback(monitor=monitor, text_field=text_field, fail_on_leakage=False)

    eval_metrics: dict[str, float] = {}
    if trainer is not None:
        if hasattr(trainer, "add_callback"):
            trainer.add_callback(cb)
        cb.on_train_begin(train_dataset=train_dataset, eval_dataset=eval_dataset)
        if hasattr(trainer, "train"):
            train_out = trainer.train(**train_kwargs)
            if hasattr(train_out, "metrics") and isinstance(train_out.metrics, dict):
                eval_metrics.update({str(k): float(v) for k, v in train_out.metrics.items() if isinstance(v, (int, float))})
        if eval_dataset is not None and hasattr(trainer, "evaluate"):
            ev_out = trainer.evaluate()
            if isinstance(ev_out, dict):
                eval_metrics.update({str(k): float(v) for k, v in ev_out.items() if isinstance(v, (int, float))})
        cb.on_train_end()
    else:
        try:
            import transformers  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                'LLM fine-tuning without a custom `trainer` requires `pip install "veripattern[llm]"`.'
            ) from exc
        raise ValueError("Pass a configured Hugging Face / TRL `trainer` instance (e.g., `SFTTrainer` or `Trainer`).")

    history = monitor.to_history()
    trainable_p, total_p = _count_params(model or getattr(trainer, "model", None))
    ratio = round((100.0 * trainable_p / total_p), 4) if (trainable_p is not None and total_p) else None

    artifact = ModelArtifactManifest(
        framework="transformers+peft" if eff_spec.peft_method else "transformers",
        estimator_class=eff_spec.architecture,
        model_sha256=hashlib.sha256(eff_spec.model_dump_json().encode("utf-8")).hexdigest(),
        parameter_count=total_p,
        trainable_parameter_count=trainable_p,
    )

    verdict = "FAIL" if (audit_rep.has_failures or history.nan_or_inf_detected) else ("WARN" if history.alerts else "PASS")
    summary = (
        f"LLM Fine-Tune {verdict} | base={eff_spec.base_model_id}@{eff_spec.base_model_revision} | "
        f"trainable={trainable_p}/{total_p} | {audit_rep.summary}"
    )
    report = LLMFineTuneReport(
        spec=eff_spec,
        dataset_fingerprint=ds_hash,
        dataset_audit=audit_rep,
        trainable_parameters=trainable_p,
        total_parameters=total_p,
        trainable_ratio_pct=ratio,
        training_history=history,
        artifact_manifest=artifact,
        evaluation_metrics=eval_metrics,
        overall_verdict=verdict,
        summary=summary,
    )

    if evidence_dir is not None:
        out = Path(evidence_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "llm-fine-tune-report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return report
