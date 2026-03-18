"""Evaluation harness for RankDX domain accuracy and forgetting analysis."""

from __future__ import annotations

import ast
import csv
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from rankdx.config import RankDXConfig
from rankdx.data_loader import load_domain_eval_dataset, load_mmlu_pro_subset
from rankdx.utils import load_json, save_json

logger = logging.getLogger(__name__)

GENERATION_CONFIG: Dict[str, Any] = {
    "max_new_tokens": 6,
    "temperature": 0.0,
    "do_sample": False,
}

CODE_GENERATION_CONFIG: Dict[str, Any] = {
    "max_new_tokens": 256,
    "temperature": 0.0,
    "do_sample": False,
}

_CHOICE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_LEGAL_LABEL_PATTERN = re.compile(r"\b\d+\b")
_IMPORT_PREAMBLE = "\n".join(
    [
        "import math",
        "import re",
        "import heapq",
        "import itertools",
        "import functools",
        "import statistics",
        "import collections",
        "from typing import *",
    ]
)

_LOG_COLUMNS = [
    "run_id",
    "status",
    "model_key",
    "domain",
    "rank",
    "alpha",
    "domain_acc",
    "domain_metric",
    "code_eval_mode",
    "mmlu_before",
    "mmlu_after",
    "delta_mmlu",
    "final_train_loss",
    "elapsed_seconds",
    "checkpoint_path",
    "metadata_path",
    "pending_path",
    "notes",
    "timestamp",
]


def _choice_labels(num_options: int) -> List[str]:
    """Return alphabetical labels for a choice list."""

    return list(_CHOICE_LETTERS[:num_options])


def _normalise_text(value: object) -> str:
    """Convert values to a stripped string."""

    if value is None:
        return ""
    return str(value).strip()


def _extract_choice_letter(text: str, valid_letters: Sequence[str]) -> str:
    """Extract the first valid choice label from a model response."""

    valid = {letter.upper() for letter in valid_letters}
    upper_text = text.upper()
    for match in re.finditer(r"\b([A-Z])\b", upper_text):
        candidate = match.group(1)
        if candidate in valid:
            return candidate
    for char in upper_text:
        if char in valid:
            return char
    return ""


def _extract_legal_labels(text: str) -> List[str]:
    """Parse numeric EURLEX labels from a model response."""

    labels = sorted(set(_LEGAL_LABEL_PATTERN.findall(text)))
    return labels


def _legal_f1_score(predicted: Sequence[str], gold: Sequence[str]) -> float:
    """Return the sample-level F1 for a legal multi-label prediction."""

    pred_set = set(predicted)
    gold_set = set(str(label) for label in gold)
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    true_positive = len(pred_set & gold_set)
    precision = true_positive / len(pred_set)
    recall = true_positive / len(gold_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _answer_index_to_letter(answer_index: object, num_options: int) -> str:
    """Map an answer index or label into a canonical letter."""

    if isinstance(answer_index, int):
        if 0 <= answer_index < num_options:
            return _CHOICE_LETTERS[answer_index]
        return ""
    answer_str = _normalise_text(answer_index).upper()
    if answer_str in _CHOICE_LETTERS[:num_options]:
        return answer_str
    if answer_str.isdigit():
        idx = int(answer_str) - 1
        if 0 <= idx < num_options:
            return _CHOICE_LETTERS[idx]
    return answer_str[:1]


def _build_choice_prompt(question: str, options: Sequence[str]) -> str:
    """Build a multiple-choice prompt that supports arbitrary option counts."""

    labels = _choice_labels(len(options))
    option_lines = "\n".join(
        f"{label}) {_normalise_text(option)}"
        for label, option in zip(labels, options)
    )
    return f"Question: {_normalise_text(question)}\n{option_lines}\nAnswer:"


def _get_device(device: Optional[str] = None) -> str:
    """Resolve the evaluation device string."""

    if device:
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class RankDXEvaluator:
    """Main evaluation API for domain accuracy, forgetting, and code eval resume."""

    def __init__(self, config: Optional[RankDXConfig] = None, device: Optional[str] = None) -> None:
        self.config = config or RankDXConfig()
        self.device = _get_device(device)
        self.config.ensure_directories()

    def baseline_path(self, model_key: str) -> Path:
        """Return the canonical saved baseline path for one base model."""

        return Path(self.config.paths["baselines"]) / f"baseline_{model_key}.json"

    def pending_eval_path(self, run_id: str) -> Path:
        """Return the pending exact-code-eval artifact path."""

        return Path(self.config.paths["pending_code_eval"]) / f"{run_id}.json"

    @staticmethod
    def _move_inputs_to_device(inputs: Any, device: str) -> Any:
        """Move tokenized model inputs to the target device."""

        if hasattr(inputs, "to"):
            return inputs.to(device)
        if isinstance(inputs, dict):
            moved = {}
            for key, value in inputs.items():
                if hasattr(value, "to"):
                    moved[key] = value.to(device)
                else:
                    moved[key] = value
            return moved
        return inputs

    def _generate_text(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        do_sample: bool = False,
    ) -> str:
        """Generate text and return only the continuation."""

        import torch

        tokenized = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )
        inputs = self._move_inputs_to_device(tokenized, self.device)
        input_ids = inputs["input_ids"]

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                pad_token_id=getattr(tokenizer, "eos_token_id", None),
            )

        new_tokens = outputs[0][input_ids.shape[1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True)

    def evaluate_multiple_choice_dataset(
        self,
        model: Any,
        tokenizer: Any,
        dataset: Iterable[dict],
        *,
        question_getter: Callable[[dict], str],
        options_getter: Callable[[dict], Sequence[str]],
        answer_getter: Callable[[dict, int], str],
    ) -> Dict[str, float]:
        """Evaluate an arbitrary multiple-choice dataset."""

        correct = 0
        total = 0
        for example in dataset:
            options = list(options_getter(example))
            if not options:
                continue
            question = question_getter(example)
            gold = answer_getter(example, len(options))
            prompt = _build_choice_prompt(question, options)
            raw = self._generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=GENERATION_CONFIG["max_new_tokens"],
                temperature=GENERATION_CONFIG["temperature"],
                do_sample=GENERATION_CONFIG["do_sample"],
            )
            predicted = _extract_choice_letter(raw, _choice_labels(len(options)))
            if predicted == gold:
                correct += 1
            total += 1

        accuracy = correct / total if total > 0 else 0.0
        return {"domain_acc": accuracy, "total": total, "correct": correct}

    def evaluate_legal_dataset(
        self,
        model: Any,
        tokenizer: Any,
        dataset: Iterable[dict],
    ) -> Dict[str, float]:
        """Evaluate EURLEX with label-set F1 as the legal domain metric."""

        scores: List[float] = []
        overlap_scores: List[float] = []
        for example in dataset:
            gold_labels = [str(label) for label in example.get("labels", [])]
            if not gold_labels:
                continue
            text = _normalise_text(example.get("text", ""))[:2500]
            prompt = (
                "Legal document:\n"
                f"{text}\n\n"
                "Return the EURLEX label ids as comma-separated integers.\n"
                "Answer:"
            )
            raw = self._generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=32,
                temperature=GENERATION_CONFIG["temperature"],
                do_sample=GENERATION_CONFIG["do_sample"],
            )
            predicted = _extract_legal_labels(raw)
            f1 = _legal_f1_score(predicted, gold_labels)
            overlap = len(set(predicted) & set(gold_labels)) / len(set(gold_labels))
            scores.append(f1)
            overlap_scores.append(overlap)

        domain_acc = float(np.mean(scores)) if scores else 0.0
        return {
            "domain_acc": domain_acc,
            "total": len(scores),
            "legal_f1": domain_acc,
            "legal_overlap": float(np.mean(overlap_scores)) if overlap_scores else 0.0,
        }

    def evaluate_code_heuristic_dataset(
        self,
        model: Any,
        tokenizer: Any,
        dataset: Iterable[dict],
    ) -> Dict[str, float]:
        """Run a fast heuristic code evaluation for session-time triage."""

        hits = 0
        total = 0
        for example in dataset:
            prompt = _normalise_text(example.get("prompt", ""))
            entry_point = _normalise_text(example.get("entry_point", ""))
            completion = self._generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=CODE_GENERATION_CONFIG["max_new_tokens"],
                temperature=CODE_GENERATION_CONFIG["temperature"],
                do_sample=CODE_GENERATION_CONFIG["do_sample"],
            )
            candidate = f"{prompt}{completion}"
            try:
                ast.parse(candidate)
                syntactic = True
            except SyntaxError:
                syntactic = False
            plausible = syntactic and (
                "return" in completion.lower() or entry_point in candidate
            )
            hits += int(plausible)
            total += 1

        return {
            "domain_acc": hits / total if total > 0 else 0.0,
            "total": total,
            "correct": hits,
            "code_eval_mode": "heuristic",
        }

    @staticmethod
    def _execute_humaneval_candidate(
        prompt: str,
        completion: str,
        test_code: str,
        entry_point: str,
        timeout_sec: int = 8,
    ) -> bool:
        """Execute one HumanEval candidate in a subprocess."""

        candidate_script = "\n\n".join(
            [
                _IMPORT_PREAMBLE,
                f"{prompt}{completion}",
                test_code,
                f"check({entry_point})",
            ]
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as handle:
            handle.write(candidate_script)
            temp_path = handle.name
        try:
            result = subprocess.run(
                [sys.executable, temp_path],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            return False
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    def evaluate_code_exact_dataset(
        self,
        model: Any,
        tokenizer: Any,
        dataset: Iterable[dict],
    ) -> Dict[str, float]:
        """Evaluate exact execution-based HumanEval pass@1."""

        passed = 0
        total = 0
        for example in dataset:
            prompt = _normalise_text(example.get("prompt", ""))
            test_code = _normalise_text(example.get("test", ""))
            entry_point = _normalise_text(example.get("entry_point", ""))
            completion = self._generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=CODE_GENERATION_CONFIG["max_new_tokens"],
                temperature=CODE_GENERATION_CONFIG["temperature"],
                do_sample=CODE_GENERATION_CONFIG["do_sample"],
            )
            passed += int(
                self._execute_humaneval_candidate(
                    prompt=prompt,
                    completion=completion,
                    test_code=test_code,
                    entry_point=entry_point,
                )
            )
            total += 1

        accuracy = passed / total if total > 0 else 0.0
        return {
            "domain_acc": accuracy,
            "total": total,
            "correct": passed,
            "code_eval_mode": "exact",
        }

    def evaluate_domain(
        self,
        model: Any,
        tokenizer: Any,
        domain_name: str,
        dataset: Iterable[dict],
        *,
        exact_code_eval: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate a domain dataset with the appropriate protocol."""

        if hasattr(model, "eval"):
            model.eval()

        if domain_name == "medical":
            return self.evaluate_multiple_choice_dataset(
                model,
                tokenizer,
                dataset,
                question_getter=lambda example: _normalise_text(example.get("question", "")),
                options_getter=lambda example: [
                    _normalise_text(example.get("options", {}).get(letter, ""))
                    if isinstance(example.get("options", {}), dict)
                    else _normalise_text(list(example.get("options", []))[idx])
                    for idx, letter in enumerate(["A", "B", "C", "D"])
                    if (
                        isinstance(example.get("options", {}), dict)
                        and example.get("options", {}).get(letter, "")
                    ) or (
                        not isinstance(example.get("options", {}), dict)
                        and idx < len(list(example.get("options", [])))
                    )
                ],
                answer_getter=lambda example, num_options: _answer_index_to_letter(
                    example.get("answer_idx", example.get("answer", "")),
                    num_options,
                ),
            )
        if domain_name == "finance":
            return self.evaluate_multiple_choice_dataset(
                model,
                tokenizer,
                dataset,
                question_getter=lambda example: _normalise_text(example.get("question", "")),
                options_getter=lambda example: [_normalise_text(option) for option in example.get("choices", [])],
                answer_getter=lambda example, num_options: _answer_index_to_letter(
                    example.get("answer", ""),
                    num_options,
                ),
            )
        if domain_name == "science":
            return self.evaluate_multiple_choice_dataset(
                model,
                tokenizer,
                dataset,
                question_getter=lambda example: _normalise_text(example.get("question", "")),
                options_getter=lambda example: [
                    _normalise_text(option)
                    for option in example.get("choices", {}).get("text", [])
                ],
                answer_getter=lambda example, num_options: _answer_index_to_letter(
                    example.get("answerKey", ""),
                    num_options,
                ),
            )
        if domain_name == "legal":
            result = self.evaluate_legal_dataset(model, tokenizer, dataset)
            result["domain_metric"] = "legal_f1"
            return result
        if domain_name == "code":
            if exact_code_eval:
                result = self.evaluate_code_exact_dataset(model, tokenizer, dataset)
            else:
                result = self.evaluate_code_heuristic_dataset(model, tokenizer, dataset)
            result["domain_metric"] = "pass@1"
            return result
        raise ValueError(f"Unknown domain: {domain_name}")

    def evaluate_mmlu_dataset(
        self,
        model: Any,
        tokenizer: Any,
        dataset: Iterable[dict],
    ) -> Dict[str, float]:
        """Evaluate a dataset following MMLU-Pro's variable-choice format."""

        if hasattr(model, "eval"):
            model.eval()

        correct = 0
        total = 0
        for example in dataset:
            options = [_normalise_text(option) for option in example.get("options", [])]
            if not options:
                continue
            prompt = _build_choice_prompt(_normalise_text(example.get("question", "")), options)
            raw = self._generate_text(
                model,
                tokenizer,
                prompt,
                max_new_tokens=GENERATION_CONFIG["max_new_tokens"],
                temperature=GENERATION_CONFIG["temperature"],
                do_sample=GENERATION_CONFIG["do_sample"],
            )
            predicted = _extract_choice_letter(raw, _choice_labels(len(options)))
            gold = _answer_index_to_letter(example.get("answer_index", example.get("answer", "")), len(options))
            if predicted == gold:
                correct += 1
            total += 1
        return {
            "accuracy": correct / total if total > 0 else 0.0,
            "total": total,
            "correct": correct,
        }

    def load_finetuned_model(self, checkpoint_path: str) -> Any:
        """Load a fine-tuned checkpoint with Unsloth for inference."""

        try:
            from unsloth import FastLanguageModel
        except (ImportError, NotImplementedError) as exc:
            raise ImportError("Unsloth is required to load fine-tuned checkpoints.") from exc

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=checkpoint_path,
            max_seq_length=self.config.train_defaults["max_seq_length"],
            load_in_4bit=True,
            dtype=None,
        )
        FastLanguageModel.for_inference(model)
        return model, tokenizer

    def load_base_model(self, model_key: str) -> Any:
        """Load one base model for baseline forgetting evaluation."""

        try:
            from unsloth import FastLanguageModel
        except (ImportError, NotImplementedError) as exc:
            raise ImportError("Unsloth is required to load base models.") from exc

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.config.models[model_key],
            max_seq_length=self.config.train_defaults["max_seq_length"],
            load_in_4bit=True,
            dtype=None,
        )
        FastLanguageModel.for_inference(model)
        return model, tokenizer

    def save_baseline(self, model_key: str, payload: Dict[str, Any]) -> str:
        """Persist a base-model MMLU baseline artifact."""

        path = self.baseline_path(model_key)
        save_json(payload, str(path))
        return str(path)

    def get_or_compute_mmlu_baseline(self, model_key: str) -> Dict[str, Any]:
        """Load a saved MMLU baseline or compute it once for the base model."""

        path = self.baseline_path(model_key)
        existing = load_json(str(path))
        if existing:
            return existing

        model, tokenizer = self.load_base_model(model_key)
        try:
            subset = load_mmlu_pro_subset(
                num_samples=self.config.forgetting_benchmark["num_samples"],
                seed=self.config.forgetting_benchmark["seed"],
                cache_path=str(path.parent / self.config.forgetting_benchmark["subset_cache_name"]),
            )
            result = self.evaluate_mmlu_dataset(model, tokenizer, subset)
            payload = {
                "model_key": model_key,
                "model_name": self.config.models[model_key],
                "accuracy": result["accuracy"],
                "num_samples": result["total"],
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            self.save_baseline(model_key, payload)
            return payload
        finally:
            self._cleanup_loaded_model(model, tokenizer)

    @staticmethod
    def _cleanup_loaded_model(model: Any, tokenizer: Any) -> None:
        """Release loaded model objects and clear CUDA cache when available."""

        del model
        del tokenizer
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def persist_pending_code_eval(self, payload: Dict[str, Any]) -> str:
        """Write a pending exact-code-eval artifact."""

        run_id = payload["run_id"]
        path = self.pending_eval_path(run_id)
        save_json(payload, str(path))
        return str(path)

    def complete_pending_code_eval(self, pending_path: str) -> Dict[str, Any]:
        """Resume exact evaluation for one pending code run."""

        payload = load_json(pending_path)
        if not payload:
            raise FileNotFoundError(f"Pending evaluation not found: {pending_path}")

        checkpoint_path = payload["checkpoint_path"]
        model, tokenizer = self.load_finetuned_model(checkpoint_path)
        try:
            dataset = load_domain_eval_dataset(
                "code",
                seed=self.config.forgetting_benchmark["seed"],
                max_samples=self.config.domains["code"]["max_eval_samples"],
            )
            domain_result = self.evaluate_code_exact_dataset(model, tokenizer, dataset)
        finally:
            self._cleanup_loaded_model(model, tokenizer)

        payload.update(
            {
                "domain_acc": domain_result["domain_acc"],
                "status": "completed",
                "code_eval_mode": "exact",
                "domain_metric": "pass@1",
                "pending_path": pending_path,
                "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        try:
            os.remove(pending_path)
        except OSError:
            pass
        return payload

    def resume_pending_code_evaluations(self, max_items: Optional[int] = None) -> List[Dict[str, Any]]:
        """Resume up to ``max_items`` pending exact code evaluations."""

        pending_dir = Path(self.config.paths["pending_code_eval"])
        if not pending_dir.exists():
            return []
        results: List[Dict[str, Any]] = []
        pending_files = sorted(pending_dir.glob("*.json"))
        if max_items is not None:
            pending_files = pending_files[:max_items]
        for pending_file in pending_files:
            results.append(self.complete_pending_code_eval(str(pending_file)))
        return results

    def evaluate_checkpoint(
        self,
        checkpoint_path: str,
        model_key: str,
        domain_name: str,
        exact_code_eval: bool = True,
        *,
        run_metadata: Optional[Dict[str, Any]] = None,
        remaining_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Load one checkpoint, evaluate it, and reuse model-level baselines."""

        run_metadata = dict(run_metadata or {})
        run_id = run_metadata.get("run_id", Path(checkpoint_path).name)

        model, tokenizer = self.load_finetuned_model(checkpoint_path)
        try:
            eval_cache_path = None
            if domain_name != "code":
                eval_cache_path = str(
                    Path(self.config.paths["analysis"])
                    / f"{domain_name}_eval_subset_seed{self.config.forgetting_benchmark['seed']}.json"
                )
            dataset = load_domain_eval_dataset(
                domain_name,
                seed=self.config.forgetting_benchmark["seed"],
                max_samples=self.config.domains[domain_name]["max_eval_samples"],
                cache_path=eval_cache_path,
            )

            should_defer_exact_code_eval = (
                domain_name == "code"
                and exact_code_eval
                and remaining_seconds is not None
                and remaining_seconds < 1200
            )
            if should_defer_exact_code_eval:
                domain_result = self.evaluate_code_heuristic_dataset(model, tokenizer, dataset)
                code_eval_mode = "heuristic"
                status = "pending_code_eval"
            else:
                domain_result = self.evaluate_domain(
                    model,
                    tokenizer,
                    domain_name,
                    dataset,
                    exact_code_eval=exact_code_eval,
                )
                code_eval_mode = domain_result.get("code_eval_mode", "n/a")
                status = "completed"

            mmlu_subset = load_mmlu_pro_subset(
                num_samples=self.config.forgetting_benchmark["num_samples"],
                seed=self.config.forgetting_benchmark["seed"],
                cache_path=str(
                    Path(self.config.paths["baselines"])
                    / self.config.forgetting_benchmark["subset_cache_name"]
                ),
            )
            mmlu_after = self.evaluate_mmlu_dataset(model, tokenizer, mmlu_subset)
        finally:
            self._cleanup_loaded_model(model, tokenizer)

        baseline = self.get_or_compute_mmlu_baseline(model_key)
        result = {
            "run_id": run_id,
            "status": status,
            "model_key": model_key,
            "model_name": self.config.models[model_key],
            "domain": domain_name,
            "domain_acc": domain_result["domain_acc"],
            "domain_metric": domain_result.get("domain_metric", "accuracy"),
            "code_eval_mode": code_eval_mode,
            "checkpoint_path": checkpoint_path,
            "metadata_path": run_metadata.get("metadata_path", ""),
            "rank": run_metadata.get("rank"),
            "alpha": run_metadata.get("alpha"),
            "final_train_loss": run_metadata.get("final_train_loss", float("nan")),
            "elapsed_seconds": run_metadata.get("elapsed_seconds", 0.0),
            "mmlu_before": baseline["accuracy"],
            "mmlu_after": mmlu_after["accuracy"],
            "delta_mmlu": mmlu_after["accuracy"] - baseline["accuracy"],
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        if status == "pending_code_eval":
            pending_payload = {**run_metadata, **result}
            result["pending_path"] = self.persist_pending_code_eval(pending_payload)
        return {**result, **domain_result}


def evaluate_domain(
    model: Any,
    tokenizer: Any,
    domain_name: str,
    dataset: Iterable[dict],
    device: str = "cuda",
    exact_code_eval: bool = False,
) -> Dict[str, Any]:
    """Compatibility wrapper around :class:`RankDXEvaluator` domain evaluation."""

    evaluator = RankDXEvaluator(device=device)
    return evaluator.evaluate_domain(
        model,
        tokenizer,
        domain_name,
        dataset,
        exact_code_eval=exact_code_eval,
    )


def evaluate_mmlu_pro(
    model: Any,
    tokenizer: Any,
    n: int = 500,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, float]:
    """Compatibility wrapper that evaluates MMLU-Pro with variable-choice prompts."""

    evaluator = RankDXEvaluator(device=device)
    dataset = load_mmlu_pro_subset(num_samples=n, seed=seed)
    return evaluator.evaluate_mmlu_dataset(model, tokenizer, dataset)


def compute_pareto_optimal_rank(
    results_df: "pandas.DataFrame",  # type: ignore[name-defined]
    domain: str,
    model_key: str,
) -> Dict[str, Any]:
    """Select the Pareto-optimal rank for a single (domain, model) slice."""

    subset = results_df[
        (results_df["domain"] == domain)
        & (results_df["model_key"] == model_key)
    ].copy()
    if "status" in subset.columns:
        subset = subset[subset["status"] == "completed"].copy()
    if subset.empty:
        raise ValueError(f"No results found for domain={domain!r}, model_key={model_key!r}.")

    acc_min, acc_max = subset["domain_acc"].min(), subset["domain_acc"].max()
    ret_min, ret_max = subset["delta_mmlu"].min(), subset["delta_mmlu"].max()
    subset["acc_norm"] = (subset["domain_acc"] - acc_min) / (acc_max - acc_min + 1e-9)
    subset["ret_norm"] = (subset["delta_mmlu"] - ret_min) / (ret_max - ret_min + 1e-9)

    def _is_pareto(row: "pandas.Series") -> bool:  # type: ignore[name-defined]
        dominated = subset[
            (subset["acc_norm"] >= row["acc_norm"])
            & (subset["ret_norm"] >= row["ret_norm"])
            & (
                (subset["acc_norm"] > row["acc_norm"])
                | (subset["ret_norm"] > row["ret_norm"])
            )
        ]
        return len(dominated) == 0

    subset["is_pareto"] = subset.apply(_is_pareto, axis=1)
    frontier = subset[subset["is_pareto"]].copy()
    frontier["hm"] = (
        2 * frontier["acc_norm"] * frontier["ret_norm"]
        / (frontier["acc_norm"] + frontier["ret_norm"] + 1e-9)
    )
    best_row = frontier.loc[frontier["hm"].idxmax()]
    return {
        "optimal_rank": int(best_row["rank"]),
        "domain_acc": float(best_row["domain_acc"]),
        "delta_mmlu": float(best_row["delta_mmlu"]),
        "harmonic_mean": float(best_row["hm"]),
        "pareto_frontier_ranks": frontier["rank"].tolist(),
    }


def sanity_check_run(
    domain_acc: float,
    delta_mmlu: float,
    checkpoint_dir: str,
) -> None:
    """Assert that a completed run falls in a reasonable range."""

    assert domain_acc > 0.25, f"Below random baseline: domain_acc={domain_acc:.3f}"
    assert -0.15 < delta_mmlu < 0.05, f"Unusual forgetting: delta_mmlu={delta_mmlu:.3f}"
    adapter = os.path.join(checkpoint_dir, "adapter_model.safetensors")
    assert os.path.exists(adapter), f"Checkpoint not saved: {adapter}"
    logger.info("Sanity checks passed: domain_acc=%.4f  delta_mmlu=%.4f", domain_acc, delta_mmlu)


def log_run_results(
    run_id: str,
    model_key: str,
    domain: str,
    rank: int,
    alpha: int,
    domain_acc: float,
    mmlu_before: float,
    mmlu_after: float,
    final_train_loss: float,
    elapsed_seconds: float,
    log_path: str,
    *,
    status: str = "completed",
    domain_metric: str = "accuracy",
    code_eval_mode: str = "n/a",
    checkpoint_path: str = "",
    metadata_path: str = "",
    pending_path: str = "",
    notes: str = "",
) -> None:
    """Append one experiment result row with evaluation metadata."""

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    file_exists = os.path.exists(log_path)
    delta_mmlu = mmlu_after - mmlu_before
    row = {
        "run_id": run_id,
        "status": status,
        "model_key": model_key,
        "domain": domain,
        "rank": rank,
        "alpha": alpha,
        "domain_acc": round(domain_acc, 6),
        "domain_metric": domain_metric,
        "code_eval_mode": code_eval_mode,
        "mmlu_before": round(mmlu_before, 6),
        "mmlu_after": round(mmlu_after, 6),
        "delta_mmlu": round(delta_mmlu, 6),
        "final_train_loss": round(final_train_loss, 6) if final_train_loss == final_train_loss else final_train_loss,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "checkpoint_path": checkpoint_path,
        "metadata_path": metadata_path,
        "pending_path": pending_path,
        "notes": notes,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(log_path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_LOG_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    logger.info("Logged run: %s  status=%s  domain_acc=%.4f", run_id, status, domain_acc)
