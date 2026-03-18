"""Dataset loading, serialization, and fixed-subset helpers for RankDX."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from datasets import Dataset, load_dataset

from rankdx.config import DOMAINS, FORGETTING_BENCHMARK

_LEGAL_EMPTY_LABEL = "none"
_MCQ_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_MEDMCQA_OPTIONS = ["opa", "opb", "opc", "opd"]
_ARC_KEY_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3, "1": 0, "2": 1, "3": 2, "4": 3}


def _safe_shuffle_select(dataset: Dataset, max_samples: int, seed: int) -> Dataset:
    """Shuffle and truncate a HuggingFace dataset deterministically."""

    dataset = dataset.shuffle(seed=seed)
    if max_samples and len(dataset) > max_samples:
        dataset = dataset.select(range(max_samples))
    return dataset


def _stringify(value: object) -> str:
    """Return a clean text representation for prompt serialization."""

    if value is None:
        return ""
    return str(value).strip()


def _format_choices(options: Sequence[str]) -> str:
    """Format multiple-choice options as labeled lines."""

    return "\n".join(
        f"{_MCQ_LETTERS[idx]}) {_stringify(option)}"
        for idx, option in enumerate(options)
        if _stringify(option)
    )


def _get_medmcqa_options(example: dict) -> List[str]:
    """Return MedMCQA answer options in canonical order."""

    return [_stringify(example.get(column, "")) for column in _MEDMCQA_OPTIONS]


def _get_medmcqa_answer(example: dict) -> str:
    """Return the correct MedMCQA answer text."""

    idx = int(example.get("cop", 0) or 0)
    options = _get_medmcqa_options(example)
    if 0 <= idx < len(options):
        return options[idx]
    return ""


def _get_arc_options(example: dict) -> List[str]:
    """Return ARC answer options in text order."""

    choices = example.get("choices", {})
    if isinstance(choices, dict):
        return [_stringify(text) for text in choices.get("text", [])]
    return [_stringify(item) for item in choices]


def _get_arc_answer(example: dict) -> str:
    """Return the correct ARC answer text."""

    key = _stringify(example.get("answerKey", "A"))
    options = _get_arc_options(example)
    idx = _ARC_KEY_TO_INDEX.get(key, 0)
    if 0 <= idx < len(options):
        return options[idx]
    return ""


def _format_medical_text(example: dict) -> str:
    """Serialize a medical example into plain text for divergence."""

    question = _stringify(example.get("question", ""))
    choices = _format_choices(_get_medmcqa_options(example))
    answer = _get_medmcqa_answer(example)
    parts = ["Medical question:", question, choices]
    if answer:
        parts.extend(["Answer:", answer])
    return "\n".join(part for part in parts if part)


def _format_science_text(example: dict) -> str:
    """Serialize a science example into plain text for divergence."""

    question = _stringify(example.get("question", ""))
    choices = _format_choices(_get_arc_options(example))
    answer = _get_arc_answer(example)
    parts = ["Science question:", question, choices]
    if answer:
        parts.extend(["Answer:", answer])
    return "\n".join(part for part in parts if part)


def _format_finance_text(example: dict) -> str:
    """Serialize a finance example into prompt-answer text."""

    prompt = _stringify(example.get("input", ""))
    answer = _stringify(example.get("output", ""))
    parts = ["Finance prompt:", prompt]
    if answer:
        parts.extend(["Answer:", answer])
    return "\n".join(part for part in parts if part)


def _format_code_text(example: dict) -> str:
    """Serialize a code instruction example into plain text."""

    prompt = _stringify(example.get("prompt", ""))
    extra_input = _stringify(example.get("input", ""))
    completion = _stringify(example.get("completion", ""))
    parts = ["Instruction:", prompt]
    if extra_input:
        parts.extend(["Input:", extra_input])
    if completion:
        parts.extend(["Completion:", completion])
    return "\n".join(part for part in parts if part)


def _legal_labels_to_text(labels: Sequence[object]) -> str:
    """Return stable sorted legal label tokens."""

    cleaned = sorted({str(label).strip() for label in labels if str(label).strip()})
    if not cleaned:
        return _LEGAL_EMPTY_LABEL
    return ", ".join(cleaned)


def _format_legal_text(example: dict) -> str:
    """Serialize a EURLEX legal example into plain text."""

    text = _stringify(example.get("text", ""))
    labels = _legal_labels_to_text(example.get("labels", []))
    return "\n".join(["Legal document:", text, "Labels:", labels])


def serialize_example_for_divergence(domain_name: str, example: dict) -> str:
    """Serialize one raw example into a domain-specific divergence text."""

    if domain_name == "medical":
        return _format_medical_text(example)
    if domain_name == "legal":
        return _format_legal_text(example)
    if domain_name == "code":
        return _format_code_text(example)
    if domain_name == "finance":
        return _format_finance_text(example)
    if domain_name == "science":
        return _format_science_text(example)
    raise ValueError(f"Unknown domain: {domain_name}")


def serialize_example_for_training(domain_name: str, example: dict) -> str:
    """Serialize one example into the instruction-finetuning format."""

    if domain_name == "medical":
        question = _stringify(example.get("question", ""))
        choices = _format_choices(_get_medmcqa_options(example))
        answer = _get_medmcqa_answer(example)
        user_prompt = "\n".join(
            part for part in ["Medical question:", question, choices] if part
        )
    elif domain_name == "legal":
        user_prompt = "\n".join(
            part for part in ["Legal document:", _stringify(example.get("text", ""))] if part
        )
        answer = _legal_labels_to_text(example.get("labels", []))
    elif domain_name == "code":
        prompt = _stringify(example.get("prompt", ""))
        extra_input = _stringify(example.get("input", ""))
        user_prompt = "\n".join(
            part
            for part in ["Instruction:", prompt, "Input:" if extra_input else "", extra_input]
            if part
        )
        answer = _stringify(example.get("completion", ""))
    elif domain_name == "finance":
        user_prompt = "\n".join(
            part for part in ["Finance prompt:", _stringify(example.get("input", ""))] if part
        )
        answer = _stringify(example.get("output", ""))
    elif domain_name == "science":
        question = _stringify(example.get("question", ""))
        choices = _format_choices(_get_arc_options(example))
        answer = _get_arc_answer(example)
        user_prompt = "\n".join(
            part for part in ["Science question:", question, choices] if part
        )
    else:
        raise ValueError(f"Unknown domain: {domain_name}")

    return f"### Question:\n{user_prompt}\n\n### Answer:\n{answer}"


def load_domain_dataset(
    domain_name: str,
    split: str = "train",
    max_samples: int = 2000,
    seed: int = 42,
) -> Dataset:
    """Load a domain dataset from HuggingFace and optionally subsample it."""

    if domain_name not in DOMAINS:
        raise ValueError(
            f"Unknown domain '{domain_name}'. Choose from {list(DOMAINS.keys())}."
        )

    spec = DOMAINS[domain_name]
    if split == spec["train_split"]:
        dataset_id = spec["train_dataset_id"]
        config_name = spec.get("train_config")
    else:
        dataset_id = spec["eval_dataset_id"]
        config_name = spec.get("eval_config")

    if dataset_id == "openai/openai_humaneval":
        dataset = load_dataset(dataset_id, split=split)
        if max_samples and len(dataset) > max_samples:
            dataset = dataset.select(range(max_samples))
        return dataset

    if dataset_id == "cais/mmlu":
        dataset = load_dataset(dataset_id, config_name, split=split)
        return _safe_shuffle_select(dataset, max_samples, seed)

    if config_name:
        dataset = load_dataset(dataset_id, config_name, split=split)
    else:
        dataset = load_dataset(dataset_id, split=split)
    return _safe_shuffle_select(dataset, max_samples, seed)


def select_fixed_subset(
    dataset: Dataset,
    max_samples: int,
    seed: int = 42,
    cache_path: Optional[str] = None,
) -> Dataset:
    """Select a fixed deterministic subset, optionally cached by index."""

    if max_samples <= 0 or len(dataset) <= max_samples:
        return dataset

    cache_file = Path(cache_path) if cache_path else None
    if cache_file and cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        indices = payload.get("indices", [])
        valid_indices = [int(index) for index in indices if int(index) < len(dataset)]
        if valid_indices:
            return dataset.select(valid_indices[:max_samples])

    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)
    indices = indices[:max_samples]
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps({"seed": seed, "indices": indices}, indent=2),
            encoding="utf-8",
        )
    return dataset.select(indices)


def load_domain_eval_dataset(
    domain_name: str,
    seed: int = 42,
    max_samples: Optional[int] = None,
    cache_path: Optional[str] = None,
) -> Dataset:
    """Load the deterministic evaluation subset for one domain."""

    if domain_name not in DOMAINS:
        raise ValueError(f"Unknown domain '{domain_name}'.")
    spec = DOMAINS[domain_name]
    sample_cap = max_samples or spec["max_eval_samples"]
    dataset = load_domain_dataset(
        domain_name=domain_name,
        split=spec["eval_split"],
        max_samples=0,
        seed=seed,
    )
    if spec["eval_dataset_id"] == "openai/openai_humaneval":
        if sample_cap and len(dataset) > sample_cap:
            dataset = dataset.select(range(sample_cap))
        return dataset
    return select_fixed_subset(dataset, sample_cap, seed=seed, cache_path=cache_path)


def format_for_training(dataset: Dataset, domain_name: str) -> Dataset:
    """Add an instruction-formatted ``text`` column for SFT training."""

    if domain_name not in DOMAINS:
        raise ValueError(
            f"Unknown domain '{domain_name}'. Choose from {list(DOMAINS.keys())}."
        )

    return dataset.map(
        lambda example: {"text": serialize_example_for_training(domain_name, example)},
        desc=f"Formatting {domain_name}",
    )


def prepare_divergence_texts(
    domain_name: str,
    split: str = "train",
    max_samples: int = 1000,
    seed: int = 42,
) -> List[str]:
    """Load raw domain examples and serialize them for divergence estimation."""

    dataset = load_domain_dataset(
        domain_name=domain_name,
        split=split,
        max_samples=max_samples,
        seed=seed,
    )
    texts = [
        serialize_example_for_divergence(domain_name, example)
        for example in dataset
    ]
    return [text for text in texts if text.strip()]


def load_mmlu_pro_subset(
    num_samples: int = 500,
    seed: int = 42,
    cache_path: Optional[str] = None,
) -> Dataset:
    """Load the fixed MMLU-Pro subset used for forgetting evaluation."""

    dataset = load_dataset(
        FORGETTING_BENCHMARK["dataset"],
        split=FORGETTING_BENCHMARK["split"],
    )
    return select_fixed_subset(dataset, num_samples, seed=seed, cache_path=cache_path)


def load_forgetting_benchmark(
    num_samples: int = 500,
    seed: int = 42,
    cache_path: Optional[str] = None,
) -> Tuple[List[str], List[str], List[str]]:
    """Return MMLU-Pro questions, gold answers, and subjects."""

    dataset = load_mmlu_pro_subset(
        num_samples=num_samples,
        seed=seed,
        cache_path=cache_path,
    )

    questions: List[str] = []
    answers: List[str] = []
    subjects: List[str] = []
    for example in dataset:
        options = [_stringify(option) for option in example.get("options", [])]
        option_lines = _format_choices(options)
        question = _stringify(example.get("question", ""))
        if option_lines:
            question = f"{question}\n{option_lines}"
        answer_index = example.get("answer_index")
        if answer_index is not None and int(answer_index) < len(options):
            answer = options[int(answer_index)]
        else:
            answer = _stringify(example.get("answer", ""))
        questions.append(question)
        answers.append(answer)
        subjects.append(_stringify(example.get("category", "")))
    return questions, answers, subjects


def get_reference_corpus(num_samples: int = 1000, seed: int = 42) -> List[str]:
    """Load random English Wikipedia sentences as the reference corpus."""

    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split="train",
        streaming=True,
    )

    rng = random.Random(seed)
    buffer: List[str] = []
    target_buffer_size = max(num_samples * 5, num_samples)
    for article in dataset:
        text = _stringify(article.get("text", ""))
        chunks = [
            sentence.strip()
            for sentence in text.replace("\n", ". ").split(". ")
            if len(sentence.strip()) > 20
        ]
        buffer.extend(chunks)
        if len(buffer) >= target_buffer_size:
            break

    rng.shuffle(buffer)
    return buffer[:num_samples]
