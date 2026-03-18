"""RankDX experiment configuration and runtime-aware path handling."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

RuntimeName = Literal["local", "colab"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_ARTIFACT_ROOT = PROJECT_ROOT / "results"
DEFAULT_COLAB_ARTIFACT_ROOT = Path("/content/drive/MyDrive/RankDX/results")
LOCAL_DIVERGENCE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


@dataclass(frozen=True)
class DomainConfig:
    """Typed domain metadata for training and evaluation."""

    train_dataset_id: str
    train_split: str
    train_config: Optional[str]
    eval_dataset_id: str
    eval_split: str
    eval_config: Optional[str]
    eval_metric: str
    max_train_samples: int
    max_eval_samples: int
    task: str


@dataclass(frozen=True)
class RuntimeMetadata:
    """Execution environment metadata shared across scripts and notebooks."""

    runtime: RuntimeName
    project_root: str
    artifact_root: str
    local_divergence_model: str = LOCAL_DIVERGENCE_MODEL


DOMAIN_CONFIGS: Dict[str, DomainConfig] = {
    "medical": DomainConfig(
        train_dataset_id="openlifescienceai/medmcqa",
        train_split="train",
        train_config=None,
        eval_dataset_id="GBaker/MedQA-USMLE-4-options",
        eval_split="test",
        eval_config=None,
        eval_metric="accuracy",
        max_train_samples=2000,
        max_eval_samples=500,
        task="multiple_choice",
    ),
    "legal": DomainConfig(
        train_dataset_id="coastalcph/lex_glue",
        train_split="train",
        train_config="eurlex",
        eval_dataset_id="coastalcph/lex_glue",
        eval_split="test",
        eval_config="eurlex",
        eval_metric="f1_overlap",
        max_train_samples=2000,
        max_eval_samples=500,
        task="multi_label",
    ),
    "code": DomainConfig(
        train_dataset_id="HuggingFaceH4/CodeAlpaca_20K",
        train_split="train",
        train_config=None,
        eval_dataset_id="openai/openai_humaneval",
        eval_split="test",
        eval_config=None,
        eval_metric="pass@1",
        max_train_samples=2000,
        max_eval_samples=164,
        task="code_generation",
    ),
    "finance": DomainConfig(
        train_dataset_id="FinGPT/fingpt-fiqa-qa",
        train_split="train",
        train_config=None,
        eval_dataset_id="cais/mmlu",
        eval_split="test",
        eval_config="econometrics",
        eval_metric="accuracy",
        max_train_samples=2000,
        max_eval_samples=500,
        task="multiple_choice",
    ),
    "science": DomainConfig(
        train_dataset_id="allenai/ai2_arc",
        train_split="train",
        train_config="ARC-Challenge",
        eval_dataset_id="allenai/ai2_arc",
        eval_split="test",
        eval_config="ARC-Challenge",
        eval_metric="accuracy",
        max_train_samples=2000,
        max_eval_samples=500,
        task="multiple_choice",
    ),
}

DOMAINS: Dict[str, Dict[str, Any]] = {
    key: asdict(value) for key, value in DOMAIN_CONFIGS.items()
}

MODELS: Dict[str, str] = {
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
    "llama1b": "meta-llama/Llama-3.2-1B-Instruct",
}

RANK_SWEEP: List[int] = [2, 4, 8, 16, 32, 64]

LORA_DEFAULTS: Dict[str, Any] = {
    "alpha_multiplier": 2,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "dropout": 0,
    "bias": "none",
}

TRAIN_DEFAULTS: Dict[str, Any] = {
    "lr": 2e-4,
    "batch_size": 2,
    "grad_accumulation": 8,
    "max_seq_length": 2048,
    "epochs": 3,
    "seed": 42,
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "cosine",
    "weight_decay": 0.01,
    "fp16": "auto",   # resolved at runtime: True on T4, False on bf16-capable GPUs
    "bf16": "auto",   # resolved at runtime: True on A100/H100, False on T4
    "optim": "adamw_8bit",
    "logging_steps": 10,
    "save_strategy": "no",
}

FORGETTING_BENCHMARK: Dict[str, Any] = {
    "dataset": "TIGER-Lab/MMLU-Pro",
    "split": "test",
    "num_samples": 500,
    "seed": 42,
    "subset_cache_name": "mmlu_pro_subset_seed42_n500.json",
}


def _path_dict(project_root: Path, artifact_root: Path) -> Dict[str, str]:
    """Return the canonical artifact path dictionary."""

    return {
        "project_root": str(project_root),
        "root": str(artifact_root),
        "artifacts": str(artifact_root),
        "results": str(artifact_root),
        "checkpoints": str(artifact_root / "checkpoints"),
        "logs": str(artifact_root / "logs"),
        "divergence": str(artifact_root / "divergence"),
        "figures": str(artifact_root / "figures"),
        "baselines": str(artifact_root / "baselines"),
        "run_metadata": str(artifact_root / "run_metadata"),
        "pending_code_eval": str(artifact_root / "pending_code_eval"),
        "analysis": str(artifact_root / "analysis"),
    }


PATHS: Dict[str, str] = _path_dict(PROJECT_ROOT, DEFAULT_LOCAL_ARTIFACT_ROOT)


@dataclass
class RankDXConfig:
    """Mutable runtime-aware wrapper around RankDX constants."""

    runtime: RuntimeName = "local"
    project_root: Optional[str] = None
    artifact_root: Optional[str] = None
    domains: Dict[str, Dict[str, Any]] = field(
        default_factory=lambda: deepcopy(DOMAINS)
    )
    models: Dict[str, str] = field(default_factory=lambda: deepcopy(MODELS))
    rank_sweep: List[int] = field(default_factory=lambda: list(RANK_SWEEP))
    lora_defaults: Dict[str, Any] = field(
        default_factory=lambda: deepcopy(LORA_DEFAULTS)
    )
    train_defaults: Dict[str, Any] = field(
        default_factory=lambda: deepcopy(TRAIN_DEFAULTS)
    )
    paths: Dict[str, str] = field(default_factory=lambda: deepcopy(PATHS))
    forgetting_benchmark: Dict[str, Any] = field(
        default_factory=lambda: deepcopy(FORGETTING_BENCHMARK)
    )
    runtime_metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        project_root = Path(self.project_root).expanduser().resolve() if self.project_root else PROJECT_ROOT
        self.project_root = str(project_root)
        self.paths = self.resolve_paths(
            runtime=self.runtime,
            project_root=self.project_root,
            artifact_root=self.artifact_root,
        )
        self.artifact_root = self.paths["root"]
        self.runtime_metadata = asdict(
            RuntimeMetadata(
                runtime=self.runtime,
                project_root=self.project_root,
                artifact_root=self.artifact_root,
            )
        )

    @staticmethod
    def resolve_paths(
        runtime: RuntimeName,
        project_root: str,
        artifact_root: Optional[str] = None,
    ) -> Dict[str, str]:
        """Resolve all artifact paths for the requested runtime."""

        project_root_path = Path(project_root).expanduser().resolve()
        if runtime == "local":
            resolved_artifact_root = (
                Path(artifact_root).expanduser()
                if artifact_root
                else project_root_path / "results"
            )
        elif runtime == "colab":
            resolved_artifact_root = (
                Path(artifact_root).expanduser()
                if artifact_root
                else DEFAULT_COLAB_ARTIFACT_ROOT
            )
        else:
            raise ValueError(f"Unsupported runtime: {runtime!r}")

        return _path_dict(project_root_path, resolved_artifact_root)

    def ensure_directories(self) -> Dict[str, str]:
        """Create artifact directories and return the resolved path map."""

        dir_keys = [
            "root",
            "checkpoints",
            "logs",
            "divergence",
            "figures",
            "baselines",
            "run_metadata",
            "pending_code_eval",
            "analysis",
        ]
        for key in dir_keys:
            Path(self.paths[key]).mkdir(parents=True, exist_ok=True)
        return self.paths

    def lora_alpha(self, rank: int) -> int:
        """Return the fixed alpha derived from rank."""

        return rank * self.lora_defaults["alpha_multiplier"]

    def effective_batch_size(self) -> int:
        """Return the global batch size after gradient accumulation."""

        return (
            self.train_defaults["batch_size"]
            * self.train_defaults["grad_accumulation"]
        )


cfg = RankDXConfig()
