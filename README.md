# RankDX: Predicting Optimal LoRA Rank from Domain Divergence Metrics

> **Before you train, measure the distance.**
> RankDX is the first diagnostic framework that predicts the optimal LoRA rank for domain adaptation *before any training occurs*, using only lightweight domain divergence metrics.

**Target Venue**: ACL 2026 / EMNLP 2026 Workshop Track
**Models**: Qwen2.5-3B-Instruct · Llama-3.2-1B-Instruct
**Experiment Scale**: 5 domains × 6 ranks × 2 models = **60 runs**

---

## Table of Contents

1. [Research Overview](#1-research-overview)
2. [Project Structure](#2-project-structure)
3. [Environment Setup](#3-environment-setup)
4. [Phase 1 — Domain Divergence Measurement](#4-phase-1--domain-divergence-measurement)
5. [Phase 2 — QLoRA Rank Sweep (Colab)](#5-phase-2--qlora-rank-sweep-colab)
6. [Phase 3 — Analysis & Predictive Model](#6-phase-3--analysis--predictive-model)
7. [Experiment Tracking & Reproducibility](#7-experiment-tracking--reproducibility)
8. [Evaluation Protocol](#8-evaluation-protocol)
9. [Expected Results](#9-expected-results)
10. [Troubleshooting](#10-troubleshooting)
11. [Citation](#11-citation)

---

## 1. Research Overview

### Key Insight

LoRA rank selection is currently **fully ad hoc**: researchers grid-search over `r ∈ {4, 8, 16, 32, 64}`, requiring 5 full training runs per domain (~10–15 GPU hours on Colab T4 per domain). RankDX asks: *can we predict the necessary rank from the data alone, before training?*

### Theoretical Foundation

```
Domain Distance Increases
        ↓
Intrinsic Dimension (d₉₀) Increases    ← Aghajanyan et al. (ACL 2021)
        ↓
Optimal LoRA Rank Increases             ← Biderman et al. (TMLR 2024)
        ↓
RankDX measures distance → predicts rank
```

### Contributions

| ID | Contribution | Type |
|----|-------------|------|
| C1 | First diagnostic framework predicting optimal LoRA rank from pre-training domain divergence | Methodology |
| C2 | Systematic 60-run rank sweep dataset (5 domains × 6 ranks × 2 models) | Empirical |
| C3 | Comparative analysis of 5 divergence metrics as rank predictors | Analysis |
| C4 | Rank recommendation lookup table (single forward pass replaces 5× grid search) | Practical |

### Research Questions

| RQ | Question | Success Criterion |
|----|----------|-------------------|
| RQ1 | Do the 5 metrics produce consistent domain distance ordering? | ≥4/5 metrics agree on ordering |
| RQ2 | Is there a statistically significant correlation between divergence and optimal rank? | Pearson r > 0.70, p < 0.05 |
| RQ3 | Does the rank–divergence relationship generalize across model families? | Spearman ρ > 0.70 between models |
| RQ4 | Does the RankDX lookup table match grid search within 2pp accuracy? | Δ domain accuracy < 2pp |

---

## 2. Project Structure

```
RankDX/
├── rankdx/
│   ├── __init__.py
│   ├── config.py                   # All experiment configs (dataclasses)
│   ├── data_loader.py              # HuggingFace dataset loading & preprocessing
│   ├── utils.py                    # Seed setting, logging, GPU memory helpers
│   ├── divergence_metrics.py       # DivergenceCalculator: 5 distance metrics
│   ├── qlora_trainer.py            # QLoRA training pipeline (Unsloth)
│   ├── evaluator.py                # Domain accuracy + MMLU-Pro harness
│   ├── analysis.py                 # Statistical analysis + predictive model
│   └── visualize.py                # Figure 1–3 generation
├── scripts/
│   ├── run_cpu_divergence.py       # CPU-only metrics (JS, Vocab)
│   ├── run_gpu_divergence.py       # GPU metrics (Embedding, PPL, Probe) — M4 MPS
│   └── build_divergence_matrix.py  # Merge partial results → divergence_matrix.json
├── notebooks/
│   └── colab_runner.ipynb          # Colab session orchestrator
├── results/
│   ├── divergence/
│   │   ├── cpu_metrics_partial.json
│   │   ├── gpu_metrics_partial.json
│   │   └── divergence_matrix.json  # ★ Final Phase 1 output
│   ├── checkpoints/                # LoRA adapters (Google Drive backed)
│   ├── experiment_log.csv          # All 60 runs results
│   └── figures/
│       ├── divergence_heatmap.png
│       ├── rank_accuracy_curves.pdf
│       ├── divergence_rank_scatter.pdf
│       └── pareto_frontiers/
├── tests/
│   └── test_pipeline.py
├── requirements_colab.txt          # Colab T4 GPU environment
├── requirements_m4.txt             # M4 Mac (MPS backend) environment
└── CLAUDE.md                       # Claude Code project instructions
```

> **Note — Dataset Substitutions from Original Proposal**
>
> Two datasets from the original Research Proposal were replaced due to access issues:
> - **Legal**: `nguha/legalbench` → `coastalcph/lex_glue` (eurlex config) — legalbench uses unsupported loading scripts
> - **Code**: `Magicoder-Evol` → `HuggingFaceH4/CodeAlpaca_20K` — Magicoder is a gated dataset requiring access approval
>
> These substitutions preserve the domain distance spectrum (legal terminology, code syntax) while using publicly accessible datasets.

---

## 3. Environment Setup

### 3.1 M4 Mac (Phase 1 — Divergence Measurement)

```bash
# Python 3.11+ recommended
conda create -n rankdx python=3.11
conda activate rankdx

pip install -r requirements_m4.txt
```

**`requirements_m4.txt`:**
```
torch==2.3.0          # MPS backend for Apple Silicon
transformers==4.44.0
datasets==2.20.0
sentence-transformers==3.0.1   # BGE-small-en-v1.5
scikit-learn==1.5.1
scipy==1.13.0
numpy==1.26.4
pandas==2.2.2
matplotlib==3.9.0
seaborn==0.13.2
tqdm==4.66.4
huggingface_hub==0.24.0
```

**Verify MPS availability:**
```python
import torch
print(torch.backends.mps.is_available())   # Should print: True
print(torch.backends.mps.is_built())       # Should print: True
```

### 3.2 Colab Pro T4 (Phase 2 — Rank Sweep)

Open `notebooks/colab_runner.ipynb` on Colab and run Cell 1:

```python
# Cell 1 — Install dependencies
!pip install unsloth==2024.9.post4
!pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
!pip install --no-deps trl peft accelerate bitsandbytes
!pip install datasets==2.20.0 evaluate==0.4.2

# Verify GPU
import torch
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
# Expected: GPU: Tesla T4, VRAM: ~16.0 GB
```

**VRAM Budget (Qwen2.5-3B, 4-bit QLoRA):**
| Rank | Trainable Params | VRAM Usage |
|------|-----------------|------------|
| r=2  | ~0.3M | ~6.5 GB |
| r=4  | ~0.6M | ~6.6 GB |
| r=8  | ~1.2M | ~6.7 GB |
| r=16 | ~2.4M | ~7.0 GB |
| r=32 | ~4.8M | ~7.5 GB |
| r=64 | ~9.6M | ~8.5 GB |

> ✅ All ranks fit safely within 16 GB T4 VRAM.

### 3.3 HuggingFace Authentication

```bash
# Required for Llama-3.2 (gated model)
huggingface-cli login
# Enter your HF token with read access to meta-llama/Llama-3.2-1B-Instruct
```

---

## 4. Phase 1 — Domain Divergence Measurement

> **Platform**: M4 Mac (MPS backend)
> **Total time**: ~3–4 hours for all 5 domains
> **Output**: `results/divergence/divergence_matrix.json`

### 4.1 Overview of 5 Metrics

| Metric | Range | Compute Cost | Theoretical Basis |
|--------|-------|-------------|------------------|
| PPL Gap | [0, ∞) | ~20 min/domain (MPS) | Moore & Lewis, 2010 |
| JS Divergence | [0, log(2)] | ~3 min/domain (CPU) | Ruder & Plank, 2017 |
| Vocab Distance | [0, 1] | ~2 min/domain (CPU) | Blitzer et al., 2006 |
| Embedding Distance | [0, 2] | ~10 min/domain (MPS) | Sentence-BERT |
| Probe Distance | [0, 1] | ~15 min/domain (MPS+CPU) | Ben-David et al., 2010 |

### 4.2 Recommended Execution Order

⚠️ **Critical**: Never load BGE-small and Qwen1.5B simultaneously — this exceeds M4 16GB RAM.

```bash
# Step 1: CPU-only metrics (no GPU memory)
python scripts/run_cpu_divergence.py

# Step 2: GPU metrics (sequential, with memory cleanup between models)
python scripts/run_gpu_divergence.py

# Step 3: Merge all results into final matrix
python scripts/build_divergence_matrix.py
```

### 4.3 `divergence_metrics.py` — Simplified Reference

> The code below is a **simplified reference** from the original design. The actual `rankdx/divergence_metrics.py` is more robust: it uses batch PPL computation, manages LLM/BGE model lifecycles to stay within M4 16GB RAM, supports CUDA 4-bit quantization, and includes crash recovery. See the source file for the full implementation.

```python
# rankdx/divergence_metrics.py

import gc
import json
import logging
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.spatial.distance import cosine
from scipy.special import rel_entr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
from collections import Counter

logger = logging.getLogger(__name__)


class DivergenceCalculator:
    """
    Computes 5 domain divergence metrics between a target domain corpus
    and a reference corpus (Wikipedia snippets).

    All metrics are training-free and computed in a single pass.
    """

    REFERENCE_PPL_CACHE: Dict[str, float] = {}   # avoids re-computing for each domain

    def compute_ppl_gap(
        self,
        domain_texts: List[str],
        reference_texts: List[str],
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",   # lighter than 3B for measurement
        device: str = "mps",
    ) -> Dict:
        """
        PPL Gap = PPL_model(domain_corpus) - PPL_model(reference_corpus)
        Higher gap → model finds domain more 'surprising' → larger divergence.

        Returns:
            {"ppl_domain": float, "ppl_reference": float, "ppl_gap": float}
        """
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map=device
        )
        model.eval()

        def _compute_ppl(texts: List[str]) -> float:
            total_log_prob, total_tokens = 0.0, 0
            with torch.no_grad():
                for text in texts:
                    inputs = tokenizer(
                        text, return_tensors="pt", truncation=True, max_length=512
                    ).to(device)
                    outputs = model(**inputs, labels=inputs["input_ids"])
                    n_tokens = inputs["input_ids"].shape[1]
                    total_log_prob += outputs.loss.item() * n_tokens
                    total_tokens += n_tokens
            return float(np.exp(total_log_prob / total_tokens))

        ppl_domain = _compute_ppl(domain_texts[:200])    # 200 samples sufficient
        ppl_ref = _compute_ppl(reference_texts[:200])

        # Cleanup to free MPS memory before next metric
        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

        result = {
            "ppl_domain": ppl_domain,
            "ppl_reference": ppl_ref,
            "ppl_gap": ppl_domain - ppl_ref,
        }
        assert result["ppl_gap"] >= 0 or abs(result["ppl_gap"]) < 50, \
            f"Unexpected negative PPL gap: {result['ppl_gap']:.2f}"
        return result

    def compute_js_divergence(
        self,
        domain_texts: List[str],
        reference_texts: List[str],
        top_k: int = 10_000,
    ) -> Dict:
        """
        Jensen-Shannon Divergence over top-k token frequency distributions.
        Symmetric, bounded [0, log(2)]. CPU-only.

        Returns:
            {"js_divergence": float}  — range [0, ~0.693]
        """
        def _token_freq(texts: List[str]) -> Counter:
            tokens = " ".join(texts).lower().split()
            return Counter(tokens)

        freq_domain = _token_freq(domain_texts)
        freq_ref = _token_freq(reference_texts)

        # Build shared vocabulary from top_k tokens of each
        vocab = set(
            [w for w, _ in freq_domain.most_common(top_k)]
            + [w for w, _ in freq_ref.most_common(top_k)]
        )

        def _to_dist(freq: Counter, vocab: set) -> np.ndarray:
            counts = np.array([freq.get(w, 0) for w in vocab], dtype=float)
            counts += 1e-10   # Laplace smoothing
            return counts / counts.sum()

        p = _to_dist(freq_domain, vocab)
        q = _to_dist(freq_ref, vocab)
        m = (p + q) / 2

        js = 0.5 * np.sum(rel_entr(p, m)) + 0.5 * np.sum(rel_entr(q, m))

        assert 0.0 <= js <= np.log(2) + 1e-6, f"JS out of range: {js:.4f}"
        return {"js_divergence": float(js)}

    def compute_vocab_overlap(
        self,
        domain_texts: List[str],
        reference_texts: List[str],
        top_k: int = 5_000,
    ) -> Dict:
        """
        Vocabulary Distance = 1 - Jaccard(top_k_domain, top_k_ref).
        Most interpretable metric. CPU-only.

        Returns:
            {"vocab_overlap": float, "vocab_distance": float}  — distance range [0, 1]
        """
        def _top_tokens(texts: List[str], k: int) -> set:
            freq = Counter(" ".join(texts).lower().split())
            return {w for w, _ in freq.most_common(k)}

        set_d = _top_tokens(domain_texts, top_k)
        set_r = _top_tokens(reference_texts, top_k)

        jaccard = len(set_d & set_r) / len(set_d | set_r)
        distance = 1.0 - jaccard

        assert 0.0 <= distance <= 1.0, f"Vocab distance out of range: {distance:.4f}"
        return {"vocab_overlap": float(jaccard), "vocab_distance": float(distance)}

    def compute_embedding_distance(
        self,
        domain_texts: List[str],
        reference_texts: List[str],
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str = "mps",
        batch_size: int = 64,
    ) -> Dict:
        """
        Embedding Distance = 1 - cosine_similarity(mean_embed(domain), mean_embed(ref)).
        Captures semantic-level divergence, complementary to JS (lexical).

        Returns:
            {"embedding_distance": float}  — range [0, 2]
        """
        embedder = SentenceTransformer(model_name, device=device)

        mean_domain = embedder.encode(
            domain_texts[:500], batch_size=batch_size, show_progress_bar=True
        ).mean(axis=0)
        mean_ref = embedder.encode(
            reference_texts[:500], batch_size=batch_size, show_progress_bar=True
        ).mean(axis=0)

        distance = float(cosine(mean_domain, mean_ref))   # scipy cosine = 1 - cos_sim

        del embedder
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

        assert 0.0 <= distance <= 2.0 + 1e-6, f"Embedding distance out of range: {distance:.4f}"
        return {"embedding_distance": distance}

    def compute_probe_accuracy(
        self,
        domain_texts: List[str],
        reference_texts: List[str],
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "mps",
        n_samples: int = 300,
    ) -> Dict:
        """
        Probe Distance (Proxy A-distance): linear probe on frozen LLM representations.
        probe_distance = 2 * (probe_accuracy - 0.5)
        50% accuracy → distance 0.0 (indistinguishable)
        100% accuracy → distance 1.0 (perfectly separated)

        Returns:
            {"probe_accuracy": float, "probe_distance": float}  — distance range [0, 1]
        """
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map=device,
            output_hidden_states=True
        )
        model.eval()

        def _extract_repr(texts: List[str]) -> np.ndarray:
            reprs = []
            with torch.no_grad():
                for text in texts[:n_samples]:
                    inputs = tokenizer(
                        text, return_tensors="pt", truncation=True, max_length=256
                    ).to(device)
                    out = model(**inputs)
                    # Mean-pool last hidden state (excluding padding)
                    hidden = out.hidden_states[-1][0]   # (seq_len, hidden)
                    reprs.append(hidden.mean(0).cpu().float().numpy())
            return np.stack(reprs)

        X_domain = _extract_repr(domain_texts)
        X_ref = _extract_repr(reference_texts)
        X = np.vstack([X_domain, X_ref])
        y = np.array([1] * len(X_domain) + [0] * len(X_ref))

        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()

        clf = LogisticRegression(max_iter=500, C=1.0)
        accuracy = cross_val_score(clf, X, y, cv=5, scoring="accuracy").mean()
        distance = float(2 * (accuracy - 0.5))

        assert 0.0 <= distance <= 1.0 + 1e-6, f"Probe distance out of range: {distance:.4f}"
        return {"probe_accuracy": float(accuracy), "probe_distance": float(max(0.0, distance))}

    def compute_all(
        self,
        domain_name: str,
        domain_texts: List[str],
        reference_texts: List[str],
        save_path: str = None,
    ) -> Dict:
        """
        Run all 5 metrics and return a unified result dict.
        Saves intermediate results after each metric for crash recovery.
        """
        results = {"domain": domain_name}

        steps = [
            ("js_divergence",       self.compute_js_divergence),
            ("vocab_overlap",       self.compute_vocab_overlap),
            ("embedding_distance",  self.compute_embedding_distance),
            ("probe_accuracy",      self.compute_probe_accuracy),
            ("ppl_gap",             self.compute_ppl_gap),   # heaviest — run last
        ]

        for metric_name, func in steps:
            logger.info(f"[{domain_name}] Computing {metric_name}...")
            result = func(domain_texts, reference_texts)
            results.update(result)

            # Crash recovery: save after each metric
            if save_path:
                with open(save_path, "w") as f:
                    json.dump(results, f, indent=2)
            logger.info(f"[{domain_name}] {metric_name} done: {result}")

        return results
```

### 4.4 Running Divergence Measurement

```python
# scripts/run_cpu_divergence.py

from rankdx.config import RankDXConfig
from rankdx.data_loader import load_domain_data, load_reference_corpus
from rankdx.divergence_metrics import DivergenceCalculator

config = RankDXConfig()
calc = DivergenceCalculator()
ref_texts = load_reference_corpus(n=500)   # Wikipedia snippets, seed=42

for domain_name in config.DOMAINS:
    domain_texts = load_domain_data(domain_name, split="train", n=500)
    results = {
        **calc.compute_js_divergence(domain_texts, ref_texts),
        **calc.compute_vocab_overlap(domain_texts, ref_texts),
    }
    save_path = f"results/divergence/cpu_{domain_name}.json"
    with open(save_path, "w") as f:
        import json; json.dump(results, f, indent=2)
    print(f"✅ {domain_name}: {results}")
```

### 4.5 Expected `divergence_matrix.json` Format

```json
{
  "medical": {
    "ppl_gap": 287.4,
    "js_divergence": 0.421,
    "vocab_distance": 0.673,
    "embedding_distance": 0.312,
    "probe_distance": 0.764,
    "probe_accuracy": 0.882
  },
  "legal":   { "ppl_gap": 198.1, ... },
  "code":    { "ppl_gap": 512.3, ... },
  "finance": { "ppl_gap": 134.7, ... },
  "science": { "ppl_gap": 72.5,  ... }
}
```

---

## 5. Phase 2 — QLoRA Rank Sweep (Colab)

> **Platform**: Google Colab Pro (T4 16GB GPU)
> **Total runs**: 60 (5 domains × 6 ranks × 2 models)
> **Total GPU time**: ~75 Colab hours across ~30 sessions

### 5.1 Fixed Hyperparameters

The following values are **never changed** across any run. This is critical for isolating the effect of rank (Lee et al., 2026).

> In the actual code, these are split across `TRAIN_DEFAULTS` and `LORA_DEFAULTS` dicts in `config.py`. The combined view is shown below for clarity. The training pipeline (`qlora_trainer.py`) merges both at runtime.

```python
# rankdx/config.py  — Combined fixed hyperparameters (do not modify)

# Training defaults (TRAIN_DEFAULTS)
TRAIN_DEFAULTS = {
    "lr":                   2e-4,        # ← NEVER tie to rank (Lee et al. 2026)
    "batch_size":           2,
    "grad_accumulation":    8,           # effective batch = 16
    "epochs":               3,
    "max_seq_length":       2048,
    "lr_scheduler_type":    "cosine",
    "warmup_ratio":         0.03,
    "seed":                 42,          # fixed everywhere
    "fp16":                 True,        # T4 does not support bf16
    "weight_decay":         0.01,
    "optim":                "adamw_8bit",
    "save_strategy":        "no",        # save manually after training completes
}

# LoRA defaults (LORA_DEFAULTS)
LORA_DEFAULTS = {
    "alpha_multiplier":     2,           # lora_alpha = rank * 2
    "dropout":              0,
    "bias":                 "none",
    "target_modules": [                  # ALL linear layers (Biderman et al. 2024)
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
}

RANK_SWEEP = [2, 4, 8, 16, 32, 64]          # 6 levels
```

### 5.2 Implementing `qlora_trainer.py`

```python
# rankdx/qlora_trainer.py

import json
import logging
import os
import time
from datetime import datetime
from typing import Dict, Tuple

import torch
from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments

from rankdx.config import RankDXConfig, FIXED_HYPERPARAMS, get_alpha

logger = logging.getLogger(__name__)
config = RankDXConfig()


class QLoRATrainer:
    """
    QLoRA fine-tuning pipeline using Unsloth (2× faster than standard PEFT).
    Each run is fully reproducible via run_id and fixed seed.
    """

    def __init__(self, model_key: str):
        """
        Args:
            model_key: "qwen3b" or "llama1b"
        """
        assert model_key in config.MODELS, f"Unknown model: {model_key}"
        self.model_key = model_key
        self.model_id = config.MODELS[model_key]
        self.model = None
        self.tokenizer = None

    def load_model(self, rank: int) -> Tuple:
        """Load 4-bit quantized model with LoRA adapters."""
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_id,
            max_seq_length=FIXED_HYPERPARAMS["max_seq_length"],
            dtype=None,                  # auto-detect (fp16 on T4)
            load_in_4bit=True,           # NF4 quantization (QLoRA)
        )

        model = FastLanguageModel.get_peft_model(
            model,
            r=rank,
            lora_alpha=get_alpha(rank),
            lora_dropout=FIXED_HYPERPARAMS["lora_dropout"],
            bias=FIXED_HYPERPARAMS["bias"],
            target_modules=FIXED_HYPERPARAMS["target_modules"],
            use_gradient_checkpointing="unsloth",   # reduces VRAM ~30%
            random_state=FIXED_HYPERPARAMS["seed"],
        )

        self.model = model
        self.tokenizer = tokenizer
        logger.info(f"Loaded {self.model_id} with rank={rank}, alpha={get_alpha(rank)}")
        return model, tokenizer

    def train(self, domain_name: str, rank: int, dataset, run_id: str) -> Dict:
        """
        Run one training experiment and save all artifacts.

        Args:
            domain_name: one of config.DOMAINS keys
            rank: LoRA rank (must be in RANK_SWEEP)
            dataset: HuggingFace Dataset with 'text' column
            run_id: unique identifier, e.g. "qwen3b_medical_r16_20251015_143022"

        Returns:
            Dict with final training loss and metadata
        """
        assert rank in [2, 4, 8, 16, 32, 64], f"Rank {rank} not in RANK_SWEEP"

        output_dir = os.path.join(config.PATHS.checkpoints, run_id)
        os.makedirs(output_dir, exist_ok=True)

        training_args = TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=FIXED_HYPERPARAMS["batch_size"],
            gradient_accumulation_steps=FIXED_HYPERPARAMS["gradient_accumulation"],
            num_train_epochs=FIXED_HYPERPARAMS["epochs"],
            learning_rate=FIXED_HYPERPARAMS["learning_rate"],
            lr_scheduler_type=FIXED_HYPERPARAMS["lr_scheduler"],
            warmup_ratio=FIXED_HYPERPARAMS["warmup_ratio"],
            fp16=FIXED_HYPERPARAMS["fp16"],
            logging_steps=10,
            save_strategy="epoch",
            seed=FIXED_HYPERPARAMS["seed"],
            report_to="none",           # no wandb during sweep
        )

        trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=dataset,
            dataset_text_field="text",
            max_seq_length=FIXED_HYPERPARAMS["max_seq_length"],
            args=training_args,
        )

        start_time = time.time()
        train_result = trainer.train()
        elapsed = time.time() - start_time

        # Save all artifacts
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        metadata = {
            "run_id": run_id,
            "model_key": self.model_key,
            "model_id": self.model_id,
            "domain": domain_name,
            "rank": rank,
            "alpha": get_alpha(rank),
            "final_train_loss": train_result.training_loss,
            "elapsed_seconds": elapsed,
            "timestamp": datetime.now().isoformat(),
            "hyperparams": FIXED_HYPERPARAMS,
        }
        with open(os.path.join(output_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(
            f"✅ {run_id} | loss={train_result.training_loss:.4f} | "
            f"time={elapsed/60:.1f}min"
        )
        return metadata

    def cleanup(self) -> None:
        """Free GPU memory between runs."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        torch.cuda.empty_cache()
        import gc; gc.collect()
        logger.info("GPU memory cleared.")
```

### 5.3 Colab Session Strategy

Each Colab session handles **2 runs** to stay within the 3-hour limit:

| Session | Runs | Model | Ranks |
|---------|------|-------|-------|
| 0 | Baselines only | Both | No LoRA |
| 1–5 | 2 runs each | Qwen3B | r=2, r=4 |
| 6–10 | 2 runs each | Qwen3B | r=8, r=16 |
| 11–15 | 2 runs each | Qwen3B | r=32, r=64 |
| 16–20 | 3 runs each | Llama1B | r=2, r=4, r=8 |
| 21–25 | 3 runs each | Llama1B | r=16, r=32, r=64 |
| 26 | Reruns + eval | Both | As needed |

**Crash Recovery**: The Colab runner auto-detects completed runs:

```python
# notebooks/colab_runner.ipynb — Cell 3: Session Plan

import pandas as pd, os

log_path = "/content/drive/MyDrive/RankDX/results/experiment_log.csv"
completed = set()
if os.path.exists(log_path):
    df = pd.read_csv(log_path)
    completed = set(df["run_id"].tolist())

all_runs = [
    f"{model}_{domain}_r{rank}"
    for model in ["qwen3b", "llama1b"]
    for domain in ["medical", "legal", "code", "finance", "science"]
    for rank in [2, 4, 8, 16, 32, 64]
]

remaining = [r for r in all_runs if r not in completed]
print(f"Completed: {len(completed)}/60")
print(f"Remaining: {remaining[:4]}")   # next 4 runs
```

### 5.4 Run ID Convention

```python
def make_run_id(model_key: str, domain: str, rank: int) -> str:
    """
    Format: {model}_{domain}_r{rank}_{YYYYMMDD}_{HHMMSS}
    Example: qwen3b_medical_r16_20251015_143022
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{model_key}_{domain}_r{rank}_{ts}"
```

---

## 6. Phase 3 — Analysis & Predictive Model

> **Platform**: M4 Mac (local, after all 60 runs complete)
> **Input**: `results/experiment_log.csv` + `results/divergence/divergence_matrix.json`
> **Output**: Figures 1–3, lookup table, correlation tables

### 6.1 Pareto-Optimal Rank Selection

Do not simply pick the rank with highest domain accuracy. Use the accuracy–retention Pareto frontier:

```python
# rankdx/evaluator.py

import numpy as np
import pandas as pd
from typing import Dict


def compute_pareto_optimal_rank(
    results_df: pd.DataFrame,
    domain: str,
    model_key: str,
) -> Dict:
    """
    Find Pareto-optimal rank balancing domain accuracy and knowledge retention.

    Pareto frontier: no other rank r' has both higher accuracy AND less forgetting.
    Among frontier points, select rank with maximum harmonic mean of normalized scores.
    """
    subset = results_df[
        (results_df["domain"] == domain) & (results_df["model_key"] == model_key)
    ].copy()

    # Normalize both objectives to [0, 1]
    acc_min, acc_max = subset["domain_acc"].min(), subset["domain_acc"].max()
    ret_min, ret_max = subset["delta_mmlu"].min(), subset["delta_mmlu"].max()

    subset["acc_norm"] = (subset["domain_acc"] - acc_min) / (acc_max - acc_min + 1e-9)
    # Retention: higher delta_mmlu (less forgetting) = better
    subset["ret_norm"] = (subset["delta_mmlu"] - ret_min) / (ret_max - ret_min + 1e-9)

    # Identify Pareto frontier
    def is_pareto(row, df):
        dominated = df[
            (df["acc_norm"] >= row["acc_norm"]) &
            (df["ret_norm"] >= row["ret_norm"]) &
            ((df["acc_norm"] > row["acc_norm"]) | (df["ret_norm"] > row["ret_norm"]))
        ]
        return len(dominated) == 0

    subset["is_pareto"] = subset.apply(lambda r: is_pareto(r, subset), axis=1)
    frontier = subset[subset["is_pareto"]]

    # Select rank with maximum harmonic mean on frontier
    frontier = frontier.copy()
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
```

### 6.2 Correlation Analysis

```python
# rankdx/analysis.py

import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut
from typing import Dict


DIVERGENCE_METRICS = ["ppl_gap", "js_divergence", "vocab_distance",
                       "embedding_distance", "probe_distance"]


def compute_divergence_rank_correlations(optimal_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Pearson r and Spearman ρ between each divergence metric and optimal rank.
    optimal_df must have columns: [domain, model_key, optimal_rank, ppl_gap, js_divergence, ...]

    Returns DataFrame with columns: [metric, pearson_r, pearson_p, spearman_rho, spearman_p]
    """
    rows = []
    for metric in DIVERGENCE_METRICS:
        x = optimal_df[metric].values
        y = optimal_df["optimal_rank"].values
        pr, pp = pearsonr(x, y)
        sr, sp = spearmanr(x, y)
        rows.append({
            "metric": metric,
            "pearson_r": round(pr, 4),
            "pearson_p": round(pp, 4),
            "spearman_rho": round(sr, 4),
            "spearman_p": round(sp, 4),
            "significant": pp < 0.05,
        })
    return pd.DataFrame(rows).sort_values("pearson_r", ascending=False)


def fit_predictive_model(optimal_df: pd.DataFrame) -> Dict:
    """
    Fit a log-linear regression: optimal_rank ~ α * log(ppl_gap) + β
    Validated with Leave-One-Out CV (10 data points: 5 domains × 2 models).

    Returns: {"model": fitted LinearRegression, "loo_mae": float, "loo_predictions": list}
    """
    X = np.log(optimal_df["ppl_gap"].values + 1).reshape(-1, 1)
    y = optimal_df["optimal_rank"].values

    loo = LeaveOneOut()
    predictions, actuals = [], []

    for train_idx, test_idx in loo.split(X):
        reg = LinearRegression()
        reg.fit(X[train_idx], y[train_idx])
        pred = reg.predict(X[test_idx])[0]
        predictions.append(pred)
        actuals.append(y[test_idx][0])

    loo_mae = float(np.mean(np.abs(np.array(predictions) - np.array(actuals))))

    # Fit final model on all data
    final_model = LinearRegression()
    final_model.fit(X, y)

    print(f"LOO MAE: {loo_mae:.2f} rank points")
    print(f"Model: rank = {final_model.coef_[0]:.2f} * log(PPL_Gap) + {final_model.intercept_:.2f}")

    return {
        "model": final_model,
        "loo_mae": loo_mae,
        "loo_predictions": predictions,
        "loo_actuals": actuals,
    }


def generate_lookup_table(optimal_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate the RankDX rank recommendation lookup table.
    Bins PPL Gap into intervals and recommends rank for each model family.

    PPL Gap bins:
        < 100       → very low divergence
        100–200     → moderate divergence
        200–350     → high divergence
        > 350       → very high divergence (code-like)
    """
    bins = [0, 100, 200, 350, float("inf")]
    labels = ["< 100", "100–200", "200–350", "> 350"]
    optimal_df = optimal_df.copy()
    optimal_df["ppl_bin"] = pd.cut(optimal_df["ppl_gap"], bins=bins, labels=labels)

    table = optimal_df.groupby(["ppl_bin", "model_key"])["optimal_rank"].median().unstack()
    table.columns.name = None
    return table.round(0).astype(int)
```

### 6.3 Generating Figures

```bash
# After all 60 runs are complete
python -c "
from rankdx.analysis import load_experiment_data, find_optimal_ranks, \
    compute_divergence_rank_correlations, fit_predictive_model, generate_lookup_table
from rankdx.visualize import plot_divergence_rank_scatter, plot_rank_accuracy_curves, \
    plot_lookup_heatmap
from rankdx.config import RankDXConfig

config = RankDXConfig()
df = load_experiment_data(config)
optimal_df = find_optimal_ranks(df)

corr_table = compute_divergence_rank_correlations(optimal_df)
print(corr_table.to_string())

model_results = fit_predictive_model(optimal_df)
lookup_table = generate_lookup_table(optimal_df)
print(lookup_table)

plot_divergence_rank_scatter(optimal_df, save_path='results/figures/divergence_rank_scatter.pdf')
plot_rank_accuracy_curves(df, save_path='results/figures/rank_accuracy_curves.pdf')
plot_lookup_heatmap(lookup_table, save_path='results/figures/lookup_heatmap.png')
"
```

---

## 7. Experiment Tracking & Reproducibility

### 7.1 `experiment_log.csv` Schema

Every completed run appends one row to `results/experiment_log.csv`:

| Column | Type | Description |
|--------|------|-------------|
| `run_id` | str | Unique run identifier |
| `model_key` | str | `qwen3b` or `llama1b` |
| `domain` | str | `medical`, `legal`, `code`, `finance`, `science` |
| `rank` | int | LoRA rank used |
| `alpha` | int | `rank * 2` |
| `domain_acc` | float | Domain evaluation accuracy |
| `delta_mmlu` | float | MMLU-Pro score change (post − pre) |
| `final_train_loss` | float | Last epoch training loss |
| `elapsed_seconds` | float | Training wall time |
| `timestamp` | str | ISO format run completion time |

### 7.2 Reproducibility Checklist

Before starting any run, confirm:

```
[ ] Random seed = 42 set in: torch, numpy, random, transformers set_seed()
[ ] HuggingFace model cache verified (no re-download mid-session)
[ ] MMLU-Pro evaluation subset: 500 questions, seed=42 (fixed across all runs)
[ ] experiment_log.csv backed up to Google Drive
[ ] Base model MMLU-Pro score recorded BEFORE any fine-tuning
[ ] GPU memory fully cleared (torch.cuda.empty_cache()) between runs
```

### 7.3 Setting the Seed

```python
# rankdx/utils.py

import random
import numpy as np
import torch
from transformers import set_seed as hf_set_seed


def set_all_seeds(seed: int = 42) -> None:
    """Set seed for all random number generators. Call at the start of every script."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    hf_set_seed(seed)
    # Deterministic CUDA ops (slightly slower but fully reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

---

## 8. Evaluation Protocol

### 8.1 Domain Accuracy

All domains use the same prompt format for consistency:

```python
# rankdx/evaluator.py

PROMPT_TEMPLATE = """Question: {question}
A) {A}  B) {B}  C) {C}  D) {D}
Answer:"""

GENERATION_CONFIG = {
    "max_new_tokens": 5,
    "temperature": 1.0,
    "do_sample": False,    # greedy decoding for reproducibility
}
```

Domain-specific notes:
- **Medical (MedQA)**: Map `answer_idx` (0–3) → A/B/C/D
- **Legal (LegalBench)**: Binary classification (yes/no) → accuracy
- **Code (HumanEval)**: Function signature pattern matching for pass@1 approximation
- **Finance (MMLU econometrics)**: Standard 4-choice
- **Science (ARC-Challenge)**: Handle both letter (A/B/C/D) and numeric (1/2/3/4) answer keys

### 8.2 Forgetting Measurement (Δ-MMLU)

```python
# Measure BEFORE fine-tuning (once per model — reuse across all runs)
baseline_mmlu = evaluator.evaluate_mmlu_pro(base_model, tokenizer, n=500)

# Measure AFTER each fine-tuning run
post_mmlu = evaluator.evaluate_mmlu_pro(finetuned_model, tokenizer, n=500)

delta_mmlu = post_mmlu["accuracy"] - baseline_mmlu["accuracy"]
# Healthy range: -0.10 < delta_mmlu < +0.02
```

### 8.3 Sanity Checks Per Run

After each run completes, verify:

```python
assert domain_acc > 0.25, f"Below random baseline: {domain_acc:.3f}"
assert -0.15 < delta_mmlu < 0.05, f"Unusual forgetting: {delta_mmlu:.3f}"
assert os.path.exists(f"{output_dir}/adapter_model.safetensors"), "Checkpoint not saved!"
```

---

## 9. Expected Results

### 9.1 Domain Distance Ordering (Hypothesis H3)

```
Low ◄──────────────────────────────────────────► High

Science  ≈  Finance  <  Legal  <  Medical  <<  Code
(PPL Gap ≈ 50–100)  (~100)  (~200)  (~300)   (500+)
```

### 9.2 Predicted Optimal Rank per Domain

| Domain | Expected r* (Qwen2.5-3B) | Expected r* (Llama-3.2-1B) | PPL Gap |
|--------|--------------------------|----------------------------|---------|
| Science | 4–8 | 2–4 | < 100 |
| Finance | 8–16 | 4–8 | 100–200 |
| Legal | 16–32 | 8–16 | 200–350 |
| Medical | 32–64 | 16–32 | 250–400 |
| Code | 32–64 | 16–32 | > 400 |

### 9.3 RankDX Lookup Table (Predicted)

| PPL Gap | Qwen2.5-3B | Llama-3.2-1B |
|---------|-----------|--------------|
| < 100 | **r = 4–8** | **r = 2–4** |
| 100–200 | **r = 16** | **r = 8** |
| 200–350 | **r = 32** | **r = 16** |
| > 350 | **r = 64** | **r = 32** |

> **Usage**: Run a single forward pass on your target corpus → compute PPL Gap (~5 min) → look up recommended rank. No grid search required.

---

## 10. Troubleshooting

### Colab T4 — Out of Memory at r=64

```python
# Reduce training samples for r=64 only
if rank == 64:
    dataset = dataset.select(range(1000))   # 1K instead of 2K
    # Still sufficient to identify rank ceiling (Biderman et al. 2024)
```

### M4 Mac — MPS Memory Error During PPL Computation

```python
# Use Qwen2.5-0.5B instead of 1.5B for PPL if RAM is tight
# Direction of PPL gap is preserved even with smaller proxy model
ppl_calc = DivergenceCalculator()
result = ppl_calc.compute_ppl_gap(
    domain_texts, ref_texts,
    model_id="Qwen/Qwen2.5-0.5B-Instruct"   # 0.5B fallback
)
```

### Probe Distance Negative Value

```python
# probe_distance = 2 * (accuracy - 0.5) can be slightly negative due to CV variance
# Clamp to 0
probe_distance = max(0.0, 2 * (probe_accuracy - 0.5))
```

### Colab Session Auto-Disconnect

The `colab_runner.ipynb` handles this automatically via the completed-run detection in Cell 3. On reconnect, simply re-run all cells — already completed runs are skipped.

---

## 11. Citation

If you use RankDX in your research, please cite:

```bibtex
@inproceedings{rankdx2026,
  title     = {RankDX: A Diagnostic Framework for Predicting Optimal LoRA Rank
               from Domain Divergence Metrics},
  author    = {[Author]},
  booktitle = {ACL 2026 Workshop Track},
  year      = {2026},
  note      = {Code: https://github.com/[username]/RankDX}
}
```

### Key References

```bibtex
@article{biderman2024lora,
  title  = {LoRA Learns Less and Forgets Less},
  author = {Biderman, Dan and others},
  journal= {TMLR},
  year   = {2024},
  url    = {https://arxiv.org/abs/2405.09673}
}
@inproceedings{aghajanyan2021intrinsic,
  title     = {Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning},
  author    = {Aghajanyan, Armen and Gupta, Sonal and Zettlemoyer, Luke},
  booktitle = {ACL},
  year      = {2021}
}
@inproceedings{hu2022lora,
  title     = {LoRA: Low-Rank Adaptation of Large Language Models},
  author    = {Hu, Edward J. and others},
  booktitle = {ICLR},
  year      = {2022}
}
```

---

*RankDX is a CMU AI/NLP Lab PhD research project. Code will be made public upon paper acceptance.*
