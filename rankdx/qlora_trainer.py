# RankDX Step 3 — QLoRA Training Pipeline
#
# One (model, domain, rank) experiment run via Unsloth + TRL SFTTrainer.
# Designed for Google Colab T4 (16 GB VRAM) with max 3-hour sessions.
#
# Memory budget (Qwen2.5-3B in 4-bit):
#   Model weights  ≈  2.5 GB
#   LoRA adapters  ≈  0.1–0.3 GB (rank-dependent)
#   Activations    ≈  1–2 GB (batch=2, seq=2048, grad-ckpt)
#   Optimizer      ≈  0.5 GB (adamw_8bit)
#   Total          ≈  5–6 GB  →  safe on T4

from __future__ import annotations

import gc
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional imports — Unsloth is only available inside Colab
# ---------------------------------------------------------------------------
try:
    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments, TrainerCallback
    UNSLOTH_AVAILABLE = True
except (ImportError, NotImplementedError):
    UNSLOTH_AVAILABLE = False

    class TrainerCallback:  # type: ignore[no-redef]
        """No-op base class when transformers is not installed."""


# ---------------------------------------------------------------------------
# Memory safety guard
# ---------------------------------------------------------------------------

def check_memory_safe(required_gb: float = 7.0) -> None:
    """Raise RuntimeError if free GPU VRAM is below required_gb.

    Args:
        required_gb: Minimum free VRAM required before loading a model.

    Raises:
        RuntimeError: If insufficient free VRAM is detected.
    """
    if torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info()
        free_gb = free_bytes / 1e9
        if free_gb < required_gb:
            raise RuntimeError(
                f"Insufficient GPU memory: {free_gb:.1f} GB free, "
                f"need {required_gb:.1f} GB. "
                "Call cleanup() on any loaded model first."
            )


# ---------------------------------------------------------------------------
# Custom logging callback for per-step progress
# ---------------------------------------------------------------------------

class _ProgressCallback(TrainerCallback):
    """Lightweight HuggingFace TrainerCallback that logs step-level progress.

    Logs every LOG_EVERY steps: step counter, loss, GPU memory, ETA.
    Compatible with trl SFTTrainer (which wraps HF Trainer).
    """

    LOG_EVERY = 50

    def __init__(self, total_steps: int, run_id: str) -> None:
        self._total = total_steps
        self._run_id = run_id
        self._t0 = time.time()

    # HF Trainer calls on_log with a dict of metrics
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None or state.global_step % self.LOG_EVERY != 0:
            return

        step = state.global_step
        loss = logs.get("loss", float("nan"))
        elapsed = time.time() - self._t0
        steps_done = max(step, 1)
        eta_sec = (elapsed / steps_done) * (self._total - steps_done)
        eta_str = _fmt_time(eta_sec)

        gpu_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0

        logger.info(
            "[%s] step %4d/%d  loss=%.4f  gpu=%.2fGB  ETA=%s",
            self._run_id, step, self._total, loss, gpu_gb, eta_str,
        )


def _fmt_time(seconds: float) -> str:
    """Return human-readable 'Xh Ym Zs' string."""
    s = max(0, int(seconds))
    return f"{s // 3600}h {(s % 3600) // 60}m {s % 60}s"


# ---------------------------------------------------------------------------
# Main trainer class
# ---------------------------------------------------------------------------

class QLoRATrainer:
    """Fine-tunes a model with QLoRA on a single (domain, rank) combination.

    Args:
        model_key: Key into config.MODELS (e.g. "llama1b", "qwen3b").
        config:    RankDXConfig instance supplying all hyperparameters and paths.
    """

    def __init__(self, model_key: str, config: Any) -> None:
        if not UNSLOTH_AVAILABLE:
            raise ImportError(
                "Unsloth is required. Install with:\n"
                "  pip install 'unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git'"
            )
        self.model_key = model_key
        self.config = config
        self.model = None
        self.tokenizer = None

    def _metadata_path(self, run_id: str) -> Path:
        """Return the canonical sidecar metadata path for a training run."""

        return Path(self.config.paths["run_metadata"]) / f"{run_id}.json"

    @staticmethod
    def _read_json(path: Path) -> Dict[str, Any]:
        """Load JSON if it exists, otherwise return an empty dict."""

        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _write_json(path: Path, payload: Dict[str, Any]) -> None:
        """Persist JSON sidecars with parent-directory creation."""

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def load_model(self, rank: int) -> Tuple[Any, Any]:
        """Load the base model in 4-bit and apply LoRA adapters.

        Args:
            rank: LoRA rank (r parameter).

        Returns:
            Tuple of (model, tokenizer).
        """
        check_memory_safe(required_gb=7.0)

        model_name = self.config.models[self.model_key]
        lora_alpha = self.config.lora_alpha(rank)
        seed = self.config.train_defaults["seed"]
        max_seq = self.config.train_defaults["max_seq_length"]

        logger.info("Loading %s (4-bit, rank=%d, alpha=%d) …", model_name, rank, lora_alpha)

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq,
            load_in_4bit=True,
            dtype=None,       # auto-detect: float16 on T4
        )

        model = FastLanguageModel.get_peft_model(
            model,
            r=rank,
            target_modules=self.config.lora_defaults["target_modules"],
            lora_alpha=lora_alpha,
            lora_dropout=self.config.lora_defaults["dropout"],
            bias=self.config.lora_defaults["bias"],
            use_gradient_checkpointing="unsloth",
            random_state=seed,
            use_rslora=False,
            loftq_config=None,
        )

        # Ensure pad token exists
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Log trainable parameter count
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        pct = 100.0 * trainable / total if total > 0 else 0.0
        logger.info(
            "Model ready | trainable params: %s / %s (%.3f%%)",
            f"{trainable:,}", f"{total:,}", pct,
        )
        print(
            f"  [{self.model_key}] rank={rank}  "
            f"trainable={trainable:,} / {total:,} ({pct:.3f}%)"
        )

        self.model = model
        self.tokenizer = tokenizer
        return model, tokenizer

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        domain_name: str,
        rank: int,
        run_id: str,
        max_train_samples: Optional[int] = None,
        num_epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run one QLoRA fine-tuning experiment.

        Args:
            domain_name:       Domain key (e.g. "medical", "code").
            rank:              LoRA rank for this run.
            run_id:            Unique identifier string for this experiment.
            max_train_samples: Override for number of training samples (uses
                               config default when None).
            num_epochs:        Override for training epochs (uses config default
                               when None).

        Returns:
            Dict with run metadata: run_id, domain, rank, train_time_min,
            checkpoint_path, num_train_samples.
        """
        from rankdx.data_loader import format_for_training, load_domain_dataset
        from rankdx.utils import set_seed

        cfg = self.config
        seed = cfg.train_defaults["seed"]
        max_seq = cfg.train_defaults["max_seq_length"]
        batch_size = cfg.train_defaults["batch_size"]
        grad_accum = cfg.train_defaults["grad_accumulation"]
        lr = cfg.train_defaults["lr"]
        epochs = num_epochs if num_epochs is not None else cfg.train_defaults["epochs"]
        n_samples = (
            max_train_samples
            if max_train_samples is not None
            else cfg.domains[domain_name]["max_train_samples"]
        )

        cfg.ensure_directories()
        checkpoint_dir = Path(cfg.paths["checkpoints"]) / f"{run_id}_rank{rank}"
        adapter_file = checkpoint_dir / "adapter_model.safetensors"
        metadata_path = self._metadata_path(run_id)

        # --- Resume guard ---
        if adapter_file.exists():
            logger.info("Checkpoint found at %s — skipping training.", checkpoint_dir)
            print(f"  [SKIP] Checkpoint exists: {checkpoint_dir}")
            existing = self._read_json(metadata_path)
            result = {
                "run_id": run_id,
                "model_key": self.model_key,
                "model_name": cfg.models[self.model_key],
                "domain": domain_name,
                "rank": rank,
                "train_time_min": 0.0,
                "elapsed_seconds": 0.0,
                "final_train_loss": existing.get("final_train_loss", float("nan")),
                "checkpoint_path": str(checkpoint_dir),
                "metadata_path": str(metadata_path),
                "num_train_samples": n_samples,
                "skipped": True,
            }
            if existing:
                existing["skipped"] = True
                result.update(existing)
                result["skipped"] = True
            else:
                self._write_json(metadata_path, result)
            return result

        start_time = time.time()

        try:
            # 1. Reproducibility
            set_seed(seed)

            # 2. Load model
            self.load_model(rank)

            # 3. Load and format training data
            print(f"  Loading {domain_name} dataset ({n_samples} samples) …")
            raw_ds = load_domain_dataset(
                domain_name, split="train", max_samples=n_samples, seed=seed
            )
            formatted_ds = format_for_training(raw_ds, domain_name)

            # Tokenize — SFTTrainer expects raw text in the "text" column;
            # we keep it as-is (SFTTrainer handles tokenisation internally
            # via dataset_text_field). Filter out empty texts just in case.
            formatted_ds = formatted_ds.filter(
                lambda ex: bool(ex.get("text", "").strip()),
                desc="Filtering empty texts",
            )
            num_train = len(formatted_ds)
            print(f"  {num_train} training examples ready.")

            # 4. Compute total steps for the progress callback
            effective_batch = batch_size * grad_accum
            steps_per_epoch = max(1, num_train // effective_batch)
            total_steps = steps_per_epoch * epochs

            # 5. Build SFTTrainer
            output_dir = "/tmp/rankdx_tmp"
            os.makedirs(output_dir, exist_ok=True)

            # Detect bf16 support at runtime (A100/H100 support bf16; T4 does not)
            _use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            _use_fp16 = torch.cuda.is_available() and not _use_bf16

            training_args = TrainingArguments(
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum,
                num_train_epochs=epochs,
                learning_rate=lr,
                fp16=_use_fp16,
                bf16=_use_bf16,
                logging_steps=10,
                save_strategy="no",
                output_dir=output_dir,
                report_to="none",
                lr_scheduler_type="cosine",
                warmup_ratio=0.03,
                weight_decay=0.01,
                optim="adamw_8bit",
                seed=seed,
                dataloader_num_workers=0,  # Colab: avoid multiprocessing issues
                remove_unused_columns=True,
            )

            progress_cb = _ProgressCallback(total_steps=total_steps, run_id=run_id)

            trainer = SFTTrainer(
                model=self.model,
                tokenizer=self.tokenizer,
                train_dataset=formatted_ds,
                dataset_text_field="text",
                max_seq_length=max_seq,
                packing=False,
                args=training_args,
                callbacks=[progress_cb],
            )

            # 6. Train
            print(
                f"  Training: epochs={epochs}, steps≈{total_steps}, "
                f"eff_batch={effective_batch}, lr={lr:.0e}"
            )
            train_output = trainer.train()

            final_train_loss = float(getattr(train_output, "training_loss", float("nan")))
            for entry in reversed(trainer.state.log_history):
                if "loss" in entry:
                    final_train_loss = float(entry["loss"])
                    break

            # 7. Timing
            elapsed_seconds = time.time() - start_time
            train_time_min = elapsed_seconds / 60.0
            print(f"  Training complete in {train_time_min:.1f} min.")

            # 8. Save adapter (LoRA weights only, not full model)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(str(checkpoint_dir))
            self.tokenizer.save_pretrained(str(checkpoint_dir))
            print(f"  Adapter saved → {checkpoint_dir}")

            result = {
                "run_id": run_id,
                "model_key": self.model_key,
                "model_name": cfg.models[self.model_key],
                "domain": domain_name,
                "rank": rank,
                "alpha": cfg.lora_alpha(rank),
                "seed": seed,
                "num_epochs": epochs,
                "train_time_min": round(train_time_min, 2),
                "elapsed_seconds": round(elapsed_seconds, 2),
                "final_train_loss": final_train_loss,
                "checkpoint_path": str(checkpoint_dir),
                "metadata_path": str(metadata_path),
                "num_train_samples": num_train,
                "runtime": cfg.runtime,
                "skipped": False,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            self._write_json(metadata_path, result)
            return result

        except Exception as exc:
            # Save error info before cleanup
            error_payload = {
                "run_id":     run_id,
                "domain":     domain_name,
                "rank":       rank,
                "error":      str(exc),
                "error_type": type(exc).__name__,
                "timestamp":  datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            log_dir = Path(cfg.paths["logs"])
            log_dir.mkdir(parents=True, exist_ok=True)
            error_path = log_dir / f"{run_id}_ERROR.json"
            with open(error_path, "w") as f:
                json.dump(error_payload, f, indent=2)
            logger.error("Training failed for %s — error saved to %s", run_id, error_path)

            self.cleanup()
            raise RuntimeError(
                f"QLoRA training failed for run_id={run_id!r} "
                f"(domain={domain_name!r}, rank={rank})"
            ) from exc

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self) -> None:
        """Free model and tokenizer from GPU memory."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        free_gb = torch.cuda.mem_get_info()[0] / 1e9 if torch.cuda.is_available() else 0.0
        print(f"  Cleanup done. GPU free: {free_gb:.2f} GB")


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

def run_single_experiment(
    model_key: str,
    domain_name: str,
    rank: int,
    config: Any,
    run_id: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    num_epochs: Optional[int] = None,
) -> Dict[str, Any]:
    """Run and persist one (model, domain, rank) QLoRA experiment.

    Args:
        model_key:         Key into config.MODELS (e.g. "llama1b").
        domain_name:       Domain key (e.g. "science").
        rank:              LoRA rank value (from config.RANK_SWEEP).
        config:            RankDXConfig instance.
        run_id:            Explicit run identifier; auto-generated when None.
        max_train_samples: Override training sample count.
        num_epochs:        Override number of training epochs.

    Returns:
        Training metadata dict (see QLoRATrainer.train).
    """
    if run_id is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_id = f"{model_key}_{domain_name}_r{rank}_{ts}"

    print(f"\n{'═' * 60}")
    print(f"  run_id : {run_id}")
    print(f"  model  : {config.models[model_key]}")
    print(f"  domain : {domain_name}")
    print(f"  rank   : {rank}")
    print(f"{'═' * 60}")

    trainer = QLoRATrainer(model_key=model_key, config=config)
    try:
        result = trainer.train(
            domain_name=domain_name,
            rank=rank,
            run_id=run_id,
            max_train_samples=max_train_samples,
            num_epochs=num_epochs,
        )
    finally:
        trainer.cleanup()

    return result


# ---------------------------------------------------------------------------
# __main__ — toy smoke-test (llama1b, science, rank=4, 100 samples, 1 epoch)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    from rankdx.config import cfg
    from rankdx.utils import set_seed

    set_seed(42)

    print("=" * 60)
    print("RankDX qlora_trainer.py — toy smoke-test")
    print("model_key=llama1b, domain=science, rank=4")
    print("max_train_samples=100, num_epochs=1")
    print("=" * 60)

    if not UNSLOTH_AVAILABLE:
        print("\nUnsloth not installed — skipping live training test.")
        print("To run in Colab, install via requirements_colab.txt first.")
        sys.exit(0)

    result = run_single_experiment(
        model_key="llama1b",
        domain_name="science",
        rank=4,
        config=cfg,
        run_id="smoke_test_llama1b_science_r4",
        max_train_samples=100,
        num_epochs=1,
    )

    print("\nSmoke-test result:")
    for k, v in result.items():
        print(f"  {k:25s}: {v}")
    print("\nSmoke-test PASSED.")
