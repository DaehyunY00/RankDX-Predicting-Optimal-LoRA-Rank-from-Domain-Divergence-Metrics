# RankDX Step 1 — General Utilities

import csv
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility.

    Args:
        seed: Integer seed value to use everywhere.
    """
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    try:
        from transformers import set_seed as hf_set_seed
        hf_set_seed(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# GPU memory
# ---------------------------------------------------------------------------

def get_gpu_memory() -> float:
    """Return current GPU memory allocated in GB.

    Returns:
        Allocated GPU memory in gigabytes, or 0.0 if CUDA is unavailable.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        bytes_allocated = torch.cuda.memory_allocated()
        return bytes_allocated / (1024 ** 3)
    except ImportError:
        return 0.0


def get_gpu_memory_reserved() -> float:
    """Return total GPU memory reserved (cached) by PyTorch in GB.

    Returns:
        Reserved GPU memory in gigabytes, or 0.0 if CUDA is unavailable.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        bytes_reserved = torch.cuda.memory_reserved()
        return bytes_reserved / (1024 ** 3)
    except ImportError:
        return 0.0


# ---------------------------------------------------------------------------
# JSON I/O
# ---------------------------------------------------------------------------

def save_json(data: Dict[str, Any], path: str) -> None:
    """Save a dictionary to a JSON file, creating parent directories as needed.

    Args:
        data: Dictionary to serialize.
        path: Destination file path.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str) -> Dict[str, Any]:
    """Load a JSON file; return an empty dict if the file does not exist.

    Args:
        path: Source file path.

    Returns:
        Parsed JSON content, or {} if the file is missing.
    """
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# CSV experiment log
# ---------------------------------------------------------------------------

_LOG_COLUMNS = [
    "timestamp",
    "run_id",
    "model",
    "domain",
    "rank",
    "domain_acc",
    "mmlu_pro_before",
    "mmlu_pro_after",
    "delta_mmlu",
    "train_time_min",
    "notes",
]


def log_experiment(
    run_id: str,
    params: Dict[str, Any],
    results: Dict[str, Any],
    log_path: str,
) -> None:
    """Append one experiment row to a CSV log file.

    Creates the file with a header row if it does not yet exist.

    Args:
        run_id:   Unique identifier for this run (e.g. "qwen3b_medical_r8").
        params:   Experiment parameters with keys: model, domain, rank, notes.
        results:  Evaluation results with keys: domain_acc, mmlu_pro_before,
                  mmlu_pro_after, train_time_min.
        log_path: Path to the CSV log file.
    """
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    file_exists = os.path.exists(log_path)

    mmlu_before = results.get("mmlu_pro_before", float("nan"))
    mmlu_after = results.get("mmlu_pro_after", float("nan"))
    try:
        delta = mmlu_after - mmlu_before
    except TypeError:
        delta = float("nan")

    row = {
        "timestamp":      datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id":         run_id,
        "model":          params.get("model", ""),
        "domain":         params.get("domain", ""),
        "rank":           params.get("rank", ""),
        "domain_acc":     results.get("domain_acc", ""),
        "mmlu_pro_before": mmlu_before,
        "mmlu_pro_after":  mmlu_after,
        "delta_mmlu":      delta,
        "train_time_min":  results.get("train_time_min", ""),
        "notes":           params.get("notes", ""),
    }

    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_LOG_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Session time management
# ---------------------------------------------------------------------------

def check_session_time(start_time: float, max_hours: float = 2.5) -> bool:
    """Return True if the session is still within the time budget.

    Uses 2.5 h (not 3 h) to leave a buffer for saving checkpoints.

    Args:
        start_time: Value from time.time() recorded at session start.
        max_hours:  Time budget in hours (default 2.5).

    Returns:
        True if elapsed time is less than max_hours, False otherwise.
    """
    elapsed_seconds = time.time() - start_time
    return elapsed_seconds < max_hours * 3600


def format_time(seconds: float) -> str:
    """Convert seconds to a human-readable string.

    Args:
        seconds: Duration in seconds.

    Returns:
        String of the form "Xh Ym Zs".
    """
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h}h {m}m {s}s"


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    set_seed(42)
    print("Seed set.")

    print(f"GPU memory allocated: {get_gpu_memory():.3f} GB")
    print(f"GPU memory reserved:  {get_gpu_memory_reserved():.3f} GB")

    tmp = "/tmp/rankdx_test.json"
    save_json({"hello": "world", "rank": 8}, tmp)
    loaded = load_json(tmp)
    assert loaded == {"hello": "world", "rank": 8}, "JSON round-trip failed"
    print(f"JSON save/load OK: {loaded}")

    missing = load_json("/tmp/does_not_exist_rankdx.json")
    assert missing == {}, "Missing file should return {}"

    log_path = "/tmp/rankdx_test_log.csv"
    log_experiment(
        run_id="qwen3b_medical_r8",
        params={"model": "qwen3b", "domain": "medical", "rank": 8, "notes": "test"},
        results={
            "domain_acc": 0.72,
            "mmlu_pro_before": 0.45,
            "mmlu_pro_after": 0.43,
            "train_time_min": 12.5,
        },
        log_path=log_path,
    )
    print(f"Log written to {log_path}")

    start = time.time() - 1800  # simulate 30 min elapsed
    print(f"Under budget (30 min elapsed): {check_session_time(start)}")
    print(f"Format 7384 s: {format_time(7384)}")

    print("utils.py self-test passed.")
