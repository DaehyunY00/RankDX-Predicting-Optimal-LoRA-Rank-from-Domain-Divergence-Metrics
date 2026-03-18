#!/usr/bin/env python
"""Run GPU or MPS divergence metrics for all RankDX domains."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rankdx.config import LOCAL_DIVERGENCE_MODEL, RankDXConfig
from rankdx.data_loader import get_reference_corpus, prepare_divergence_texts
from rankdx.divergence_metrics import DivergenceCalculator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SEED = 42
N_DOMAIN = 1000
N_REF = 1000


def _load_partial(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_partial(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def main() -> None:
    config = RankDXConfig(runtime="local")
    config.ensure_directories()
    output_path = Path(config.paths["divergence"]) / "gpu_metrics_partial.json"

    logger.info("Loading Wikipedia reference corpus (n=%d) …", N_REF)
    reference_texts = get_reference_corpus(num_samples=N_REF, seed=SEED)
    logger.info("Loaded %d reference texts.", len(reference_texts))

    payload = _load_partial(output_path)
    calculator = DivergenceCalculator(
        model_name=LOCAL_DIVERGENCE_MODEL,
        tokenizer_name=LOCAL_DIVERGENCE_MODEL,
        device="auto",
    )
    payload["_metadata"] = {
        "phase": "gpu",
        "runtime": config.runtime,
        "resolved_device": calculator._torch_device,
        "seed": SEED,
        "domain_samples": N_DOMAIN,
        "reference_samples": N_REF,
        "divergence_model": LOCAL_DIVERGENCE_MODEL,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    for domain_name in config.domains:
        if domain_name in payload:
            logger.info("[%s] Already present, skipping.", domain_name)
            continue

        logger.info("[%s] Preparing raw divergence texts …", domain_name)
        domain_texts = prepare_divergence_texts(
            domain_name=domain_name,
            split=config.domains[domain_name]["train_split"],
            max_samples=N_DOMAIN,
            seed=SEED,
        )
        record = {
            "domain": domain_name,
            "num_domain_texts": len(domain_texts),
            "num_reference_texts": len(reference_texts),
            "divergence_model": LOCAL_DIVERGENCE_MODEL,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        record.update(calculator.compute_embedding_distance(domain_texts, reference_texts))
        record.update(calculator.compute_ppl_gap(domain_texts, reference_texts))
        record.update(calculator.compute_probe_accuracy(domain_texts, reference_texts))
        calculator._release_llm()
        payload[domain_name] = record
        _save_partial(output_path, payload)
        logger.info("[%s] Saved partial GPU metrics → %s", domain_name, output_path)

    calculator._release_llm()
    calculator._release_bge()
    logger.info("GPU/MPS divergence metrics complete.")


if __name__ == "__main__":
    main()
