#!/usr/bin/env python
"""Merge CPU and GPU divergence partials into the final divergence matrix."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rankdx.config import RankDXConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

EXPECTED_KEYS = [
    "ppl_gap",
    "ppl_domain",
    "ppl_reference",
    "js_divergence",
    "vocab_overlap",
    "vocab_distance",
    "embedding_distance",
    "cosine_similarity",
    "probe_accuracy",
    "probe_distance",
]


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    config = RankDXConfig(runtime="local")
    config.ensure_directories()
    divergence_dir = Path(config.paths["divergence"])
    cpu_path = divergence_dir / "cpu_metrics_partial.json"
    gpu_path = divergence_dir / "gpu_metrics_partial.json"
    output_path = divergence_dir / "divergence_matrix.json"

    cpu_payload = _load_json(cpu_path)
    gpu_payload = _load_json(gpu_path)
    if not cpu_payload and not gpu_payload:
        raise FileNotFoundError("CPU/GPU divergence partials not found.")

    merged_domains = {}
    for domain_name in config.domains:
        cpu_record = cpu_payload.get(domain_name, {})
        gpu_record = gpu_payload.get(domain_name, {})
        if not cpu_record and not gpu_record:
            continue
        merged = {**cpu_record, **gpu_record}
        merged_domains[domain_name] = merged
        logger.info("[%s] merged %d keys", domain_name, len(merged))

    output_payload = {
        "_metadata": {
            "runtime": config.runtime,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cpu": cpu_payload.get("_metadata", {}),
            "gpu": gpu_payload.get("_metadata", {}),
        },
        "domains": merged_domains,
    }

    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(output_payload, handle, indent=2, ensure_ascii=False)

    print("\nDivergence matrix coverage report:")
    for domain_name, record in merged_domains.items():
        present = [key for key in EXPECTED_KEYS if key in record]
        print(f"  {domain_name:10s}  {len(present):2d}/{len(EXPECTED_KEYS)} metrics")

    logger.info("Saved divergence matrix → %s", output_path)


if __name__ == "__main__":
    main()
