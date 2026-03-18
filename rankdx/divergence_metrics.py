# RankDX Step 2 — Domain Divergence Metrics
#
# Computes 5 divergence signals comparing a TARGET domain corpus
# against a REFERENCE corpus (Wikipedia) to predict optimal LoRA rank.
#
# Memory contract:
#   - CUDA (T4 16 GB): Qwen2.5-3B in 4-bit (BitsAndBytes) ≈ 2.5 GB VRAM.
#   - MPS  (M4 Mac)  : Qwen2.5-3B in float16 (BitsAndBytes 미지원) — 약 6 GB unified memory.
#   - CPU fallback   : float16, 느리지만 동작 보장.
#   - Base LLM and BGE model are NEVER in memory simultaneously.
#   - Call _release_llm() before loading BGE; call _release_bge() before reloading LLM.
#   - empty_cache() + gc.collect() are called after every release.

from __future__ import annotations

import gc
import logging
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.special import rel_entr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Maximum token length for divergence computation (surface statistics, not reasoning)
_MAX_DIV_TOKENS = 512
_PPL_BATCH_SIZE = 2       # MPS/CPU 환경을 위해 보수적으로 2로 설정 (CUDA 4-bit 환경에서는 4로 올려도 됨)
_EMBED_BATCH_SIZE = 64    # BGE-small is tiny; larger batch is fine


# ---------------------------------------------------------------------------
# Helper: free GPU memory
# ---------------------------------------------------------------------------

def _free_gpu(obj: Any = None) -> None:
    """Delete obj (if given), run GC, and empty the device cache (CUDA or MPS)."""
    if obj is not None:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # MPS does not expose a public empty_cache yet; synchronise and GC.
        torch.mps.synchronize()
        gc.collect()


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class DivergenceCalculator:
    """Compute domain divergence metrics between a target and reference corpus.

    The base LLM is loaded in 4-bit (BitsAndBytes) for PPL and probe metrics.
    The BGE sentence-transformer is loaded lazily for embedding distance and
    is never resident in memory at the same time as the base LLM.

    Args:
        model_name:      HuggingFace model ID (e.g. "Qwen/Qwen2.5-3B-Instruct").
        tokenizer_name:  Tokenizer ID; defaults to model_name if None.
        device:          "auto" → MPS (M-series Mac) → CUDA → CPU 순서로 자동 선택.
    """

    def __init__(
        self,
        model_name: str,
        tokenizer_name: Optional[str] = None,
        device: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.tokenizer_name = tokenizer_name or model_name
        self.device = device

        # Populated lazily
        self._model = None
        self._tokenizer = None
        self._bge_model = None

        # Resolved device string (e.g. "cuda:0" or "cpu")
        self._torch_device = self._resolve_device(device)

    # ------------------------------------------------------------------
    # Private: device resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device

    # ------------------------------------------------------------------
    # Private: tokenizer lifecycle
    # ------------------------------------------------------------------

    def _load_tokenizer(self) -> None:
        """Load the tokenizer without materializing the full causal LM."""
        if self._tokenizer is not None:
            return

        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_name,
            trust_remote_code=True,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

    # ------------------------------------------------------------------
    # Private: LLM lifecycle
    # ------------------------------------------------------------------

    def _load_llm(self) -> None:
        """Load the base LLM.

        - CUDA : 4-bit NF4 (BitsAndBytesConfig) 으로 로드. VRAM 효율 최대.
        - MPS  : BitsAndBytes 미지원 → float16 직접 로드.
        - CPU  : float32 직접 로드 (느리지만 동작 보장).
        """
        if self._model is not None:
            return

        from transformers import AutoModelForCausalLM

        self._load_tokenizer()

        use_cuda = self._torch_device == "cuda" or (
            isinstance(self._torch_device, str) and self._torch_device.startswith("cuda")
        )

        if use_cuda:
            # CUDA: 4-bit quantization (BitsAndBytes)
            from transformers import BitsAndBytesConfig
            logger.info("Loading LLM %s (CUDA 4-bit NF4) …", self.model_name)
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_cfg,
                device_map=self.device,
                trust_remote_code=True,
            )
        elif self._torch_device == "mps":
            # MPS (Apple Silicon): float16, BitsAndBytes 미지원
            logger.info("Loading LLM %s (MPS float16) …", self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                trust_remote_code=True,
            ).to("mps")
        else:
            # CPU fallback
            logger.info("Loading LLM %s (CPU float32) …", self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            )

        self._model.eval()

    def _release_llm(self) -> None:
        """Free LLM from GPU memory."""
        _free_gpu(self._model)
        self._model = None
        logger.info("LLM released from GPU.")

    def _release_tokenizer(self) -> None:
        """Release the tokenizer if callers want a full cleanup."""
        _free_gpu(self._tokenizer)
        self._tokenizer = None

    # ------------------------------------------------------------------
    # Private: BGE lifecycle
    # ------------------------------------------------------------------

    def _load_bge(self, bge_model_name: str) -> None:
        """Load a sentence-transformers BGE model if not already loaded."""
        if self._bge_model is not None:
            return
        from sentence_transformers import SentenceTransformer

        logger.info("Loading BGE model %s …", bge_model_name)
        self._bge_model = SentenceTransformer(bge_model_name, device=self._torch_device)

    def _release_bge(self) -> None:
        """Free BGE model from GPU memory."""
        _free_gpu(self._bge_model)
        self._bge_model = None
        logger.info("BGE model released from GPU.")

    # ------------------------------------------------------------------
    # Private: tokenization helpers
    # ------------------------------------------------------------------

    def _tokenize_corpus(
        self, texts: List[str], max_length: int = _MAX_DIV_TOKENS
    ) -> List[List[int]]:
        """Tokenize a list of texts, truncating to max_length tokens each."""
        self._load_tokenizer()
        token_ids_list = []
        for text in texts:
            ids = self._tokenizer.encode(
                text, truncation=True, max_length=max_length, add_special_tokens=False
            )
            token_ids_list.append(ids)
        return token_ids_list

    # ------------------------------------------------------------------
    # Metric 1: Perplexity gap
    # ------------------------------------------------------------------

    def compute_ppl_gap(
        self,
        domain_texts: List[str],
        reference_texts: List[str],
    ) -> Dict[str, float]:
        """Compute per-corpus perplexity with the base LLM and their gap.

        Args:
            domain_texts:    Target domain sentences/passages.
            reference_texts: Reference (Wikipedia) sentences.

        Returns:
            Dict with keys: ppl_domain, ppl_reference, ppl_gap.
        """
        self._load_llm()

        def _corpus_ppl(texts: List[str]) -> float:
            all_ppls = []
            for i in tqdm(
                range(0, len(texts), _PPL_BATCH_SIZE),
                desc="PPL",
                leave=False,
            ):
                batch = texts[i : i + _PPL_BATCH_SIZE]
                enc = self._tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=_MAX_DIV_TOKENS,
                )
                input_ids = enc["input_ids"].to(self._torch_device)
                attention_mask = enc["attention_mask"].to(self._torch_device)

                with torch.inference_mode():
                    outputs = self._model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=input_ids,
                    )
                # outputs.loss is mean cross-entropy over non-padding tokens
                ppl = torch.exp(outputs.loss).item()
                if not (np.isnan(ppl) or np.isinf(ppl)):
                    all_ppls.append(ppl)

            return float(np.mean(all_ppls)) if all_ppls else float("nan")

        ppl_domain = _corpus_ppl(domain_texts)
        ppl_ref = _corpus_ppl(reference_texts)
        gap = ppl_domain - ppl_ref

        result = {
            "ppl_domain": ppl_domain,
            "ppl_reference": ppl_ref,
            "ppl_gap": gap,
        }
        # Sanity: PPL values must be positive
        assert ppl_domain > 0, f"ppl_domain non-positive: {ppl_domain}"
        assert ppl_ref > 0, f"ppl_reference non-positive: {ppl_ref}"
        return result

    # ------------------------------------------------------------------
    # Metric 2: Jensen–Shannon divergence (token-level)
    # ------------------------------------------------------------------

    def compute_js_divergence(
        self,
        domain_texts: List[str],
        reference_texts: List[str],
        vocab_size: int = 10_000,
    ) -> Dict[str, float]:
        """Compute JS divergence over empirical token distributions.

        Args:
            domain_texts:    Target domain texts.
            reference_texts: Reference texts.
            vocab_size:      Number of most-frequent reference tokens to keep.

        Returns:
            Dict with key: js_divergence (range [0, log(2)] ≈ [0, 0.693]).
        """
        self._load_llm()
        eps = 1e-10

        def _token_counter(texts: List[str]) -> Counter:
            counter: Counter = Counter()
            for ids in self._tokenize_corpus(texts):
                counter.update(ids)
            return counter

        ref_counter = _token_counter(reference_texts)
        dom_counter = _token_counter(domain_texts)

        # Vocabulary: top vocab_size tokens by reference frequency
        vocab = [tok for tok, _ in ref_counter.most_common(vocab_size)]
        vocab_set = set(vocab)

        # Accumulate out-of-vocab counts into a single OOV bucket
        def _to_prob(counter: Counter) -> np.ndarray:
            counts = np.array(
                [counter.get(t, 0) for t in vocab]
                + [sum(v for k, v in counter.items() if k not in vocab_set)],
                dtype=float,
            )
            counts += eps
            return counts / counts.sum()

        P = _to_prob(dom_counter)
        Q = _to_prob(ref_counter)
        M = 0.5 * (P + Q)

        js = 0.5 * rel_entr(P, M).sum() + 0.5 * rel_entr(Q, M).sum()
        # Clamp numerical noise
        js = float(np.clip(js, 0.0, np.log(2)))

        result = {"js_divergence": js}
        assert 0.0 <= result["js_divergence"] <= np.log(2) + 1e-9, (
            f"JS divergence out of range: {result['js_divergence']}"
        )
        return result

    # ------------------------------------------------------------------
    # Metric 3: Vocabulary overlap (Jaccard)
    # ------------------------------------------------------------------

    def compute_vocab_overlap(
        self,
        domain_texts: List[str],
        reference_texts: List[str],
        top_k: int = 10_000,
    ) -> Dict[str, float]:
        """Compute Jaccard token-vocabulary overlap between two corpora.

        Args:
            domain_texts:    Target domain texts.
            reference_texts: Reference texts.
            top_k:           Size of top-frequency vocabulary for each corpus.

        Returns:
            Dict with keys: vocab_overlap (Jaccard, higher = more similar),
                            vocab_distance (1 − Jaccard, higher = more distant).
        """
        self._load_llm()

        def _top_vocab(texts: List[str]) -> set:
            counter: Counter = Counter()
            for ids in self._tokenize_corpus(texts):
                counter.update(ids)
            return {tok for tok, _ in counter.most_common(top_k)}

        dom_vocab = _top_vocab(domain_texts)
        ref_vocab = _top_vocab(reference_texts)

        inter = len(dom_vocab & ref_vocab)
        union = len(dom_vocab | ref_vocab)
        jaccard = inter / union if union > 0 else 0.0

        result = {
            "vocab_overlap": jaccard,
            "vocab_distance": 1.0 - jaccard,
        }
        assert 0.0 <= result["vocab_overlap"] <= 1.0, (
            f"vocab_overlap out of range: {result['vocab_overlap']}"
        )
        assert 0.0 <= result["vocab_distance"] <= 1.0, (
            f"vocab_distance out of range: {result['vocab_distance']}"
        )
        return result

    # ------------------------------------------------------------------
    # Metric 4: Embedding distance (BGE cosine)
    # ------------------------------------------------------------------

    def compute_embedding_distance(
        self,
        domain_texts: List[str],
        reference_texts: List[str],
        model_name: str = "BAAI/bge-small-en-v1.5",
        sample_size: int = 500,
    ) -> Dict[str, float]:
        """Compute cosine distance between mean domain and reference embeddings.

        The base LLM is released before loading BGE to stay within VRAM budget.

        Args:
            domain_texts:    Target domain texts.
            reference_texts: Reference texts.
            model_name:      Sentence-transformers model ID for embeddings.
            sample_size:     Maximum number of texts sampled from each corpus.

        Returns:
            Dict with keys: embedding_distance ([0, 2]),
                            cosine_similarity ([-1, 1]).
        """
        # Release base LLM before loading BGE
        self._release_llm()

        rng = np.random.default_rng(42)

        def _sample(texts: List[str]) -> List[str]:
            n = min(sample_size, len(texts))
            idx = rng.choice(len(texts), size=n, replace=False)
            return [texts[i] for i in idx]

        dom_sample = _sample(domain_texts)
        ref_sample = _sample(reference_texts)

        self._load_bge(model_name)

        dom_embs = self._bge_model.encode(
            dom_sample, batch_size=_EMBED_BATCH_SIZE, show_progress_bar=False
        )
        ref_embs = self._bge_model.encode(
            ref_sample, batch_size=_EMBED_BATCH_SIZE, show_progress_bar=False
        )

        dom_mean = dom_embs.mean(axis=0)
        ref_mean = ref_embs.mean(axis=0)

        cos_sim = float(
            np.dot(dom_mean, ref_mean)
            / (np.linalg.norm(dom_mean) * np.linalg.norm(ref_mean) + 1e-10)
        )
        cos_dist = 1.0 - cos_sim

        _free_gpu()  # clear embedding tensors

        result = {
            "embedding_distance": cos_dist,
            "cosine_similarity": cos_sim,
        }
        assert -1.0 - 1e-6 <= result["cosine_similarity"] <= 1.0 + 1e-6, (
            f"cosine_similarity out of range: {result['cosine_similarity']}"
        )
        assert result["embedding_distance"] <= 2.0 + 1e-6, (
            f"embedding_distance out of range: {result['embedding_distance']}"
        )
        return result

    # ------------------------------------------------------------------
    # Metric 5: Linear probe accuracy on hidden states
    # ------------------------------------------------------------------

    def compute_probe_accuracy(
        self,
        domain_texts: List[str],
        reference_texts: List[str],
        layer_index: int = -1,
        sample_size: int = 300,
    ) -> Dict[str, float]:
        """Train a linear probe on last-layer hidden states to measure separability.

        A probe accuracy of 50 % means the two distributions are identical
        (random chance); 100 % means perfectly separable.

        The BGE model is released and the base LLM is reloaded for this step.

        Args:
            domain_texts:    Target domain texts.
            reference_texts: Reference texts.
            layer_index:     Which transformer layer to extract (default: last).
            sample_size:     Max texts sampled from each corpus.

        Returns:
            Dict with keys:
              probe_accuracy  — 5-fold CV accuracy ∈ [0, 1].
              probe_distance  — (accuracy − 0.5) * 2, clamped to [0, 1].
                                0 = same distribution, 1 = maximally different.
        """
        # Release BGE and reload base LLM
        self._release_bge()
        self._load_llm()

        rng = np.random.default_rng(42)

        def _sample(texts: List[str]) -> List[str]:
            n = min(sample_size, len(texts))
            idx = rng.choice(len(texts), size=n, replace=False)
            return [texts[i] for i in idx]

        dom_sample = _sample(domain_texts)
        ref_sample = _sample(reference_texts)

        def _extract_hidden(texts: List[str]) -> np.ndarray:
            reps = []
            for text in tqdm(texts, desc="Hidden states", leave=False):
                enc = self._tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=_MAX_DIV_TOKENS,
                )
                input_ids = enc["input_ids"].to(self._torch_device)
                with torch.inference_mode():
                    out = self._model(
                        input_ids=input_ids,
                        output_hidden_states=True,
                    )
                # hidden_states: tuple of (n_layers+1) tensors, each [1, seq, hidden]
                hs = out.hidden_states[layer_index]   # [1, seq, hidden]
                # Mean-pool over sequence dimension
                rep = hs.mean(dim=1).squeeze(0).float().cpu().numpy()
                reps.append(rep)
            return np.stack(reps)

        X_dom = _extract_hidden(dom_sample)
        X_ref = _extract_hidden(ref_sample)

        X = np.concatenate([X_dom, X_ref], axis=0).astype(np.float64)
        y = np.array([1] * len(X_dom) + [0] * len(X_ref))

        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, random_state=42, C=1.0)),
        ])
        cv_scores = cross_val_score(clf, X, y, cv=5, scoring="accuracy")
        acc = float(cv_scores.mean())

        # Map: 0.5 → 0.0 distance, 1.0 → 1.0 distance
        probe_dist = float(np.clip((acc - 0.5) * 2.0, 0.0, 1.0))

        _free_gpu()

        result = {
            "probe_accuracy": acc,
            "probe_distance": probe_dist,
        }
        assert 0.0 <= result["probe_accuracy"] <= 1.0, (
            f"probe_accuracy out of range: {result['probe_accuracy']}"
        )
        assert 0.0 <= result["probe_distance"] <= 1.0, (
            f"probe_distance out of range: {result['probe_distance']}"
        )
        return result

    # ------------------------------------------------------------------
    # Orchestrator: compute all metrics
    # ------------------------------------------------------------------

    def compute_all(
        self,
        domain_name: str,
        domain_texts: List[str],
        reference_texts: List[str],
    ) -> Dict[str, Any]:
        """Compute all 5 divergence metrics in sequence.

        Each metric is wrapped in a try/except so a single failure does not
        abort the whole run; failed metrics are stored as NaN.

        Args:
            domain_name:     Human-readable domain label (stored as metadata).
            domain_texts:    Target domain texts.
            reference_texts: Reference corpus texts.

        Returns:
            Flat dict with all metrics plus run metadata.
        """
        t_start = time.time()
        record: Dict[str, Any] = {
            "domain":    domain_name,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model":     self.model_name,
        }

        _METRICS: List[Tuple[str, Any]] = [
            ("ppl_gap",              self.compute_ppl_gap),
            ("js_divergence",        self.compute_js_divergence),
            ("vocab_overlap",        self.compute_vocab_overlap),
            ("embedding_distance",   self.compute_embedding_distance),
            ("probe_accuracy",       self.compute_probe_accuracy),
        ]

        for metric_label, fn in _METRICS:
            t_metric = time.time()
            try:
                logger.info("[%s] Computing %s …", domain_name, metric_label)
                result = fn(domain_texts, reference_texts)
                record.update(result)
                elapsed = time.time() - t_metric
                logger.info(
                    "[%s] %s done in %.1f s: %s",
                    domain_name, metric_label, elapsed,
                    {k: f"{v:.4f}" for k, v in result.items()},
                )
            except Exception as exc:
                logger.error("[%s] %s FAILED: %s", domain_name, metric_label, exc)
                # Fill expected keys with NaN on failure
                _fallback = {
                    "ppl_gap":           {"ppl_domain": float("nan"), "ppl_reference": float("nan"), "ppl_gap": float("nan")},
                    "js_divergence":     {"js_divergence": float("nan")},
                    "vocab_overlap":     {"vocab_overlap": float("nan"), "vocab_distance": float("nan")},
                    "embedding_distance":{"embedding_distance": float("nan"), "cosine_similarity": float("nan")},
                    "probe_accuracy":    {"probe_accuracy": float("nan"), "probe_distance": float("nan")},
                }
                record.update(_fallback.get(metric_label, {}))

        record["computation_time_sec"] = round(time.time() - t_start, 2)
        return record


# ---------------------------------------------------------------------------
# Orchestrator function
# ---------------------------------------------------------------------------

def run_divergence_study(
    config: Any,
    output_path: str,
) -> "pandas.DataFrame":  # type: ignore[name-defined]
    """Run divergence measurement for all domains and persist results.

    Args:
        config:      RankDXConfig instance (or any object exposing .models,
                     .domains, .paths).
        output_path: Path to write incremental JSON results and final CSV.

    Returns:
        pandas DataFrame with one row per domain.
    """
    import json
    import os
    from pathlib import Path

    import pandas as pd

    from rankdx.data_loader import format_for_training, get_reference_corpus, load_domain_dataset

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    json_path = output_path.replace(".csv", ".json") if output_path.endswith(".csv") else output_path + ".json"
    csv_path  = output_path if output_path.endswith(".csv") else output_path + ".csv"

    # Load calculator with Qwen 3B
    model_id = config.models["qwen3b"]
    calc = DivergenceCalculator(model_name=model_id)

    # Reference corpus (Wikipedia)
    print("Loading reference corpus …")
    ref_texts = get_reference_corpus(num_samples=1000, seed=42)
    print(f"  {len(ref_texts)} reference sentences loaded.")

    all_records = []

    for domain_name in config.domains:
        print(f"\n{'═' * 60}")
        print(f"  Domain: {domain_name.upper()}")
        print(f"{'═' * 60}")

        # Load 1000 domain training samples for divergence estimation
        try:
            ds = load_domain_dataset(domain_name, split="train", max_samples=1000, seed=42)
            ds = format_for_training(ds, domain_name)
            domain_texts = [ex["text"] for ex in ds if ex.get("text", "").strip()]
        except Exception as exc:
            print(f"  [SKIP] Could not load {domain_name}: {exc}")
            continue

        print(f"  {len(domain_texts)} domain texts prepared.")

        record = calc.compute_all(domain_name, domain_texts, ref_texts)
        all_records.append(record)

        # Incremental JSON save (crash-safe)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(all_records, f, indent=2)

        # Per-domain summary
        print(f"\n  Results for {domain_name}:")
        for k, v in record.items():
            if k not in ("domain", "timestamp", "model"):
                print(f"    {k:30s}: {v}")

    # Final DataFrame + CSV
    df = pd.DataFrame(all_records)
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # Correlation matrix over numeric divergence columns
    numeric_cols = [
        "ppl_gap", "js_divergence", "vocab_distance",
        "embedding_distance", "probe_distance",
    ]
    available = [c for c in numeric_cols if c in df.columns]
    if len(available) >= 2:
        print("\nCorrelation matrix (divergence features):")
        print(df[available].corr().round(3).to_string())

    return df


# ---------------------------------------------------------------------------
# Quick self-test (identical distributions → near-zero divergence)
# ---------------------------------------------------------------------------

def quick_test() -> None:
    """Verify all metrics return ~0 divergence for identical input distributions.

    Uses 50 short English sentences as both domain and reference.
    Runs *without* a GPU or real LLM — monkey-patches the tokenizer and
    model with lightweight stand-ins so the test completes in seconds.
    """
    import math
    import types
    import unittest.mock as mock
    import warnings

    SEED_TEXTS = [
        f"The quick brown fox jumps over the lazy dog sentence number {i}."
        for i in range(50)
    ]

    # ----------------------------------------------------------------
    # Build a minimal fake tokenizer (character-level word tokenizer)
    # ----------------------------------------------------------------
    class _FakeTok:
        pad_token = "[PAD]"
        eos_token = "[EOS]"

        def encode(self, text, truncation=True, max_length=512, add_special_tokens=False):
            return [hash(w) % 10_000 for w in text.lower().split()][:max_length]

        def __call__(self, texts, return_tensors="pt", padding=True,
                     truncation=True, max_length=512):
            if isinstance(texts, str):
                texts = [texts]
            ids_list = [self.encode(t, max_length=max_length) for t in texts]
            max_len = max(len(ids) for ids in ids_list)
            padded = [ids + [0] * (max_len - len(ids)) for ids in ids_list]
            mask   = [[1] * len(ids) + [0] * (max_len - len(ids)) for ids in ids_list]
            return {
                "input_ids":      torch.tensor(padded),
                "attention_mask": torch.tensor(mask),
            }

    # ----------------------------------------------------------------
    # Build a minimal fake causal LM (returns near-zero loss + dummy hidden states)
    # ----------------------------------------------------------------
    _hidden_dim = 64

    class _FakeOutput:
        def __init__(self, seq_len):
            self.loss = torch.tensor(2.0)   # PPL ≈ e^2 ≈ 7.4, same for both corpora
            # hidden_states[-1]: [1, seq_len, hidden_dim]
            self.hidden_states = (
                torch.zeros(1, seq_len, _hidden_dim),  # layer 0
                torch.randn(1, seq_len, _hidden_dim),  # layer -1 (last)
            )

    class _FakeModel:
        def eval(self): return self
        def __call__(self, input_ids, attention_mask=None, labels=None,
                     output_hidden_states=False):
            return _FakeOutput(seq_len=input_ids.shape[1])

    # ----------------------------------------------------------------
    # Build a minimal fake BGE (sentence-transformer stand-in)
    # ----------------------------------------------------------------
    class _FakeBGE:
        def encode(self, texts, batch_size=64, show_progress_bar=False):
            rng = np.random.default_rng(0)
            # All embeddings identical → cosine dist = 0
            base = rng.random(128)
            base /= np.linalg.norm(base)
            return np.tile(base, (len(texts), 1))

    # ----------------------------------------------------------------
    # Instantiate and inject fakes
    # ----------------------------------------------------------------
    calc = DivergenceCalculator.__new__(DivergenceCalculator)
    calc.model_name    = "fake-model"
    calc.tokenizer_name = "fake-model"
    calc.device        = "cpu"
    calc._torch_device = "cpu"
    calc._model        = _FakeModel()
    calc._tokenizer    = _FakeTok()
    calc._bge_model    = _FakeBGE()

    # Patch lifecycle methods so they don't try to free/load real models
    calc._load_llm      = lambda: None
    calc._release_llm   = lambda: None
    calc._load_bge      = lambda name: None
    calc._release_bge   = lambda: None

    # ----------------------------------------------------------------
    # Run each metric and assert near-zero divergence
    # ----------------------------------------------------------------
    tol = 0.05  # generous tolerance for synthetic identical distributions

    print("quick_test: PPL gap …")
    ppl_res = calc.compute_ppl_gap(SEED_TEXTS, SEED_TEXTS)
    assert abs(ppl_res["ppl_gap"]) < tol, f"PPL gap should be ~0, got {ppl_res['ppl_gap']}"

    print("quick_test: JS divergence …")
    js_res = calc.compute_js_divergence(SEED_TEXTS, SEED_TEXTS)
    assert js_res["js_divergence"] < tol, f"JS divergence should be ~0, got {js_res['js_divergence']}"

    print("quick_test: Vocab overlap …")
    vo_res = calc.compute_vocab_overlap(SEED_TEXTS, SEED_TEXTS)
    assert vo_res["vocab_distance"] < tol, f"Vocab distance should be ~0, got {vo_res['vocab_distance']}"

    print("quick_test: Embedding distance …")
    ed_res = calc.compute_embedding_distance(SEED_TEXTS, SEED_TEXTS)
    assert ed_res["embedding_distance"] < tol, f"Embedding distance should be ~0, got {ed_res['embedding_distance']}"

    print("quick_test: Probe accuracy …")
    # Probe on identical distributions → accuracy ≈ 0.5 (random) → distance ≈ 0
    # With fake random hidden states the probe may learn some noise; allow up to 0.7 acc.
    # Suppress sklearn L-BFGS RuntimeWarnings that can arise from random feature matrices
    # in the test fixture — these are harmless and do not affect the assertion.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
        pa_res = calc.compute_probe_accuracy(SEED_TEXTS, SEED_TEXTS)
    assert pa_res["probe_accuracy"] <= 0.75, (
        f"Probe accuracy on identical texts unexpectedly high: {pa_res['probe_accuracy']}"
    )

    print("All assertions passed.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    quick_test()
