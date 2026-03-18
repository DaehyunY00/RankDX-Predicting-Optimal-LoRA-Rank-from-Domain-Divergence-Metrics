"""Offline-first unit tests for the RankDX research pipeline."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pytest
from datasets import Dataset


class TestConfig:
    def test_runtime_path_resolution(self):
        from rankdx.config import RankDXConfig

        local_paths = RankDXConfig.resolve_paths(
            runtime="local",
            project_root="/tmp/rankdx",
        )
        assert Path(local_paths["results"]).name == "results"
        assert Path(local_paths["checkpoints"]).name == "checkpoints"

        colab_paths = RankDXConfig.resolve_paths(
            runtime="colab",
            project_root="/content/rankdx",
            artifact_root="/content/drive/MyDrive/RankDX/results",
        )
        assert colab_paths["results"] == "/content/drive/MyDrive/RankDX/results"
        assert colab_paths["run_metadata"].endswith("/run_metadata")

    def test_rankdx_config_defaults(self):
        from rankdx.config import LOCAL_DIVERGENCE_MODEL, RankDXConfig

        cfg = RankDXConfig(runtime="local")
        assert cfg.lora_alpha(8) == 16
        assert cfg.effective_batch_size() == 16
        assert cfg.runtime_metadata["local_divergence_model"] == LOCAL_DIVERGENCE_MODEL


class TestDataLoader:
    def test_format_for_training_code(self):
        from rankdx.data_loader import format_for_training

        dataset = Dataset.from_dict(
            {
                "prompt": ["Write a function to add two numbers."],
                "completion": ["def add(a, b):\n    return a + b"],
                "input": [""],
            }
        )
        formatted = format_for_training(dataset, "code")
        assert "### Question:" in formatted[0]["text"]
        assert "### Answer:" in formatted[0]["text"]

    def test_prepare_divergence_texts_uses_raw_serialization(self, monkeypatch):
        from rankdx.data_loader import prepare_divergence_texts

        dataset = Dataset.from_dict(
            {
                "question": ["What is water made of?"],
                "choices": [{"text": ["CO2", "H2O", "O2", "NaCl"]}],
                "answerKey": ["B"],
            }
        )
        monkeypatch.setattr(
            "rankdx.data_loader.load_domain_dataset",
            lambda *args, **kwargs: dataset,
        )
        texts = prepare_divergence_texts("science", max_samples=1)
        assert texts == [
            "Science question:\nWhat is water made of?\nA) CO2\nB) H2O\nC) O2\nD) NaCl\nAnswer:\nH2O"
        ]
        assert "### Question" not in texts[0]

    def test_select_fixed_subset_uses_cache(self):
        from rankdx.data_loader import select_fixed_subset

        dataset = Dataset.from_dict({"value": list(range(10))})
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = str(Path(tmpdir) / "subset.json")
            subset1 = select_fixed_subset(dataset, max_samples=4, seed=42, cache_path=cache_path)
            subset2 = select_fixed_subset(dataset, max_samples=4, seed=999, cache_path=cache_path)
            assert subset1["value"] == subset2["value"]


class TestDivergenceMetrics:
    def _make_calc(self):
        import torch
        from rankdx.divergence_metrics import DivergenceCalculator

        class FakeTokenizer:
            pad_token = "[PAD]"
            eos_token = "[EOS]"

            def encode(self, text, truncation=True, max_length=512, add_special_tokens=False):
                return [hash(word) % 1000 for word in text.split()][:max_length]

            def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=512):
                if isinstance(texts, str):
                    texts = [texts]
                token_ids = [self.encode(text, max_length=max_length) for text in texts]
                width = max(len(ids) for ids in token_ids)
                padded = [ids + [0] * (width - len(ids)) for ids in token_ids]
                mask = [[1] * len(ids) + [0] * (width - len(ids)) for ids in token_ids]
                return {"input_ids": torch.tensor(padded), "attention_mask": torch.tensor(mask)}

        class FakeOutput:
            def __init__(self, seq_len):
                self.loss = torch.tensor(2.0)
                self.hidden_states = (
                    torch.zeros(1, seq_len, 16),
                    torch.randn(1, seq_len, 16),
                )

        class FakeModel:
            def __call__(self, input_ids, attention_mask=None, labels=None, output_hidden_states=False):
                return FakeOutput(seq_len=input_ids.shape[1])

            def eval(self):
                return self

        class FakeBGE:
            def encode(self, texts, batch_size=64, show_progress_bar=False):
                base = np.ones(8, dtype=float)
                return np.tile(base / np.linalg.norm(base), (len(texts), 1))

        calc = DivergenceCalculator.__new__(DivergenceCalculator)
        calc.model_name = "fake"
        calc.tokenizer_name = "fake"
        calc.device = "cpu"
        calc._torch_device = "cpu"
        calc._model = FakeModel()
        calc._tokenizer = FakeTokenizer()
        calc._bge_model = FakeBGE()
        calc._load_tokenizer = lambda: None
        calc._load_llm = lambda: None
        calc._release_llm = lambda: None
        calc._load_bge = lambda _: None
        calc._release_bge = lambda: None
        return calc

    @pytest.fixture
    def texts(self) -> List[str]:
        return [f"Sentence number {idx} about the same topic." for idx in range(24)]

    def test_identical_distributions_have_low_divergence(self, texts):
        calc = self._make_calc()
        assert calc.compute_js_divergence(texts, texts)["js_divergence"] == pytest.approx(0.0, abs=0.05)
        assert calc.compute_vocab_overlap(texts, texts)["vocab_distance"] == pytest.approx(0.0, abs=0.05)
        assert calc.compute_ppl_gap(texts, texts)["ppl_gap"] == pytest.approx(0.0, abs=0.05)
        assert calc.compute_embedding_distance(texts, texts)["embedding_distance"] == pytest.approx(0.0, abs=0.05)

    def test_quick_test(self):
        from rankdx.divergence_metrics import quick_test

        quick_test()


class TestQLoRATrainer:
    def test_resume_guard_returns_saved_metadata(self, monkeypatch):
        from rankdx.config import RankDXConfig
        from rankdx.qlora_trainer import QLoRATrainer

        monkeypatch.setattr("rankdx.qlora_trainer.UNSLOTH_AVAILABLE", True)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = RankDXConfig(runtime="local", artifact_root=tmpdir)
            cfg.ensure_directories()
            run_id = "qwen3b_science_r4_20260318"
            checkpoint_dir = Path(cfg.paths["checkpoints"]) / f"{run_id}_rank4"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            (checkpoint_dir / "adapter_model.safetensors").touch()
            metadata_path = Path(cfg.paths["run_metadata"]) / f"{run_id}.json"
            metadata = {
                "run_id": run_id,
                "model_key": "qwen3b",
                "domain": "science",
                "rank": 4,
                "final_train_loss": 1.234,
                "checkpoint_path": str(checkpoint_dir),
                "metadata_path": str(metadata_path),
            }
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

            trainer = QLoRATrainer(model_key="qwen3b", config=cfg)
            result = trainer.train(domain_name="science", rank=4, run_id=run_id)
            assert result["skipped"] is True
            assert result["final_train_loss"] == pytest.approx(1.234)


class TestEvaluator:
    def test_variable_choice_prompt_support(self):
        from rankdx.evaluator import _build_choice_prompt, _extract_choice_letter

        prompt = _build_choice_prompt("Pick the last option", ["A1", "B2", "C3", "D4", "E5", "F6"])
        assert "F) F6" in prompt
        assert _extract_choice_letter("The answer is F.", ["A", "B", "C", "D", "E", "F"]) == "F"

    def test_evaluate_multiple_choice_dataset_handles_six_options(self):
        from rankdx.evaluator import RankDXEvaluator

        evaluator = RankDXEvaluator()
        outputs = iter(["F", "A"])
        evaluator._generate_text = lambda *args, **kwargs: next(outputs)  # type: ignore[method-assign]
        dataset = [
            {"question": "Select the last option", "options": ["a", "b", "c", "d", "e", "f"], "answer": 5},
            {"question": "Select the first option", "options": ["a", "b"], "answer": 0},
        ]
        result = evaluator.evaluate_multiple_choice_dataset(
            model=object(),
            tokenizer=object(),
            dataset=dataset,
            question_getter=lambda ex: ex["question"],
            options_getter=lambda ex: ex["options"],
            answer_getter=lambda ex, num_options: "F" if num_options == 6 else "A",
        )
        assert result["domain_acc"] == pytest.approx(1.0)

    def test_legal_dataset_uses_f1_overlap(self):
        from rankdx.evaluator import RankDXEvaluator

        evaluator = RankDXEvaluator()
        outputs = iter(["12, 42", "7"])
        evaluator._generate_text = lambda *args, **kwargs: next(outputs)  # type: ignore[method-assign]
        dataset = [
            {"text": "legal text", "labels": [12, 42]},
            {"text": "other legal text", "labels": [7, 9]},
        ]
        result = evaluator.evaluate_legal_dataset(model=object(), tokenizer=object(), dataset=dataset)
        assert result["domain_acc"] == pytest.approx((1.0 + (2 / 3)) / 2, rel=1e-3)

    def test_execute_humaneval_candidate(self):
        from rankdx.evaluator import RankDXEvaluator

        assert RankDXEvaluator._execute_humaneval_candidate(
            prompt="def add(a, b):\n",
            completion="    return a + b\n",
            test_code="def check(candidate):\n    assert candidate(1, 2) == 3\n",
            entry_point="add",
        )
        assert not RankDXEvaluator._execute_humaneval_candidate(
            prompt="def add(a, b):\n",
            completion="    return a - b\n",
            test_code="def check(candidate):\n    assert candidate(1, 2) == 3\n",
            entry_point="add",
        )

    def test_pending_code_eval_resume(self, monkeypatch):
        from rankdx.config import RankDXConfig
        from rankdx.evaluator import RankDXEvaluator

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = RankDXConfig(runtime="local", artifact_root=tmpdir)
            evaluator = RankDXEvaluator(config=cfg)
            pending_path = evaluator.persist_pending_code_eval(
                {
                    "run_id": "code_run",
                    "checkpoint_path": "/tmp/checkpoint",
                    "domain": "code",
                    "model_key": "qwen3b",
                    "mmlu_before": 0.4,
                    "mmlu_after": 0.38,
                    "delta_mmlu": -0.02,
                }
            )

            monkeypatch.setattr(evaluator, "load_finetuned_model", lambda *_: (object(), object()))
            monkeypatch.setattr(evaluator, "_cleanup_loaded_model", lambda *args, **kwargs: None)
            monkeypatch.setattr(
                "rankdx.evaluator.load_domain_eval_dataset",
                lambda *args, **kwargs: [{"prompt": "def f():\n", "test": "def check(candidate):\n    assert True\n", "entry_point": "f"}],
            )
            monkeypatch.setattr(
                evaluator,
                "evaluate_code_exact_dataset",
                lambda *args, **kwargs: {"domain_acc": 1.0, "total": 1, "correct": 1, "code_eval_mode": "exact"},
            )

            result = evaluator.complete_pending_code_eval(pending_path)
            assert result["status"] == "completed"
            assert result["domain_acc"] == pytest.approx(1.0)
            assert not Path(pending_path).exists()

    def test_log_run_results_includes_metadata(self):
        from rankdx.evaluator import log_run_results

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "experiment_log.csv"
            log_run_results(
                run_id="run_1",
                model_key="qwen3b",
                domain="code",
                rank=16,
                alpha=32,
                domain_acc=0.45,
                mmlu_before=0.4,
                mmlu_after=0.38,
                final_train_loss=1.23,
                elapsed_seconds=123.0,
                log_path=str(log_path),
                code_eval_mode="exact",
                checkpoint_path="/tmp/checkpoint",
                metadata_path="/tmp/meta.json",
            )
            row = next(csv.DictReader(log_path.open()))
            assert row["code_eval_mode"] == "exact"
            assert row["checkpoint_path"] == "/tmp/checkpoint"
            assert float(row["final_train_loss"]) == pytest.approx(1.23)


class TestAnalysis:
    def test_load_experiment_data_supports_metadata_wrapped_divergence(self):
        from rankdx.analysis import load_experiment_data
        from rankdx.config import RankDXConfig

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = RankDXConfig(runtime="local", artifact_root=tmpdir)
            cfg.ensure_directories()
            log_path = Path(cfg.paths["results"]) / "experiment_log.csv"
            div_path = Path(cfg.paths["divergence"]) / "divergence_matrix.json"

            log_df = pd.DataFrame(
                [
                    {
                        "run_id": "run1",
                        "status": "completed",
                        "model_key": "qwen3b",
                        "domain": "science",
                        "rank": 4,
                        "domain_acc": 0.7,
                        "delta_mmlu": -0.01,
                    }
                ]
            )
            log_df.to_csv(log_path, index=False)
            div_path.write_text(
                json.dumps(
                    {
                        "_metadata": {"runtime": "local"},
                        "domains": {"science": {"ppl_gap": 50.0, "probe_distance": 0.2}},
                    }
                ),
                encoding="utf-8",
            )

            merged = load_experiment_data(cfg)
            assert merged.loc[0, "ppl_gap"] == pytest.approx(50.0)

    def test_analysis_pipeline(self):
        from rankdx.analysis import (
            compute_cross_model_consistency,
            compute_divergence_rank_correlations,
            fit_predictive_model,
            generate_lookup_table,
        )

        optimal_df = pd.DataFrame(
            {
                "domain": ["science", "finance", "legal", "medical", "code"] * 2,
                "model_key": ["qwen3b"] * 5 + ["llama1b"] * 5,
                "optimal_rank": [4, 8, 16, 32, 64, 2, 4, 8, 16, 32],
                "ppl_gap": [60, 120, 210, 320, 500] * 2,
                "js_divergence": [0.1, 0.2, 0.3, 0.4, 0.5] * 2,
                "vocab_distance": [0.2, 0.3, 0.4, 0.5, 0.7] * 2,
                "embedding_distance": [0.05, 0.1, 0.15, 0.2, 0.35] * 2,
                "probe_distance": [0.1, 0.25, 0.45, 0.7, 0.9] * 2,
            }
        )

        corr_df = compute_divergence_rank_correlations(optimal_df)
        assert len(corr_df) == 5

        model_result = fit_predictive_model(optimal_df)
        assert model_result["loo_mae"] >= 0.0

        lookup = generate_lookup_table(optimal_df)
        assert "qwen3b" in lookup.columns

        consistency = compute_cross_model_consistency(optimal_df)
        assert -1.0 <= consistency["spearman_rho"] <= 1.0


@pytest.mark.slow
class TestSlowIntegration:
    def test_reference_corpus(self):
        from rankdx.data_loader import get_reference_corpus

        texts = get_reference_corpus(num_samples=5, seed=42)
        assert len(texts) == 5
