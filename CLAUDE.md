# RankDX — Claude Code Project Instructions

## Project Context
PhD research project at CMU AI/NLP Lab.
Goal: Predict optimal LoRA rank from domain divergence metrics before training.
Target venue: ACL/EMNLP 2026 Workshop Track.

## Strict Constraints
- Colab Pro T4 GPU: max 3 hours per session, 16GB VRAM
- M4 Mac (16GB RAM): for divergence_matrix.json generation only (MPS backend)
- Models: Qwen2.5-3B-Instruct (primary), Llama-3.2-1B-Instruct (comparison)
- Training framework: Unsloth (NOT standard HuggingFace PEFT — Unsloth is 2x faster)
- Random seed: 42 everywhere
- Learning rate: 2e-4 FIXED (never tie to rank)

## File Conventions
- All paths use config.PATHS dict (never hardcode paths)
- Intermediate results saved incrementally (crash recovery)
- Every run produces a unique run_id: f"{model}_{domain}_r{rank}_{timestamp}"

## Quality Rules
- No placeholder code (no "# TODO" without implementation)
- Every function has type hints and docstring
- Every computation saves intermediate results before the next step
- assert statements for output range validation in divergence metrics

## Dataset Substitutions (from original proposal)
- Legal: `nguha/legalbench` → `coastalcph/lex_glue` (eurlex config)
  - Reason: legalbench uses unsupported loading scripts
- Code: `Magicoder-Evol` → `HuggingFaceH4/CodeAlpaca_20K`
  - Reason: Magicoder is a gated dataset requiring access approval
