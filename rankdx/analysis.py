# RankDX — Phase 3 Analysis & Predictive Model
#
# After all 60 training runs are complete, this module:
#   1. Loads experiment_log.csv + divergence_matrix.json
#   2. Determines Pareto-optimal rank per (domain, model)
#   3. Computes Pearson r / Spearman ρ for each divergence metric
#   4. Fits a log-linear rank-prediction model (LOO-CV validated)
#   5. Generates the RankDX lookup table

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DIVERGENCE_METRICS: List[str] = [
    "ppl_gap",
    "js_divergence",
    "vocab_distance",
    "embedding_distance",
    "probe_distance",
]

_PPL_BINS        = [0, 100, 200, 350, float("inf")]
_PPL_BIN_LABELS  = ["< 100", "100–200", "200–350", "> 350"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_experiment_data(config: Any) -> pd.DataFrame:
    """Load experiment_log.csv and divergence_matrix.json and merge them.

    Args:
        config: RankDXConfig instance supplying config.paths.

    Returns:
        Merged DataFrame with columns from both sources.
        Rows without divergence data are retained (NaN divergence columns).
    """
    log_path = os.path.join(config.paths["results"], "experiment_log.csv")
    div_path = os.path.join(
        config.paths["divergence"], "divergence_matrix.json"
    )

    if not os.path.exists(log_path):
        raise FileNotFoundError(
            f"experiment_log.csv not found at {log_path}. "
            "Complete Phase 2 (rank sweep) first."
        )

    df = pd.read_csv(log_path)
    logger.info("Loaded %d experiment rows from %s", len(df), log_path)

    if "status" in df.columns:
        df = df[df["status"].fillna("completed") == "completed"].copy()

    # Rename 'model' → 'model_key' for consistency if needed
    if "model" in df.columns and "model_key" not in df.columns:
        df = df.rename(columns={"model": "model_key"})

    # Merge divergence metrics if available
    if os.path.exists(div_path):
        with open(div_path, "r", encoding="utf-8") as f:
            div_raw = json.load(f)

        # div_raw can be a dict with metadata, a bare dict of domains, or a list of records
        if isinstance(div_raw, dict) and "domains" in div_raw:
            div_records = [{"domain": key, **value} for key, value in div_raw["domains"].items()]
        elif isinstance(div_raw, dict):
            div_records = [
                {"domain": key, **value}
                for key, value in div_raw.items()
                if not str(key).startswith("_")
            ]
        else:
            div_records = div_raw

        div_df = pd.DataFrame(div_records)
        logger.info("Loaded divergence matrix: %d domains", len(div_df))

        # Keep only the columns we need
        keep_cols = ["domain"] + [c for c in DIVERGENCE_METRICS if c in div_df.columns]
        div_df = div_df[keep_cols]

        df = df.merge(div_df, on="domain", how="left")
    else:
        logger.warning("divergence_matrix.json not found — divergence columns will be NaN.")
        for m in DIVERGENCE_METRICS:
            df[m] = float("nan")

    return df


# ---------------------------------------------------------------------------
# Optimal rank extraction
# ---------------------------------------------------------------------------

def find_optimal_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Determine the Pareto-optimal rank for each (domain, model_key) pair.

    Uses the Pareto frontier approach from evaluator.compute_pareto_optimal_rank
    (accuracy vs. retention trade-off).

    Args:
        df: Full experiment DataFrame (from load_experiment_data).

    Returns:
        DataFrame with one row per (domain, model_key) plus optimal_rank column.
    """
    from rankdx.evaluator import compute_pareto_optimal_rank

    rows = []
    if "status" in df.columns:
        df = df[df["status"].fillna("completed") == "completed"].copy()
    for (domain, model_key), group in df.groupby(["domain", "model_key"]):
        try:
            result = compute_pareto_optimal_rank(df, domain=domain, model_key=model_key)
            # Attach divergence metrics from any row for this domain
            div_vals = {}
            for m in DIVERGENCE_METRICS:
                if m in df.columns:
                    vals = group[m].dropna()
                    div_vals[m] = float(vals.iloc[0]) if len(vals) > 0 else float("nan")
            rows.append({
                "domain":     domain,
                "model_key":  model_key,
                "optimal_rank": result["optimal_rank"],
                "domain_acc": result["domain_acc"],
                "delta_mmlu": result["delta_mmlu"],
                **div_vals,
            })
        except Exception as exc:
            logger.warning("Could not find optimal rank for %s/%s: %s", domain, model_key, exc)

    optimal_df = pd.DataFrame(rows)
    logger.info("Optimal ranks determined for %d (domain, model) pairs.", len(optimal_df))
    return optimal_df


# ---------------------------------------------------------------------------
# Correlation analysis
# ---------------------------------------------------------------------------

def compute_divergence_rank_correlations(optimal_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson r and Spearman ρ between each divergence metric and optimal rank.

    Args:
        optimal_df: Output of find_optimal_ranks() — one row per (domain, model_key).
                    Must have columns: [optimal_rank, ppl_gap, js_divergence, ...].

    Returns:
        DataFrame sorted by Pearson |r| (descending) with columns:
        [metric, pearson_r, pearson_p, spearman_rho, spearman_p, significant].
    """
    rows = []
    for metric in DIVERGENCE_METRICS:
        if metric not in optimal_df.columns:
            continue
        valid = optimal_df[[metric, "optimal_rank"]].dropna()
        if len(valid) < 3:
            logger.warning("Not enough data for %s correlation (n=%d).", metric, len(valid))
            continue
        x = valid[metric].values
        y = valid["optimal_rank"].values
        pr, pp = pearsonr(x, y)
        sr, sp = spearmanr(x, y)
        rows.append({
            "metric":       metric,
            "pearson_r":    round(float(pr), 4),
            "pearson_p":    round(float(pp), 4),
            "spearman_rho": round(float(sr), 4),
            "spearman_p":   round(float(sp), 4),
            "significant":  bool(pp < 0.05),
        })

    corr_df = pd.DataFrame(rows)
    if not corr_df.empty:
        corr_df = corr_df.sort_values("pearson_r", key=abs, ascending=False).reset_index(drop=True)
    return corr_df


# ---------------------------------------------------------------------------
# Predictive model: log-linear rank ~ α * log(ppl_gap) + β
# ---------------------------------------------------------------------------

def fit_predictive_model(optimal_df: pd.DataFrame) -> Dict[str, Any]:
    """Fit a log-linear model: optimal_rank ~ α * log(ppl_gap + 1) + β.

    Validated with Leave-One-Out cross-validation (typically 10 data points:
    5 domains × 2 models).

    Args:
        optimal_df: Output of find_optimal_ranks().

    Returns:
        Dict with keys:
          model          — fitted sklearn LinearRegression
          loo_mae        — Leave-One-Out mean absolute error (rank units)
          loo_predictions — list of LOO predicted ranks
          loo_actuals    — list of true optimal ranks
          coef           — slope of log(ppl_gap)
          intercept      — regression intercept
    """
    valid = optimal_df[["ppl_gap", "optimal_rank"]].dropna()
    if len(valid) < 4:
        raise ValueError(
            f"Need at least 4 data points for LOO-CV, got {len(valid)}. "
            "Complete more training runs first."
        )

    X = np.log(valid["ppl_gap"].values + 1).reshape(-1, 1)
    y = valid["optimal_rank"].values.astype(float)

    loo = LeaveOneOut()
    predictions: List[float] = []
    actuals: List[float] = []

    for train_idx, test_idx in loo.split(X):
        reg = LinearRegression()
        reg.fit(X[train_idx], y[train_idx])
        pred = float(reg.predict(X[test_idx])[0])
        predictions.append(pred)
        actuals.append(float(y[test_idx[0]]))

    loo_mae = float(np.mean(np.abs(np.array(predictions) - np.array(actuals))))

    # Fit final model on all data
    final_model = LinearRegression()
    final_model.fit(X, y)
    coef = float(final_model.coef_[0])
    intercept = float(final_model.intercept_)

    print(f"LOO-CV MAE: {loo_mae:.2f} rank points")
    print(f"Model: rank = {coef:.3f} × log(PPL_Gap + 1)  +  {intercept:.3f}")

    return {
        "model":           final_model,
        "loo_mae":         loo_mae,
        "loo_predictions": predictions,
        "loo_actuals":     actuals,
        "coef":            coef,
        "intercept":       intercept,
    }


def predict_rank(ppl_gap: float, model_result: Dict[str, Any]) -> int:
    """Predict optimal LoRA rank from PPL gap using the fitted model.

    Args:
        ppl_gap:      Measured PPL gap for the target domain.
        model_result: Output of fit_predictive_model().

    Returns:
        Predicted rank (nearest value from [2, 4, 8, 16, 32, 64]).
    """
    reg: LinearRegression = model_result["model"]
    X = np.log(ppl_gap + 1).reshape(1, -1)
    raw = float(reg.predict(X)[0])
    # Snap to valid rank values
    valid_ranks = [2, 4, 8, 16, 32, 64]
    nearest = min(valid_ranks, key=lambda r: abs(r - raw))
    return nearest


# ---------------------------------------------------------------------------
# Lookup table
# ---------------------------------------------------------------------------

def generate_lookup_table(optimal_df: pd.DataFrame) -> pd.DataFrame:
    """Generate the RankDX rank recommendation lookup table.

    Bins PPL Gap and recommends median optimal rank for each (bin, model).

    PPL Gap bins:
        < 100     → very low divergence
        100–200   → moderate divergence
        200–350   → high divergence
        > 350     → very high divergence (code-like)

    Args:
        optimal_df: Output of find_optimal_ranks().

    Returns:
        DataFrame indexed by PPL bin with a column per model_key.
    """
    df = optimal_df.copy()
    df["ppl_bin"] = pd.cut(
        df["ppl_gap"],
        bins=_PPL_BINS,
        labels=_PPL_BIN_LABELS,
        right=False,
    )
    table = (
        df.groupby(["ppl_bin", "model_key"], observed=False)["optimal_rank"]
        .median()
        .unstack()
    )
    table.columns.name = None
    # Round to nearest valid rank
    valid_ranks = [2, 4, 8, 16, 32, 64]
    for col in table.columns:
        table[col] = table[col].apply(
            lambda v: min(valid_ranks, key=lambda r: abs(r - v)) if not pd.isna(v) else v
        )
    return table


# ---------------------------------------------------------------------------
# Cross-model consistency (RQ3)
# ---------------------------------------------------------------------------

def compute_cross_model_consistency(optimal_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute Spearman ρ between optimal ranks of the two model families.

    Answers RQ3: does the rank–divergence relationship generalise?
    Success criterion: Spearman ρ > 0.70.

    Args:
        optimal_df: Output of find_optimal_ranks().

    Returns:
        Dict with keys: spearman_rho, spearman_p, consistent (bool).
    """
    models = optimal_df["model_key"].unique()
    if len(models) < 2:
        return {"spearman_rho": float("nan"), "spearman_p": float("nan"), "consistent": False}

    pivot = (
        optimal_df.pivot_table(index="domain", columns="model_key", values="optimal_rank")
        .dropna()
    )
    if pivot.shape[0] < 3:
        return {"spearman_rho": float("nan"), "spearman_p": float("nan"), "consistent": False}

    m1, m2 = pivot.columns[0], pivot.columns[1]
    rho, p = spearmanr(pivot[m1], pivot[m2])
    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p":   round(float(p), 4),
        "consistent":   bool(rho > 0.70),
    }


# ---------------------------------------------------------------------------
# Summary report
# ---------------------------------------------------------------------------

def print_summary_report(
    corr_df: pd.DataFrame,
    model_result: Dict[str, Any],
    lookup_table: pd.DataFrame,
    consistency: Dict[str, Any],
) -> None:
    """Print a human-readable Phase 3 analysis summary."""
    sep = "─" * 60

    print(f"\n{'═' * 60}")
    print("  RankDX Phase 3 — Analysis Summary")
    print(f"{'═' * 60}")

    print(f"\n{sep}")
    print("  Divergence–Rank Correlation Table")
    print(sep)
    print(corr_df.to_string(index=False))
    print("\nMetric notes: legal uses label-set F1 on EURLEX, code uses exact HumanEval pass@1.")

    print(f"\n{sep}")
    print("  Predictive Model (log-linear)")
    print(sep)
    print(
        f"  rank = {model_result['coef']:.3f} × log(PPL_Gap + 1)  "
        f"+  {model_result['intercept']:.3f}"
    )
    print(f"  LOO-CV MAE: {model_result['loo_mae']:.2f} rank points")

    print(f"\n{sep}")
    print("  RankDX Lookup Table (Pareto-optimal ranks)")
    print(sep)
    print(lookup_table.to_string())

    print(f"\n{sep}")
    print("  Cross-Model Consistency (RQ3)")
    print(sep)
    rho = consistency["spearman_rho"]
    print(
        f"  Spearman ρ = {rho:.4f}  "
        f"({'✓ consistent' if consistency['consistent'] else '✗ inconsistent'})"
    )
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    from rankdx.config import cfg

    try:
        df = load_experiment_data(cfg)
        print(f"Loaded {len(df)} rows.")

        optimal_df = find_optimal_ranks(df)
        print(optimal_df[["domain", "model_key", "optimal_rank"]].to_string(index=False))

        corr_df = compute_divergence_rank_correlations(optimal_df)
        model_result = fit_predictive_model(optimal_df)
        lookup_table = generate_lookup_table(optimal_df)
        consistency = compute_cross_model_consistency(optimal_df)

        print_summary_report(corr_df, model_result, lookup_table, consistency)

    except FileNotFoundError as e:
        print(f"[INFO] {e}")
        print("Run Phase 1 and Phase 2 first to generate the required data files.")
