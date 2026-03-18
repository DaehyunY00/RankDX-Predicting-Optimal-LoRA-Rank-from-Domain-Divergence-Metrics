# RankDX — Figure Generation (Phase 3)
#
# Three figures:
#   Figure 1 — Divergence heatmap (5 metrics × 5 domains)
#   Figure 2 — Rank–accuracy curves (6 ranks × 5 domains × 2 models)
#   Figure 3 — Divergence–rank scatter with regression line
#
# Optionally also produces per-domain Pareto frontier plots.

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "rankdx-mpl"))

import matplotlib
matplotlib.use("Agg")   # headless backend for Colab / script use
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Style defaults
# ---------------------------------------------------------------------------

PALETTE = "mako"
FIG_DPI  = 150
FONT_SIZE = 10

_METRIC_LABELS = {
    "ppl_gap":            "PPL Gap",
    "js_divergence":      "JS Divergence",
    "vocab_distance":     "Vocab Distance",
    "embedding_distance": "Embedding Distance",
    "probe_distance":     "Probe Distance",
}

_DOMAIN_ORDER = ["science", "finance", "legal", "medical", "code"]
_RANK_ORDER   = [2, 4, 8, 16, 32, 64]


def _ensure_dir(path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure 1 — Divergence heatmap
# ---------------------------------------------------------------------------

def plot_divergence_heatmap(
    divergence_df: pd.DataFrame,
    save_path: str = "results/figures/divergence_heatmap.png",
) -> None:
    """Plot a heatmap of all 5 divergence metrics across 5 domains.

    Args:
        divergence_df: DataFrame with columns [domain, ppl_gap, js_divergence,
                       vocab_distance, embedding_distance, probe_distance].
        save_path:     Output file path (PNG).
    """
    _ensure_dir(save_path)
    metrics = [m for m in _METRIC_LABELS if m in divergence_df.columns]
    domains = [d for d in _DOMAIN_ORDER if d in divergence_df["domain"].values]

    # Build normalised matrix (column-wise min-max)
    matrix = []
    for metric in metrics:
        row = []
        for domain in domains:
            val = divergence_df.loc[divergence_df["domain"] == domain, metric]
            row.append(float(val.iloc[0]) if len(val) > 0 else float("nan"))
        matrix.append(row)

    raw_df = pd.DataFrame(matrix, index=[_METRIC_LABELS[m] for m in metrics], columns=domains)

    # Normalise each row to [0, 1] for visual comparison
    norm_df = raw_df.copy()
    for idx in norm_df.index:
        row = norm_df.loc[idx]
        rng = row.max() - row.min()
        if rng > 1e-10:
            norm_df.loc[idx] = (row - row.min()) / rng

    fig, ax = plt.subplots(figsize=(8, 4), dpi=FIG_DPI)
    sns.heatmap(
        norm_df,
        ax=ax,
        cmap=PALETTE,
        annot=raw_df.round(3),
        fmt=".3f",
        linewidths=0.5,
        cbar_kws={"label": "Normalised value"},
        annot_kws={"size": FONT_SIZE - 1},
    )
    ax.set_title("Domain Divergence Metrics (normalised row-wise)", fontsize=FONT_SIZE + 2, pad=12)
    ax.set_xlabel("Domain", fontsize=FONT_SIZE)
    ax.set_ylabel("Metric", fontsize=FONT_SIZE)
    ax.tick_params(axis="both", labelsize=FONT_SIZE - 1)
    plt.tight_layout()
    fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved divergence heatmap → %s", save_path)
    print(f"Figure 1 saved → {save_path}")


# ---------------------------------------------------------------------------
# Figure 2 — Rank–accuracy curves
# ---------------------------------------------------------------------------

def plot_rank_accuracy_curves(
    results_df: pd.DataFrame,
    save_path: str = "results/figures/rank_accuracy_curves.pdf",
) -> None:
    """Plot domain accuracy vs. LoRA rank for each (domain, model) combination.

    Args:
        results_df: Full experiment DataFrame with columns
                    [domain, model_key, rank, domain_acc].
        save_path:  Output file path (PDF).
    """
    _ensure_dir(save_path)
    if "status" in results_df.columns:
        results_df = results_df[results_df["status"].fillna("completed") == "completed"].copy()
    domains   = [d for d in _DOMAIN_ORDER if d in results_df["domain"].unique()]
    model_keys = sorted(results_df["model_key"].unique())

    n_rows = len(model_keys)
    n_cols = len(domains)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3 * n_cols, 3 * n_rows),
        sharey=False,
        dpi=FIG_DPI,
    )

    # Ensure axes is always 2-D
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    if n_cols == 1:
        axes = axes[:, np.newaxis]

    colors = sns.color_palette("husl", len(domains))

    for row_i, model_key in enumerate(model_keys):
        for col_j, domain in enumerate(domains):
            ax = axes[row_i, col_j]
            subset = results_df[
                (results_df["model_key"] == model_key)
                & (results_df["domain"] == domain)
            ].sort_values("rank")

            if subset.empty:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes, fontsize=FONT_SIZE - 2)
            else:
                ax.plot(
                    subset["rank"], subset["domain_acc"],
                    marker="o", color=colors[col_j], linewidth=1.5,
                )
                try:
                    from rankdx.evaluator import compute_pareto_optimal_rank

                    pareto = compute_pareto_optimal_rank(results_df, domain=domain, model_key=model_key)
                    ax.axvline(
                        pareto["optimal_rank"],
                        color="red",
                        linestyle="--",
                        linewidth=0.8,
                        alpha=0.6,
                    )
                except Exception:
                    pass

            ax.set_xticks(_RANK_ORDER)
            ax.set_xticklabels([str(r) for r in _RANK_ORDER], fontsize=FONT_SIZE - 2)
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
            ax.tick_params(axis="y", labelsize=FONT_SIZE - 2)
            ax.set_xlabel("LoRA rank" if row_i == n_rows - 1 else "", fontsize=FONT_SIZE - 1)
            ax.set_ylabel("Domain acc." if col_j == 0 else "", fontsize=FONT_SIZE - 1)

            if row_i == 0:
                ax.set_title(domain.capitalize(), fontsize=FONT_SIZE)
            if col_j == 0:
                ax.annotate(
                    model_key, xy=(0, 0.5), xytext=(-ax.yaxis.labelpad - 20, 0),
                    xycoords=ax.yaxis.label, textcoords="offset points",
                    rotation=90, ha="right", va="center", fontsize=FONT_SIZE - 1,
                )

    fig.suptitle("Domain Accuracy vs. LoRA Rank", fontsize=FONT_SIZE + 2, y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved rank–accuracy curves → %s", save_path)
    print(f"Figure 2 saved → {save_path}")


# ---------------------------------------------------------------------------
# Figure 3 — Divergence–rank scatter with regression line
# ---------------------------------------------------------------------------

def plot_divergence_rank_scatter(
    optimal_df: pd.DataFrame,
    model_result: Dict[str, Any],
    metric: str = "ppl_gap",
    save_path: str = "results/figures/divergence_rank_scatter.pdf",
) -> None:
    """Scatter plot of divergence metric vs. optimal rank with regression overlay.

    Args:
        optimal_df:   Output of analysis.find_optimal_ranks().
        model_result: Output of analysis.fit_predictive_model().
        metric:       Divergence metric to use as x-axis (default: ppl_gap).
        save_path:    Output file path (PDF).
    """
    _ensure_dir(save_path)

    valid = optimal_df[[metric, "optimal_rank", "model_key", "domain"]].dropna()
    model_keys = sorted(valid["model_key"].unique())
    palette = dict(zip(model_keys, sns.color_palette("tab10", len(model_keys))))

    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=FIG_DPI)

    for mk in model_keys:
        sub = valid[valid["model_key"] == mk]
        ax.scatter(
            sub[metric], sub["optimal_rank"],
            label=mk, color=palette[mk], s=60, zorder=3,
        )
        for _, row in sub.iterrows():
            ax.annotate(
                row["domain"][:3],
                (row[metric], row["optimal_rank"]),
                textcoords="offset points", xytext=(4, 4),
                fontsize=FONT_SIZE - 3, alpha=0.7,
            )

    # Regression line (log-linear)
    if "model" in model_result:
        reg = model_result["model"]
        x_range = np.linspace(valid[metric].min() * 0.9, valid[metric].max() * 1.1, 100)
        y_pred = reg.predict(np.log(x_range + 1).reshape(-1, 1))
        ax.plot(x_range, y_pred, "k--", linewidth=1.5, label="log-linear fit", zorder=2)

    ax.set_xlabel(_METRIC_LABELS.get(metric, metric), fontsize=FONT_SIZE)
    ax.set_ylabel("Optimal LoRA Rank", fontsize=FONT_SIZE)
    ax.set_yticks([2, 4, 8, 16, 32, 64])
    ax.set_yscale("log", base=2)
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.tick_params(axis="both", labelsize=FONT_SIZE - 1)
    ax.legend(fontsize=FONT_SIZE - 1)
    ax.set_title(
        f"Divergence ({_METRIC_LABELS.get(metric, metric)}) vs. Optimal LoRA Rank",
        fontsize=FONT_SIZE + 1,
    )
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved scatter → %s", save_path)
    print(f"Figure 3 saved → {save_path}")


# ---------------------------------------------------------------------------
# Lookup table heatmap
# ---------------------------------------------------------------------------

def plot_lookup_heatmap(
    lookup_table: pd.DataFrame,
    save_path: str = "results/figures/lookup_heatmap.png",
) -> None:
    """Visualise the RankDX lookup table as a heatmap.

    Args:
        lookup_table: Output of analysis.generate_lookup_table().
        save_path:    Output file path (PNG).
    """
    _ensure_dir(save_path)

    fig, ax = plt.subplots(figsize=(5, 3), dpi=FIG_DPI)
    sns.heatmap(
        lookup_table.astype(float),
        ax=ax,
        cmap="YlOrRd",
        annot=True,
        fmt=".0f",
        linewidths=0.5,
        cbar_kws={"label": "Recommended LoRA rank"},
    )
    ax.set_title("RankDX Rank Recommendation Lookup Table", fontsize=FONT_SIZE + 1, pad=10)
    ax.set_xlabel("Model", fontsize=FONT_SIZE)
    ax.set_ylabel("PPL Gap range", fontsize=FONT_SIZE)
    ax.tick_params(axis="both", labelsize=FONT_SIZE)
    plt.tight_layout()
    fig.savefig(save_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved lookup heatmap → %s", save_path)
    print(f"Lookup heatmap saved → {save_path}")


# ---------------------------------------------------------------------------
# Per-domain Pareto frontier plots
# ---------------------------------------------------------------------------

def plot_pareto_frontiers(
    results_df: pd.DataFrame,
    save_dir: str = "results/figures/pareto_frontiers",
) -> None:
    """Plot accuracy vs. forgetting Pareto frontiers for each (domain, model).

    Args:
        results_df: Full experiment DataFrame with [domain, model_key, rank,
                    domain_acc, delta_mmlu].
        save_dir:   Directory to save individual frontier PNGs.
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    if "status" in results_df.columns:
        results_df = results_df[results_df["status"].fillna("completed") == "completed"].copy()
    domains   = results_df["domain"].unique()
    model_keys = sorted(results_df["model_key"].unique())

    for domain in domains:
        for model_key in model_keys:
            subset = results_df[
                (results_df["domain"] == domain)
                & (results_df["model_key"] == model_key)
            ].copy()
            if subset.empty or "delta_mmlu" not in subset.columns:
                continue

            fig, ax = plt.subplots(figsize=(4.5, 3.5), dpi=FIG_DPI)
            sc = ax.scatter(
                subset["domain_acc"],
                subset["delta_mmlu"],
                c=np.log2(subset["rank"]),
                cmap="plasma",
                s=80,
                zorder=3,
            )
            for _, row in subset.iterrows():
                ax.annotate(
                    f"r={int(row['rank'])}",
                    (row["domain_acc"], row["delta_mmlu"]),
                    textcoords="offset points", xytext=(4, 4),
                    fontsize=FONT_SIZE - 2,
                )
            plt.colorbar(sc, ax=ax, label="log₂(rank)")
            ax.set_xlabel("Domain Accuracy", fontsize=FONT_SIZE)
            ax.set_ylabel("Δ MMLU-Pro (retention)", fontsize=FONT_SIZE)
            ax.set_title(f"Pareto: {domain} / {model_key}", fontsize=FONT_SIZE)
            ax.grid(True, linestyle="--", alpha=0.4)
            plt.tight_layout()

            fname = os.path.join(save_dir, f"pareto_{domain}_{model_key}.png")
            fig.savefig(fname, dpi=FIG_DPI, bbox_inches="tight")
            plt.close(fig)

    logger.info("Saved Pareto frontier plots → %s/", save_dir)
    print(f"Pareto frontier plots saved → {save_dir}/")


# ---------------------------------------------------------------------------
# Entry point: regenerate all figures from saved results
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")

    from rankdx.config import cfg
    from rankdx.analysis import (
        load_experiment_data,
        find_optimal_ranks,
        fit_predictive_model,
        generate_lookup_table,
    )

    try:
        df = load_experiment_data(cfg)
        optimal_df = find_optimal_ranks(df)

        # Build a minimal divergence DataFrame for the heatmap
        from rankdx.analysis import DIVERGENCE_METRICS
        div_cols = ["domain"] + [c for c in DIVERGENCE_METRICS if c in df.columns]
        div_df = df[div_cols].drop_duplicates("domain")

        model_result  = fit_predictive_model(optimal_df)
        lookup_table  = generate_lookup_table(optimal_df)

        plot_divergence_heatmap(div_df)
        plot_rank_accuracy_curves(df)
        plot_divergence_rank_scatter(optimal_df, model_result)
        plot_lookup_heatmap(lookup_table)
        plot_pareto_frontiers(df)

        print("\nAll figures generated.")

    except FileNotFoundError as e:
        print(f"[INFO] {e}")
        print("Run Phase 1 (divergence) and Phase 2 (rank sweep) first.")
