# RankDX — Package Init

from rankdx.config import (
    DOMAINS,
    FORGETTING_BENCHMARK,
    LORA_DEFAULTS,
    MODELS,
    PATHS,
    RANK_SWEEP,
    TRAIN_DEFAULTS,
    RankDXConfig,
    cfg,
)
from rankdx.data_loader import (
    format_for_training,
    get_reference_corpus,
    load_domain_dataset,
    load_domain_eval_dataset,
    load_forgetting_benchmark,
    load_mmlu_pro_subset,
    prepare_divergence_texts,
)
from rankdx.qlora_trainer import (
    QLoRATrainer,
    check_memory_safe,
    run_single_experiment,
)
from rankdx.utils import (
    check_session_time,
    format_time,
    get_gpu_memory,
    get_gpu_memory_reserved,
    load_json,
    log_experiment,
    save_json,
    set_seed,
)
from rankdx.evaluator import (
    RankDXEvaluator,
    evaluate_domain,
    evaluate_mmlu_pro,
    compute_pareto_optimal_rank,
    log_run_results,
    sanity_check_run,
)
from rankdx.analysis import (
    load_experiment_data,
    find_optimal_ranks,
    compute_divergence_rank_correlations,
    fit_predictive_model,
    predict_rank,
    generate_lookup_table,
    compute_cross_model_consistency,
    print_summary_report,
    DIVERGENCE_METRICS,
)
from rankdx.visualize import (
    plot_divergence_heatmap,
    plot_rank_accuracy_curves,
    plot_divergence_rank_scatter,
    plot_lookup_heatmap,
    plot_pareto_frontiers,
)

__all__ = [
    # config
    "DOMAINS", "FORGETTING_BENCHMARK", "LORA_DEFAULTS", "MODELS",
    "PATHS", "RANK_SWEEP", "TRAIN_DEFAULTS", "RankDXConfig", "cfg",
    # data_loader
    "format_for_training", "get_reference_corpus",
    "load_domain_dataset", "load_domain_eval_dataset",
    "load_forgetting_benchmark", "load_mmlu_pro_subset",
    "prepare_divergence_texts",
    # qlora_trainer
    "QLoRATrainer", "check_memory_safe", "run_single_experiment",
    # utils
    "check_session_time", "format_time", "get_gpu_memory",
    "get_gpu_memory_reserved", "load_json", "log_experiment",
    "save_json", "set_seed",
    # evaluator
    "RankDXEvaluator", "evaluate_domain", "evaluate_mmlu_pro",
    "compute_pareto_optimal_rank",
    "log_run_results", "sanity_check_run",
    # analysis
    "load_experiment_data", "find_optimal_ranks",
    "compute_divergence_rank_correlations", "fit_predictive_model",
    "predict_rank", "generate_lookup_table",
    "compute_cross_model_consistency", "print_summary_report",
    "DIVERGENCE_METRICS",
    # visualize
    "plot_divergence_heatmap", "plot_rank_accuracy_curves",
    "plot_divergence_rank_scatter", "plot_lookup_heatmap",
    "plot_pareto_frontiers",
]
