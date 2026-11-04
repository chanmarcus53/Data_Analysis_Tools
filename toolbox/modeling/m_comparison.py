from toolbox.logger import get_logger
from toolbox.modeling.trainer import train
from toolbox.modeling.experiment import Experiment
from toolbox.feature_engineering.importance import _detect_task
from collections import Counter
import pandas as pd

logger = get_logger(__name__)


def compare_runs(experiment, metric, ascending=False):
    if not experiment.runs:
        raise ValueError("No runs logged yet")

    df = experiment.get_runs()

    if metric not in df.columns:
        available = [c for c in df.columns
                    if c not in ["run_number", "timestamp", "model_name", "model_path"]]
        raise ValueError(f"Metric '{metric}' not found. Available metrics: {available}")

    logger.info(f"Comparing runs by '{metric}'")
    return df.sort_values(by=metric, ascending=ascending).reset_index(drop=True)


def plot_metric_comparison(experiment, metric):
    if experiment is None:
        raise ValueError("No experiment provided")

    if not experiment.runs:
        raise ValueError("No runs logged yet")

    df = experiment.get_runs()

    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' not found in runs")

    tracker_dict = Counter()
    visual_dict = {}

    for _, row in df.iterrows():
        name = row["model_name"]
        tracker_dict[name] += 1
        key = f"{name}_{tracker_dict[name]}"
        visual_dict[key] = row[metric]

    logger.debug(f"Prepared metric comparison for '{metric}': {visual_dict}")
    return visual_dict


def compare_models(df, target, models, task="auto", experiment=None):
    if not models:
        raise ValueError("No models provided")

    if experiment is None:
        experiment = Experiment(f"compare_{target}")

    if task == "auto":
        task = _detect_task(df[target])
        logger.info(f"Auto detected task: {task}")

    model_name_counts = Counter(m.__class__.__name__ for m in models)
    model_name_seen = Counter()

    for model in models:
        name = model.__class__.__name__
        model_name_seen[name] += 1
        display_name = f"{name}_{model_name_seen[name]}" if model_name_counts[name] > 1 else name
        logger.info(f"Training {display_name}")
        train(df, target=target, model=model, task=task, experiment=experiment)

    default_metric = "f1" if task == "classification" else "r2"
    comparison_df = compare_runs(experiment, metric=default_metric, ascending=False)

    best = experiment.best_run(metric=default_metric, ascending=False)
    best_model = experiment.load_model(best["run_number"])

    logger.info(f"Best model: {best['model_name']} — "
                f"{default_metric}={best['metrics'][default_metric]}")

    return comparison_df, best_model