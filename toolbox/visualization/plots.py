import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from toolbox.logger import get_logger
from toolbox.visualization.style import VALID_BACKENDS, apply_style, save_figure, check_backend, finish

logger = get_logger(__name__)

DEFAULT_DIR = "reports/figures"


def plot_distribution(df, column, backend="static",
                      output_dir=DEFAULT_DIR, filename=None):
    check_backend(backend)
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found")

    series = df[column].dropna()
    is_numeric = pd.api.types.is_numeric_dtype(series)
    kind = "Histogram" if is_numeric else "Bar"
    title = f"Distribution of {column} ({kind})"

    if backend == "static":
        apply_style()
        fig, ax = plt.subplots()
        if is_numeric:
            sns.histplot(series, kde=True, ax=ax)
        else:
            sns.countplot(x=series, ax=ax)
        ax.set_title(title)
    else:
        if is_numeric:
            fig = px.histogram(series.to_frame(), x=column)
        else:
            counts = series.value_counts()
            fig = go.Figure(go.Bar(x=list(counts.index), y=list(counts.values)))
        fig.update_layout(title=title)

    return finish(fig, backend, output_dir, filename, f"distribution_{column}")


def plot_correlation(stats_result, method="pearson", backend="static",
                     output_dir=DEFAULT_DIR, filename=None):
    check_backend(backend)
    if method not in stats_result["correlations"]:
        raise ValueError(f"Method '{method}' not found in correlations")

    corr = pd.DataFrame(stats_result["correlations"][method])
    title = f"{method.capitalize()} correlation"

    if backend == "static":
        apply_style()
        fig, ax = plt.subplots()
        sns.heatmap(corr, annot=True, ax=ax)
        ax.set_title(title)
    else:
        fig = px.imshow(corr, text_auto=True)
        fig.update_layout(title=title)

    return finish(fig, backend, output_dir, filename, f"correlation_{method}")


def plot_missing(df, backend="static", output_dir=DEFAULT_DIR, filename=None):
    check_backend(backend)
    pct = df.isnull().mean() * 100

    if backend == "static":
        apply_style()
        fig, ax = plt.subplots()
        ax.bar(list(pct.index), list(pct.values))
        ax.set_ylabel("% missing")
        ax.set_title("Missing values by column")
    else:
        fig = go.Figure(go.Bar(x=list(pct.index), y=list(pct.values)))
        fig.update_layout(title="Missing values by column", yaxis_title="% missing")

    return finish(fig, backend, output_dir, filename, "missing")


def plot_metric_comparison_chart(metric_dict, title, backend="static",
                                 output_dir=DEFAULT_DIR, filename=None):
    check_backend(backend)
    if metric_dict is None or len(metric_dict) == 0:
        raise ValueError("Metric dictionary is empty")

    names, values = list(metric_dict), list(metric_dict.values())

    if backend == "static":
        apply_style()
        fig, ax = plt.subplots()
        ax.bar(names, values)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
    else:
        fig = go.Figure(go.Bar(x=names, y=values))
        fig.update_layout(title=title)

    return finish(fig, backend, output_dir, filename, "metric_comparison")