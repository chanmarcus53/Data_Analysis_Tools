import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots
from sklearn.base import is_classifier

from toolbox.logger import get_logger
from toolbox.visualization.style import apply_style, check_backend, finish

logger = get_logger(__name__)

DEFAULT_DIR = "reports/figures"


def plot_residuals(model, X_test, y_test, backend="static",
                   output_dir=DEFAULT_DIR, filename=None):
    """
    Two panels: residuals vs predicted, and a histogram of residuals.
    Regression only. Default filename: residuals
    """
    check_backend(backend)
    if is_classifier(model):
        raise ValueError("Residual plots need a regression model")

    predicted = model.predict(X_test)
    residuals = y_test - predicted

    if backend == "static":
        apply_style()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        # TODO ax1: scatter predicted vs residuals, plus ax1.axhline(0)
        ax1.scatter(predicted, residuals)
        ax1.axhline(0)
        # TODO ax2: sns.histplot(residuals, kde=True, ax=ax2)
        ax2 = sns.histplot(residuals, kde=True, ax=ax2)
    else:
        fig = make_subplots(rows=1, cols=2)
        # TODO: fig.add_trace(go.Scatter(x=..., y=..., mode="markers"), row=1, col=1)
        fig.add_trace(go.Scatter(x=predicted, y=residuals, mode="markers"), row=1, col=1)
        # TODO: fig.add_trace(go.Histogram(x=...), row=1, col=2)
        fig.add_trace(go.Histogram(x=predicted, y=residuals), row=1, col=2)
        # tests expect at least 2 traces
        fig.update_layout(title="Residuals")
    return finish(fig, backend, output_dir, filename, "residuals")


def plot_actual_vs_predicted(model, X_test, y_test, backend="static",
                             output_dir=DEFAULT_DIR, filename=None):
    """
    Scatter of actual vs predicted with a perfect-prediction diagonal.
    Default filename: actual_vs_predicted
    """
    check_backend(backend)
    predicted = model.predict(X_test)
    # TODO: lo, hi = min/max across both y_test and predicted (for the diagonal)
    lo_y, hi_y  = min(y_test), max(y_test)
    lo_pred, hi_pred = min(predicted), max(predicted)

    if backend=="static":
        fig, ax = plt.subplots()
        ax.scatter(x=X_test, y=[y_test, predicted])
        ax.plot([lo_y, hi_y], [lo_pred, hi_pred], color="red", linestyle="--")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y_test, y=predicted, mode="markers", name="Predictions"))
        fig.add_trace(go.Scatter(x=[lo_pred, hi_pred], y=[lo_y, hi_y], mode="lines", name="Perfect"))
        fig.update_layout(xaxis_title="Actual", yaxis_title="Predicted")
    return finish(fig, backend, output_dir, filename, "actual_vs_predicted")


def plot_confusion_matrix(confusion_matrix, labels=None, backend="static",
                          output_dir=DEFAULT_DIR, filename=None):
    """
    Heatmap with the count in each cell. Default filename: confusion_matrix
    """
    check_backend(backend)
    n = len(confusion_matrix)

    for m in confusion_matrix:
        if len(m) != n:
            raise ValueError("The confusion matrix is not square")

    if labels is None:
        labels = list(range(n))
    if len(labels) != n:
        raise ValueError(f"Expected {n} labels, got {len(labels)}")

    if backend=="static":
        fig, ax = plt.subplots()
        sns.heatmap(confusion_matrix, annot=True, fmt="d", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    else:
        fig = px.imshow(confusion_matrix, x=labels, y=labels, text_auto=True)
        fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
    return finish(fig, backend, output_dir, filename, "confusion_matrix")


def plot_feature_importance(importance_df, top_n=10, backend="static",
                            output_dir=DEFAULT_DIR, filename=None):
    """
    Horizontal bars for the top_n features. Default filename: feature_importance
    """
    check_backend(backend)

    if importance_df is None:
        raise ValueError("Importance Dataframe is missing from plot_feature_importance")
    if "feature" not in importance_df.columns or "importance" not in importance_df.columns:
        raise ValueError("Importance Dataframe is missing essential columns")

    top = importance_df.sort_values("importance", ascending=False).head(top_n)

    if backend=="static":
        fig, ax = plt.subplots()
        ax.barh(top["feature"], top["importance"])
        ax.invert_yaxis()
    else:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=top["importance"], y=top["feature"], orientation="h"))
        fig.update_layout(yaxis=dict(autorange="reversed"))
    return finish(fig, backend, output_dir, filename, "feature_importance")