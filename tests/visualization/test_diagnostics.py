import os
import matplotlib.figure
import plotly.graph_objects as go
import pytest
from toolbox.visualization.diagnostics import (
    plot_residuals, plot_actual_vs_predicted, plot_confusion_matrix, plot_feature_importance
)

BACKENDS = ["static", "interactive"]
EXT = {"static": "png", "interactive": "html"}


def is_figure(fig, backend):
    cls = matplotlib.figure.Figure if backend == "static" else go.Figure
    return isinstance(fig, cls)


class TestPlotResiduals:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_returns_figure_and_saves(self, fitted_regressor, tmp_path, backend):
        model, X, y = fitted_regressor
        fig = plot_residuals(model, X, y, backend=backend, output_dir=str(tmp_path))
        assert is_figure(fig, backend)
        assert os.path.exists(tmp_path / f"residuals.{EXT[backend]}")

    def test_static_has_two_panels(self, fitted_regressor, tmp_path):
        model, X, y = fitted_regressor
        fig = plot_residuals(model, X, y, backend="static", output_dir=str(tmp_path))
        assert len(fig.axes) == 2  # residuals vs predicted + histogram

    def test_interactive_has_two_traces(self, fitted_regressor, tmp_path):
        model, X, y = fitted_regressor
        fig = plot_residuals(model, X, y, backend="interactive", output_dir=str(tmp_path))
        assert len(fig.data) >= 2

    def test_classifier_raises(self, fitted_classifier, tmp_path):
        model, X, y = fitted_classifier
        with pytest.raises(ValueError):
            plot_residuals(model, X, y, output_dir=str(tmp_path))  # residuals need regression


class TestPlotActualVsPredicted:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_returns_figure_and_saves(self, fitted_regressor, tmp_path, backend):
        model, X, y = fitted_regressor
        fig = plot_actual_vs_predicted(model, X, y, backend=backend, output_dir=str(tmp_path))
        assert is_figure(fig, backend)
        assert os.path.exists(tmp_path / f"actual_vs_predicted.{EXT[backend]}")


class TestPlotConfusionMatrix:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_returns_figure_and_saves(self, conf_matrix, tmp_path, backend):
        fig = plot_confusion_matrix(conf_matrix, backend=backend, output_dir=str(tmp_path))
        assert is_figure(fig, backend)
        assert os.path.exists(tmp_path / f"confusion_matrix.{EXT[backend]}")

    def test_interactive_is_heatmap(self, conf_matrix, tmp_path):
        fig = plot_confusion_matrix(conf_matrix, backend="interactive", output_dir=str(tmp_path))
        assert fig.data[0].type == "heatmap"

    def test_custom_labels_accepted(self, conf_matrix, tmp_path):
        plot_confusion_matrix(conf_matrix, labels=["no", "yes"], output_dir=str(tmp_path))

    def test_wrong_label_count_raises(self, conf_matrix, tmp_path):
        with pytest.raises(ValueError):
            plot_confusion_matrix(conf_matrix, labels=["only_one"], output_dir=str(tmp_path))

    def test_non_square_raises(self, tmp_path):
        with pytest.raises(ValueError):
            plot_confusion_matrix([[1, 2, 3], [4, 5, 6]], output_dir=str(tmp_path))


class TestPlotFeatureImportance:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_returns_figure_and_saves(self, importance_df, tmp_path, backend):
        fig = plot_feature_importance(importance_df, backend=backend, output_dir=str(tmp_path))
        assert is_figure(fig, backend)
        assert os.path.exists(tmp_path / f"feature_importance.{EXT[backend]}")

    def test_top_n_limits_bars_static(self, importance_df, tmp_path):
        fig = plot_feature_importance(importance_df, top_n=3, backend="static",
                                      output_dir=str(tmp_path))
        assert len(fig.axes[0].patches) == 3

    def test_top_n_limits_bars_interactive(self, importance_df, tmp_path):
        fig = plot_feature_importance(importance_df, top_n=3, backend="interactive",
                                      output_dir=str(tmp_path))
        assert len(fig.data[0].y) == 3  # horizontal bars: y = feature names

    def test_none_input_raises(self, tmp_path):
        # evaluate() returns None for models without feature_importances_
        with pytest.raises(ValueError):
            plot_feature_importance(None, output_dir=str(tmp_path))

    def test_missing_columns_raises(self, tmp_path):
        import pandas as pd
        with pytest.raises(ValueError):
            plot_feature_importance(pd.DataFrame({"x": [1]}), output_dir=str(tmp_path))