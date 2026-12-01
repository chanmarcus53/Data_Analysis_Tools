import os
import matplotlib.figure
import plotly.graph_objects as go
import pytest
from toolbox.visualization.plots import (
    plot_distribution, plot_correlation, plot_missing, plot_metric_comparison_chart
)

BACKENDS = ["static", "interactive"]
EXT = {"static": "png", "interactive": "html"}


def is_figure(fig, backend):
    cls = matplotlib.figure.Figure if backend == "static" else go.Figure
    return isinstance(fig, cls)


def bar_count(fig, backend):
    if backend == "static":
        return len(fig.axes[0].patches)
    return len(fig.data[0].x)


class TestPlotDistribution:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_returns_correct_figure_type(self, plot_df, tmp_path, backend):
        fig = plot_distribution(plot_df, "age", backend=backend, output_dir=str(tmp_path))
        assert is_figure(fig, backend)

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_autosaves_with_default_name(self, plot_df, tmp_path, backend):
        plot_distribution(plot_df, "age", backend=backend, output_dir=str(tmp_path))
        assert os.path.exists(tmp_path / f"distribution_age.{EXT[backend]}")

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_custom_filename(self, plot_df, tmp_path, backend):
        plot_distribution(plot_df, "age", backend=backend,
                          output_dir=str(tmp_path), filename="mine")
        assert os.path.exists(tmp_path / f"mine.{EXT[backend]}")

    def test_numeric_interactive_is_histogram(self, plot_df, tmp_path):
        fig = plot_distribution(plot_df, "age", backend="interactive", output_dir=str(tmp_path))
        assert fig.data[0].type == "histogram"

    def test_categorical_interactive_is_bar(self, plot_df, tmp_path):
        fig = plot_distribution(plot_df, "city", backend="interactive", output_dir=str(tmp_path))
        assert fig.data[0].type == "bar"

    def test_categorical_static_one_bar_per_category(self, plot_df, tmp_path):
        fig = plot_distribution(plot_df, "city", backend="static", output_dir=str(tmp_path))
        assert len(fig.axes[0].patches) == plot_df["city"].nunique()

    def test_numeric_static_draws_bars(self, plot_df, tmp_path):
        fig = plot_distribution(plot_df, "age", backend="static", output_dir=str(tmp_path))
        assert len(fig.axes[0].patches) > 0

    def test_handles_nulls(self, plot_df, tmp_path):
        plot_distribution(plot_df, "score", output_dir=str(tmp_path))  # has NaNs

    def test_missing_column_raises(self, plot_df, tmp_path):
        with pytest.raises(ValueError):
            plot_distribution(plot_df, "nope", output_dir=str(tmp_path))

    def test_unknown_backend_raises(self, plot_df, tmp_path):
        with pytest.raises(ValueError):
            plot_distribution(plot_df, "age", backend="hologram", output_dir=str(tmp_path))

    def test_does_not_modify_dataframe(self, plot_df, tmp_path):
        original = plot_df.copy()
        plot_distribution(plot_df, "age", output_dir=str(tmp_path))
        assert plot_df.equals(original)


class TestPlotCorrelation:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_returns_figure_and_saves(self, stats_result, tmp_path, backend):
        fig = plot_correlation(stats_result, backend=backend, output_dir=str(tmp_path))
        assert is_figure(fig, backend)
        assert os.path.exists(tmp_path / f"correlation_pearson.{EXT[backend]}")

    def test_method_in_filename(self, stats_result, tmp_path):
        plot_correlation(stats_result, method="spearman", output_dir=str(tmp_path))
        assert os.path.exists(tmp_path / "correlation_spearman.png")

    def test_interactive_is_heatmap(self, stats_result, tmp_path):
        fig = plot_correlation(stats_result, backend="interactive", output_dir=str(tmp_path))
        assert fig.data[0].type == "heatmap"

    def test_unknown_method_raises(self, stats_result, tmp_path):
        with pytest.raises(ValueError):
            plot_correlation(stats_result, method="nope", output_dir=str(tmp_path))


class TestPlotMissing:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_returns_figure_and_saves(self, plot_df, tmp_path, backend):
        fig = plot_missing(plot_df, backend=backend, output_dir=str(tmp_path))
        assert is_figure(fig, backend)
        assert os.path.exists(tmp_path / f"missing.{EXT[backend]}")

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_one_bar_per_column(self, plot_df, tmp_path, backend):
        fig = plot_missing(plot_df, backend=backend, output_dir=str(tmp_path))
        assert bar_count(fig, backend) == len(plot_df.columns)

    def test_no_nulls_still_works(self, plot_df, tmp_path):
        plot_missing(plot_df.dropna(), output_dir=str(tmp_path))


class TestPlotMetricComparisonChart:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_returns_figure_and_saves(self, metric_dict, tmp_path, backend):
        fig = plot_metric_comparison_chart(metric_dict, "F1 by model",
                                           backend=backend, output_dir=str(tmp_path))
        assert is_figure(fig, backend)
        assert os.path.exists(tmp_path / f"metric_comparison.{EXT[backend]}")

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_one_bar_per_model(self, metric_dict, tmp_path, backend):
        fig = plot_metric_comparison_chart(metric_dict, "F1", backend=backend,
                                           output_dir=str(tmp_path))
        assert bar_count(fig, backend) == len(metric_dict)

    def test_empty_dict_raises(self, tmp_path):
        with pytest.raises(ValueError):
            plot_metric_comparison_chart({}, "F1", output_dir=str(tmp_path))