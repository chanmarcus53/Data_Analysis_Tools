from toolbox.modeling.m_comparison import compare_runs, plot_metric_comparison, compare_models
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
import pytest
import pandas as pd
import re
 

class TestCompareRuns:
    def test_return_dataframe(self, experiment_with_runs):
        result = compare_runs(experiment_with_runs, "f1")
        assert isinstance(result, pd.DataFrame)

    def test_dataframe_sorted_correctly_descending(self, experiment_with_runs):
        result = compare_runs(experiment_with_runs, "f1")
        assert result["f1"].iloc[0] >= result["f1"].iloc[-1]

    def test_dataframe_sorted_correctly_ascending(self, experiment_with_runs):
        result = compare_runs(experiment_with_runs, "f1", ascending=True)
        assert result["f1"].iloc[0] <= result["f1"].iloc[-1]

    def test_empty_experiment_error(self, empty_experiment):
        with pytest.raises(ValueError):
            result = compare_runs(empty_experiment, "f1")

    def test_unknown_metric(self, experiment_with_runs):
        with pytest.raises(ValueError):
            result = compare_runs(experiment_with_runs, "unknown_metric")

    def test_number_of_rows_matches_runs(self, experiment_with_runs):
        result = compare_runs(experiment_with_runs, "f1")
        assert len(result) == len(experiment_with_runs.runs)


class TestPlotMetricComparison:
    def test_returns_dict(self, experiment_with_runs):
        test_dict = plot_metric_comparison(experiment_with_runs, "f1")
        assert isinstance(test_dict, dict)

    def test_model_names_with_counters(self, experiment_with_runs):
        result = plot_metric_comparison(experiment_with_runs, "f1")
        assert all(re.match(r"^\w+_\d+$", key) for key in result.keys())

    def test_numeric_metric_value_scores(self, experiment_with_runs):
        result = plot_metric_comparison(experiment_with_runs, "f1")
        assert all(isinstance(v, (float, int)) for v in result.values())

    def test_dict_length_matches_runs(self, experiment_with_runs):
        result = plot_metric_comparison(experiment_with_runs, "f1")
        assert len(result) == len(experiment_with_runs.runs)

    def test_unknown_metric(self, experiment_with_runs):
        with pytest.raises(ValueError):
            result = plot_metric_comparison(experiment_with_runs, "unknown_metric")

    def test_empty_experiment(self, empty_experiment):
        with pytest.raises(ValueError):
                    result = plot_metric_comparison(empty_experiment, "f1")

    def test_none_experiment(self):
        with pytest.raises(ValueError):
            result = plot_metric_comparison(None, "f1")


class TestCompareModels:
    def test_returns_tuple_of_length_2(self, classification_df, empty_experiment):
        result = compare_models(
            classification_df, "target",
            [RandomForestClassifier(n_estimators=10, random_state=42),
             LogisticRegression()],
            experiment=empty_experiment)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_first_element_is_dataframe(self, classification_df, empty_experiment):
        comparison_df, _ = compare_models(
            classification_df, "target",
            [RandomForestClassifier(n_estimators=10, random_state=42),
             LogisticRegression()],
            experiment=empty_experiment)
        assert isinstance(comparison_df, pd.DataFrame)
        assert len(comparison_df) == 2

    def test_second_element_is_fitted_model(self, classification_df, empty_experiment):
        _, best_model = compare_models(
            classification_df, "target",
            [RandomForestClassifier(n_estimators=10, random_state=42),
             LogisticRegression()],
            experiment=empty_experiment)
        assert hasattr(best_model, "predict")

    def test_dataframe_sorted_by_f1_descending(self, classification_df, empty_experiment):
        comparison_df, _ = compare_models(
            classification_df, "target",
            [RandomForestClassifier(n_estimators=10, random_state=42),
             LogisticRegression()],
            experiment=empty_experiment)
        assert comparison_df["f1"].iloc[0] >= comparison_df["f1"].iloc[-1]

    def test_best_model_matches_top_row(self, classification_df, empty_experiment):
        comparison_df, best_model = compare_models(
            classification_df, "target",
            [RandomForestClassifier(n_estimators=10, random_state=42),
             LogisticRegression()],
            experiment=empty_experiment)
        assert best_model.__class__.__name__ == comparison_df["model_name"].iloc[0]

    def test_regression(self, regression_df, empty_experiment):
        comparison_df, best_model = compare_models(
            regression_df, "target",
            [RandomForestRegressor(n_estimators=10, random_state=42),
             LinearRegression()],
            experiment=empty_experiment)
        assert "r2" in comparison_df.columns
        assert comparison_df["r2"].iloc[0] >= comparison_df["r2"].iloc[-1]

    def test_duplicate_model_types(self, classification_df, empty_experiment):
        comparison_df, _ = compare_models(
            classification_df, "target",
            [RandomForestClassifier(n_estimators=10, random_state=1),
             RandomForestClassifier(n_estimators=10, random_state=2)],
            experiment=empty_experiment)
        assert len(comparison_df) == 2

    def test_empty_models_raises(self, classification_df, empty_experiment):
        with pytest.raises(ValueError):
            compare_models(classification_df, "target", [],
                           experiment=empty_experiment)

    def test_creates_experiment_if_none(self, classification_df, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)  # default models/ folder is created here instead
        comparison_df, _ = compare_models(
            classification_df, "target",
            [LogisticRegression()])
        assert len(comparison_df) == 1
        assert (tmp_path / "models").exists()