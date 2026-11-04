from toolbox.modeling.experiment import Experiment
import pytest
import pandas as pd
import os

class TestInit:
    def test_name_set_correctly(self, tmp_path):
        exp = Experiment("Test_model", models_dir=str(tmp_path))
        assert exp.name == "Test_model"

    def test_run_empty(self, tmp_path):
        exp = Experiment("Test_model", models_dir=str(tmp_path))
        assert len(exp.runs) == 0

    def test_creates_models_directory(self, tmp_path):
        exp = Experiment("test_exp", models_dir=str(tmp_path))
        # check the directory was created on disk
        expected_path = os.path.join(str(tmp_path), "test_exp")
        assert os.path.exists(expected_path)

    def test_directory_is_empty_on_init(self, tmp_path):
        exp = Experiment("test_exp", models_dir=str(tmp_path))
        expected_path = os.path.join(str(tmp_path), "test_exp")
        assert len(os.listdir(expected_path)) == 0


class TestLogRun:
    def test_log_run(self, empty_experiment, fitted_classifier):
        model, X_test, y_test = fitted_classifier
        empty_experiment.log_run(
            model = model,
            params = model.get_params(),
            metrics = {"accuracy": 0.85, "f1": 0.83},
            feature_names = list(X_test.columns)
        )
        assert len(empty_experiment) == 1

    def test_log_runs_save_model_name(self,empty_experiment, fitted_classifier):
        model, _, _ = fitted_classifier
        empty_experiment.log_run(
            model=model,
            params=model.get_params(),
            metrics={"accuracy": 0.85}
        )
        assert empty_experiment.runs[0]["model_name"] == "RandomForestClassifier"

    def test_model_file_saved_to_disk(self, experiment_with_runs, tmp_path):
        # experiment_with_runs already has 2 runs logged
        # check files exist in the models directory
        model_files = os.listdir(experiment_with_runs.models_dir)
        assert len(model_files) == 2

    def test_model_file_is_pkl(self, experiment_with_runs):
        model_files = os.listdir(experiment_with_runs.models_dir)
        for f in model_files:
            assert f.endswith(".pkl")

    def test_second_run_gets_run_number_2(self, empty_experiment, fitted_classifier):
        model, X_test, _ = fitted_classifier
        empty_experiment.log_run(model=model, params=model.get_params(),
                                 metrics={"accuracy": 0.85})
        empty_experiment.log_run(model=model, params=model.get_params(),
                                 metrics={"accuracy": 0.90})
        assert empty_experiment.runs[1]["run_number"] == 2

    def test_run_has_correct_keys(self, empty_experiment, fitted_classifier):
        model, X_test, _ = fitted_classifier
        empty_experiment.log_run(model=model, params=model.get_params(),
                                 metrics={"accuracy": 0.85})
        run = empty_experiment.runs[0]
        assert "run_number" in run
        assert "timestamp" in run
        assert "model_name" in run
        assert "model_path" in run
        assert "params" in run
        assert "metrics" in run


class TestGetRuns:
    def test_get_runs_returns_dataframe(self, experiment_with_runs):
        result = experiment_with_runs.get_runs()
        assert isinstance(result, pd.DataFrame)

    def test_get_runs_has_correct_columns(self, experiment_with_runs):
        result = experiment_with_runs.get_runs()
        assert "run_number" in result.columns
        assert "model_name" in result.columns
        assert "timestamp" in result.columns
        assert "model_path" in result.columns

    def test_get_runs_no_features_or_confusion(self, experiment_with_runs):
        result = experiment_with_runs.get_runs()
        assert "feature_importance" not in result
        assert "confusion_matrix" not in result

    def test_rows_matches_runs(self, experiment_with_runs):
        result = experiment_with_runs.get_runs()
        assert len(experiment_with_runs.runs) == len(result)


class TestBestRun:
    def test_get_best_run(self, experiment_with_runs):
        best = experiment_with_runs.best_run(metric="accuracy")

        df = experiment_with_runs.get_runs()
        max_accuracy = df["accuracy"].max()

        assert best["metrics"]["accuracy"] == max_accuracy

    def test_ascending_returns_lowest(self, experiment_with_runs):
        best = experiment_with_runs.best_run(metric="f1", ascending=True)

        df = experiment_with_runs.get_runs()
        min_f1 = df["f1"].min()

        assert best["metrics"]["f1"] == min_f1

    def test_empty_experiment(self, empty_experiment):
        with pytest.raises(ValueError):
            empty_experiment.best_run(metric="f1")

    def test_unknown_metric(self, experiment_with_runs):
        with pytest.raises(ValueError):
            experiment_with_runs.best_run(metric="unknown_variable")

    def test_return_dict(self, experiment_with_runs):
        result = experiment_with_runs.best_run(metric="f1")
        assert isinstance(result, dict)

    def test_has_run_number(self, experiment_with_runs):
        best = experiment_with_runs.best_run(metric="f1")
        assert "run_number" in best

        
class TestSummary:
    def test_print_experiment_name(self, capsys, experiment_with_runs):
        experiment_with_runs.summary()
        captured = capsys.readouterr()
        assert "RandomForestClassifier" in captured.out
        assert "LogisticRegression" in captured.out

    def test_print_each_run(self, capsys, experiment_with_runs):
        experiment_with_runs.summary()
        captured = capsys.readouterr()
        assert "Total runs: 2" in captured.out

    def test_empty_experiment(self, capsys, empty_experiment):
        empty_experiment.summary()
        captured = capsys.readouterr()
        assert "No runs logged yet" in captured.out


class TestExport:
    def test_excel_file_exists(self, experiment_with_runs, tmp_path):
        path = str(tmp_path / "export.xlsx")
        experiment_with_runs.export(output="excel", path=path)
        assert os.path.exists(path)

    def test_html_file_exists(self, experiment_with_runs, tmp_path):
        path = str(tmp_path / "export.html")
        experiment_with_runs.export(output="html", path=path)
        assert os.path.exists(path)

    def test_unsupported_format(self, experiment_with_runs, tmp_path):
        path = str(tmp_path / "export.html")
        with pytest.raises(ValueError):
            experiment_with_runs.export(output="bowling", path=path)


class TestLoadModel:
    def test_return_fitted_model(self, experiment_with_runs):
        fitted_model = experiment_with_runs.load_model(1)
        assert hasattr(fitted_model, "predict")

    def test_loaded_model_can_predict(self, experiment_with_runs, classification_df):
        model = experiment_with_runs.load_model(1)
        X = classification_df.drop(columns=["target"])
        predictions = model.predict(X)
        assert len(predictions) == len(classification_df)

    def test_invalid_run_number_raises(self, experiment_with_runs):
        with pytest.raises(ValueError):
            experiment_with_runs.load_model(999)


class TestHelpers:
    def test_len_empty(self, empty_experiment):
        assert len(empty_experiment) == 0

    def test_len_after_runs(self, experiment_with_runs):
        assert len(experiment_with_runs) == 2

