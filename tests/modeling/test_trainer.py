from toolbox.modeling.trainer import train, _split, _fit, _get_feature_names
import pytest
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression

class TestSplit:
    def test_dataframe_unchanged(self, classification_df):
        original = classification_df.copy()
        _split(classification_df, "target", 0.2)
        pd.testing.assert_frame_equal(classification_df, original)

    def test_split_ratio(self, classification_df):
         X_train, X_test, y_train, y_test = _split(classification_df, "target", 0.2)
         assert len(X_train) == len(y_train) == 16
         assert len(y_test) == len(X_test) == 4

    def test_Xempty(self, classification_df):
        df = pd.DataFrame({"target": [0, 1, 0, 1, 0]})
        with pytest.raises(ValueError):
            X_train, X_test, y_train, y_test = _split(df, "target", 0.2)

    def test_targetmissing(self, classification_df):
        test_df = classification_df.drop(columns=["target"])
        with pytest.raises(ValueError):
            X_train, X_test, y_train, y_test = _split(test_df, "target", 0.2)

    def test_returns_four_objects(self, classification_df):
        result = _split(classification_df, "target", 0.2)
        assert len(result) == 4

    def test_target_not_in_X(self, classification_df):
        X_train, X_test, y_train, y_test = _split(classification_df, "target", 0.2)
        assert "target" not in X_train.columns
        assert "target" not in X_test.columns

    def test_nulls_raise(self, null_df):
        import numpy as np
        df = pd.DataFrame({
            "feature_a": [1, 2, np.nan, 4, 5],
            "target": [0, 1, 0, 1, 0]
        })
        with pytest.raises(ValueError):
            _split(df, "target", 0.2)

    def test_regression_split(self, regression_df):
        X_train, X_test, y_train, y_test = _split(regression_df, "target", 0.2)
        assert len(X_train) == 16
        assert len(X_test) == 4

class TestFit:
    def test_returns_fitted_model(self, classification_df):
        X = classification_df.drop(columns=["target"])
        y = classification_df["target"]
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        result = _fit(model, X, y)
        assert hasattr(result, "predict")

    def test_model_can_predict_after_fit(self, classification_df):
        X = classification_df.drop(columns=["target"])
        y = classification_df["target"]
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        fitted = _fit(model, X, y)
        predictions = fitted.predict(X)
        assert len(predictions) == len(y)

    def test_raises_on_nulls(self):
        import numpy as np
        X = pd.DataFrame({"a": [1, 2, np.nan], "b": [1, 2, 3]})
        y = pd.Series([0, 1, 0])
        with pytest.raises((ValueError, RuntimeError)):
            _fit(LogisticRegression(), X, y)

    def test_raises_on_mismatched_lengths(self):
        X = pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]})
        y = pd.Series([0, 1])
        with pytest.raises((ValueError, RuntimeError)):
            _fit(RandomForestClassifier(), X, y)

class TestGetFeatureNames:
    def test_return_list(self, regression_df):
        result = _get_feature_names(regression_df)
        assert isinstance(result, list)

    def test_correct_list_length(self, regression_df):
        result = _get_feature_names(regression_df)
        assert len(result) == 3

    def test_return_correct_columns(self, regression_df):
        result = _get_feature_names(regression_df)
        assert "feature_a" in result
        assert "feature_b" in result

class TestTrain:
    def test_return_dict(self, classification_df):
        result = train(classification_df, "target", RandomForestClassifier(n_estimators=10, random_state=42))
        assert isinstance(result, dict)

    def test_correct_keys(self, classification_df):
        result = train(classification_df, "target", RandomForestClassifier(n_estimators=10, random_state=42))
        assert "model" in result
        assert "metrics" in result
        assert "feature_names" in result
        assert "task" in result
        assert "X_test" in result
        assert "y_test" in result

    def test_classification_task(self, classification_df):
        result = train(classification_df, "target",
                      RandomForestClassifier(n_estimators=10, random_state=42))
        assert result["task"] == "classification"
        assert "accuracy" in result["metrics"]
        assert "f1" in result["metrics"]

    def test_regression_task(self, regression_df):
        result = train(regression_df, "target",
                      RandomForestRegressor(n_estimators=10, random_state=42))
        assert result["task"] == "regression"
        assert "r2" in result["metrics"]
        assert "rmse" in result["metrics"]

    def test_logs_to_experiment(self, classification_df, empty_experiment):
        train(classification_df, "target",
            RandomForestClassifier(n_estimators=10, random_state=42),
            experiment=empty_experiment)
        assert len(empty_experiment) == 1

    def test_missing_target(self, classification_df):
        test_df = classification_df.drop(columns=["target"])
        with pytest.raises(ValueError):
            result = train(test_df, "target", RandomForestClassifier(n_estimators=10, random_state=42))

    def test_auto_detects_classification(self, classification_df):
        result = train(classification_df, "target",
                      RandomForestClassifier(n_estimators=10, random_state=42),
                      task="auto")
        assert result["task"] == "classification"

    def test_auto_detects_regression(self, regression_df):
        result = train(regression_df, "target",
                      RandomForestRegressor(n_estimators=10, random_state=42),
                      task="auto")
        assert result["task"] == "regression"
