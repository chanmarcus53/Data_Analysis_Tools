from toolbox.modeling.evaluator import evaluate, _classification_metrics, _regression_metrics, _confusion_matrix, _feature_importance
import pytest
import pandas as pd

class TestClassificationMetrics:
    def test_returns_dict(self, fitted_classifier):
        model, X, y = fitted_classifier
        test_dict = _classification_metrics(model, X, y)
        assert isinstance(test_dict, dict)

    def test_return_correct_metrics(self, fitted_classifier):
        model, X, y =  fitted_classifier
        test_dict = _classification_metrics(model, X, y)
        assert "accuracy" in test_dict
        assert "precision" in test_dict
        assert "recall" in test_dict
        assert "f1" in test_dict
        assert "roc_auc" in test_dict

    def test_all_values_floats(self, fitted_classifier):
        model, X, y = fitted_classifier
        result = _classification_metrics(model, X, y)
        assert all(isinstance(value, float) or value is None for key, value in result.items())

    def test_accuracy_value(self, fitted_classifier):
        model, X, y = fitted_classifier
        result = _classification_metrics(model, X, y)
        assert 0 <= result["accuracy"] <= 1

    def test_recall_value(self, fitted_classifier):
        model, X, y = fitted_classifier
        result = _classification_metrics(model, X, y)
        assert result["accuracy"] >= 0 and result["recall"] <= 1

    def test_f1_value(self, fitted_classifier):
        model, X, y = fitted_classifier
        result = _classification_metrics(model, X, y)
        assert result["accuracy"] >= 0 and result["f1"] <= 1

    def test_precision_value(self, fitted_classifier):
        model, X, y = fitted_classifier
        result = _classification_metrics(model, X, y)
        assert result["accuracy"] >= 0 and result["precision"] <= 1

    def test_roc_auc_value(self, fitted_classifier):
        model, X, y = fitted_classifier
        result = _classification_metrics(model, X, y)
        if result["roc_auc"] is not None:
            assert result["accuracy"] >= 0 and result["roc_auc"] <= 1


class TestRegressionMetrics:
    def test_returns_dict(self, fitted_regressor):
        model, X, y = fitted_regressor
        test_dict = _regression_metrics(model, X, y)
        assert isinstance(test_dict, dict)

    def test_all_values_are_numeric(self, fitted_regressor):
        model, X, y = fitted_regressor
        result = _regression_metrics(model, X, y)
        for key, value in result.items():
            assert isinstance(value, float)

    def test_return_correct_metrics(self, fitted_regressor):
        model, X, y = fitted_regressor
        result = _regression_metrics(model, X, y)
        assert "mse" in result
        assert "rmse" in result
        assert "mae" in result
        assert "r2" in result

    def test_rmse_mae_values(self, fitted_regressor):
        model , X, y = fitted_regressor
        result = _regression_metrics(model, X, y)
        assert result["rmse"] >= result["mae"]

    def test_r2_values(self, fitted_regressor):
        model, X, y = fitted_regressor
        result = _regression_metrics(model, X, y)
        assert result["r2"] >= -1 and result["r2"] <= 1


class TestConfusionMatrix:
    def test_return_list_of_lists(self, fitted_classifier):
        model, X, y = fitted_classifier
        test_list = _confusion_matrix(model, X, y)
        assert isinstance(test_list, list) and all(isinstance(item, list) for item in test_list)

    def test_shape_matches_unique_classes(self, fitted_classifier):
        model, X, y = fitted_classifier
        result = _confusion_matrix(model, X, y)
        n_classes = len(y.unique())
        assert len(result) == n_classes
        assert len(result[0]) == n_classes

    def test_values_non_negative(self, fitted_classifier):
        model, X, y = fitted_classifier
        result = _confusion_matrix(model, X, y)
        assert all(value >= 0 for row in result for value in row)


class TestFeatureImportance:
    def test_return_dataframe(self, fitted_classifier):
        model, X, y = fitted_classifier
        feature_names = list(X.columns)
        test_df = _feature_importance(model, feature_names)
        assert isinstance(test_df, pd.DataFrame)

    def test_model_not_supported(self, classification_df):
        from sklearn.linear_model import LogisticRegression
        X = classification_df.drop(columns=["target"])
        y = classification_df["target"]
        model = LogisticRegression()
        model.fit(X, y)
        result = _feature_importance(model, list(X.columns))
        assert result is None

    def test_feature_and_importance_columns(self, fitted_classifier):
        model, X, y = fitted_classifier
        feature_names = list(X.columns)
        test_df = _feature_importance(model, feature_names)
        assert "feature" in test_df.columns
        assert "importance" in test_df.columns

    def test_sorted_descending(self, fitted_classifier):
        model, X, y = fitted_classifier
        feature_names = list(X.columns)
        test_df = _feature_importance(model, feature_names)
        assert test_df["importance"].iloc[0] >= test_df["importance"].iloc[-1]

class TestEvaluate:
    def test_returns_dict(self, fitted_classifier):
        model, X, y = fitted_classifier
        test_dict = evaluate(model, X, y, "classification")
        assert isinstance(test_dict, dict)

    def test_classification_has_confusion_matrix(self, fitted_classifier):
        model, X, y = fitted_classifier
        test_dict = evaluate(model, X, y, "classification")
        assert "confusion_matrix" in test_dict

    def test_empty_X_test(self, fitted_classifier):
        model, X, y = fitted_classifier
        X = pd.DataFrame()
        with pytest.raises(ValueError):
            test_dict = evaluate(model, X, y, "classification")

    def test_unknown_task(self, fitted_classifier):
        model, X, y = fitted_classifier
        with pytest.raises(ValueError):
            test_dict = evaluate(model, X, y, "unknown_task")

    def test_regression_has_no_confusion_matrix(self, fitted_regressor):
        model, X, y = fitted_regressor
        result = evaluate(model, X, y, "regression")
        assert "confusion_matrix" not in result

    def test_regression_has_correct_metrics(self, fitted_regressor):
        model, X, y = fitted_regressor
        result = evaluate(model, X, y, "regression")
        assert "r2" in result
        assert "rmse" in result

    def test_has_feature_importance_key(self, fitted_classifier):
        model, X, y = fitted_classifier
        result = evaluate(model, X, y, "classification")
        assert "feature_importance" in result