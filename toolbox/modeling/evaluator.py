from toolbox.logger import get_logger
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score # for classification
from sklearn.metrics import mean_squared_error, root_mean_squared_error, mean_absolute_error, r2_score # for regression
from sklearn.metrics import confusion_matrix

logger = get_logger(__name__)

def evaluate(model, X_test, y_test, task):
    """
    Entry point — returns full metrics dict.
    
    Input
    model - sklearn model
    X_test - dataframe without target column
    y_test - target column from dataframe
    task: "classification" or "regression"
    
    example:
        evaluate(model, X_test, y_test, task="classification")
        evaluate(model, X_test, y_test, task="regression")
    """
    if X_test.empty:
        raise ValueError("X_test is empty unable to continue evaluation")
    elif y_test.empty:
        raise ValueError("y_test is empty unable to continue evaluation")

    if task == 'classification':
        metrics = _classification_metrics(model, X_test, y_test)
        metrics["confusion_matrix"] = _confusion_matrix(model, X_test, y_test)
    elif task == 'regression':
        metrics = _regression_metrics(model, X_test, y_test)
    else:
        logger.error(f"Unknown task: '{task}'. Choose from: classification, regression")
        raise ValueError

    # Getting feature names for ranking feature importances
    feature_names = X_test.columns.tolist()
    # collecting importances and sorting
    metrics["feature_importance"] = _feature_importance(model, feature_names)

    logger.info(f"Evaluation complete for {task} task")
    return metrics


def _classification_metrics(model, X_test, y_test):
    """
    Returns metrics for classification:
    accuracy, precision, recall, f1, roc_auc
    Use weighted averaging for precision, recall and f1.
    
    Input
    model - sklearn model
    X_test - dataframe without target column
    y_test - target column from dataframe
    """
    logger.debug("Computing classification metrics")
    pred = model.predict(X_test)

    try:
        auc_score = roc_auc_score(y_test, model.predict_proba(X_test),
                                   multi_class="ovr", average="weighted")
    except AttributeError:
        logger.warning("Model doesn't support predict_proba — skipping roc_auc")
        auc_score = None
    except ValueError as e:
        logger.warning(f"roc_auc_score failed: {e}")
        auc_score = None

    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred, average="weighted"), 4),
        "recall": round(recall_score(y_test, pred, average="weighted"), 4),
        "f1": round(f1_score(y_test, pred, average="weighted"), 4),
        "roc_auc": round(auc_score, 4) if auc_score is not None else None
    }


def _regression_metrics(model, X_test, y_test):
    """
    Returns metrics for regression:
    mse, rmse, mae, r2
    
    Input
    model - sklearn model
    X_test - dataframe without target column
    y_test - target column from dataframe
    """
    logger.debug("Computing regression metrics")
    pred = model.predict(X_test)

    return {
        "mse": round(mean_squared_error(y_test, pred), 4),
        "rmse": round(root_mean_squared_error(y_test, pred), 4),
        "mae": round(mean_absolute_error(y_test, pred), 4),
        "r2": round(r2_score(y_test, pred), 4)
    }


def _confusion_matrix(model, X_test, y_test):
    """
    Returns confusion matrix as a list of lists.
    hint: look into sklearn.metrics.confusion_matrix

    Input
    model - sklearn model
    X_test - dataframe without target column
    y_test - target column from dataframe
    """
    pred = model.predict(X_test)

    confusion = confusion_matrix(y_true=y_test,y_pred=pred)
    return confusion.tolist()


def _feature_importance(model, feature_names):
    """
    Extracts feature importance if model supports it.
    Returns a sorted dict of feature: importance
    
    Input
    model - sklearn model
    X_test - dataframe without target column
    y_test - target column from dataframe
    """
    # check if the model we are using supports feature_importances_
    if not hasattr(model, "feature_importances_"):
        logger.warning(f"{model.__class__.__name__} does not support feature_importances_")
        return None

    # extract importances from the model
    importances = model.feature_importances_

    # matching model name and importances
    return_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False).reset_index(drop=True)

    return return_df