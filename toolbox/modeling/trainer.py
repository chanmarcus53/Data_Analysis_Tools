from toolbox.logger import get_logger
from toolbox.modeling.evaluator import evaluate
from sklearn.model_selection import train_test_split
from toolbox.feature_engineering.importance import _detect_task
import pandas as pd

logger = get_logger(__name__)

def train(df, target, model, task="auto", test_size=0.2, experiment=None, **kwargs):
    """
    Unified entry point — works with any sklearn compatible model.
    
    Input
    df - Pandas Dataframe
    target - target column for modeling
    model - sklearn model
    task - "auto", "classification" or "regression"
             auto detects based on target column
    test_size - percentage of set aside data for accuracy testing
    experiment - optional Experiment object to log this run to

    example:
        from sklearn.ensemble import RandomForestClassifier
        train(df, target="status", model=RandomForestClassifier())
        train(df, target="price", model=LinearRegression(), experiment=exp)
    """
    # if the target doesn't exist raise a error
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in DataFrame")

    # task is not detected use _detect task from feature engineering module, (regression or classification)
    if task == "auto":
        task = _detect_task(df[target])
        logger.info(f"Auto detected task: {task}")

    logger.info(f"Training{model.__class__.__name__} on '{target}'")

    # splitting and fitting the data
    X_train, X_test, y_train, y_test = _split(df, target, test_size)
    model = _fit(model, X_train, y_train)
    metrics = evaluate(model, X_test, y_test, task)
    feature_names = _get_feature_names(X_train)

    logger.info(f"Training complete - {model.__class__.__name__}")

    # save the model as an experiment
    if experiment is not None:
        experiment.log_run(
            model=model,
            params=model.get_params(),
            metrics=metrics,
            feature_names=feature_names
        )

    # return everything required to test and evaulate the model for review
    return {
        "model": model,
        "metrics": metrics,
        "feature_names": feature_names,
        "task": task,
        "X_test": X_test,
        "y_test": y_test
    }


def _split(df, target, test_size, random_state=42):
    """
    Splits DataFrame into train and test sets.
    Returns X_train, X_test, y_train, y_test

    Input
    df - Pandas Dataframe
    target - target column for modeling
    test_size - percentage of set aside data for accuracy testing
    random_state - (optional) key for random number generator
    """
    # Create a copy of the dataframe to work on
    copy_df = df.copy()
    # Remove the categoricial and object columns from the dataframe
    filtered_df = copy_df.select_dtypes(include='number')

    # checking target column still exists after filering
    if target not in filtered_df.columns:
        logger.error(f"Target '{target}' not numeric - encode it before training")
        raise ValueError(f"Target '{target}' must be numeric. Encode it first.")

    # setting X and y
    y = filtered_df[target]
    X = filtered_df.drop(target, axis=1)

    # checking is X is appropriate dataframe
    if X.empty:
        raise ValueError("No numeric found after filtering")

    # calling .any().any() == if any nulls exist outputs bool
    if X.isnull().any().any():
        raise ValueError("Features contain null values - impute them before training")

    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y)
    except:
        # stratify fails on regressiong targets - fall back case without stratify
        logger.warning("Stratified split failed - falling back to random split")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size)

    logger.debug(f"Split: {len(X_train)} train, {len(X_test)} test rows")
    return X_train, X_test, y_train, y_test


def _fit(model, X_train, y_train):
    """
    Fits the model and returns it.
    Should catch and re-raise with a clear error message if fit fails.

    Input
    model - sklearn model
    X_train - train section of the X data
    y_train - train section fo the target column
    """
    try:
        logger.debug(f"Fitting {model.__class__.__name__}")
        model.fit(X_train, y_train)
        logger.debug("Model training complete")
        return model
    except ValueError as e:
        raise ValueError(f"Model fitting failed check for nulls or wrong dtypes: {e}")
    except Exception as e:
        raise RuntimeError(f"Unexpected error during model fitting: {e}")


def _get_feature_names(X):
    """
    Returns column names as a list.

    Input
    X - typicially non target data
        - any dataframe will work
    """
    return X.columns.tolist()

