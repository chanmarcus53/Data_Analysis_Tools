import pytest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from toolbox.modeling.experiment import Experiment
import os


@pytest.fixture
def experiment_with_runs(classification_df, tmp_path):
    exp = Experiment("test_experiment", models_dir=str(tmp_path))
    X = classification_df.drop(columns=["target"])
    y = classification_df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # log two different models
    rf = RandomForestClassifier(n_estimators=10, random_state=42)
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)

    from sklearn.metrics import accuracy_score, f1_score
    exp.log_run(
        model=rf,
        params=rf.get_params(),
        metrics={
            "accuracy": round(accuracy_score(y_test, pred_rf), 4),
            "f1": round(f1_score(y_test, pred_rf, average="weighted"), 4)
        },
        feature_names=list(X.columns)
    )

    lr = LogisticRegression(random_state=42)
    lr.fit(X_train, y_train)
    pred_lr = lr.predict(X_test)
    exp.log_run(
        model=lr,
        params=lr.get_params(),
        metrics={
            "accuracy": round(accuracy_score(y_test, pred_lr), 4),
            "f1": round(f1_score(y_test, pred_lr, average="weighted"), 4)
        },
        feature_names=list(X.columns)
    )
    
    return exp


@pytest.fixture
def empty_experiment(tmp_path):
    return Experiment("empty_experiment", models_dir=str(tmp_path))