import matplotlib
matplotlib.use("Agg")  # must come before pyplot is imported anywhere

import matplotlib.pyplot as plt
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")  # no leaked figures between tests


@pytest.fixture
def plot_df():
    return pd.DataFrame({
        "age": [25, 30, 35, 40, 45, 50, 55, 60],
        "salary": [30, 42, 55, 61, 70, 82, 90, 120],
        "city": ["A", "B", "A", "C", "B", "A", "C", "A"],
        "score": [1.0, None, 3.0, None, 5.0, 6.0, 7.0, 8.0],
    })


@pytest.fixture
def stats_result():
    # same shape summarise() produces: {method: {column: {row: value}}}
    corr = {"a": {"a": 1.0, "b": 0.5}, "b": {"a": 0.5, "b": 1.0}}
    return {"correlations": {"pearson": corr, "spearman": corr, "kendall": corr}}


@pytest.fixture
def metric_dict():
    return {"RandomForestClassifier_1": 0.91, "LogisticRegression_1": 0.84}


@pytest.fixture
def conf_matrix():
    return [[5, 1], [2, 7]]


@pytest.fixture
def importance_df():
    return pd.DataFrame({
        "feature": ["a", "b", "c", "d", "e"],
        "importance": [0.4, 0.25, 0.15, 0.12, 0.08],
    })