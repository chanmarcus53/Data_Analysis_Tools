import pandas as pd
import pytest
from toolbox.cleaning.audit import AuditTrail
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

@pytest.fixture
def clean_df():
    """A simple well-formed DataFrame for happy path tests"""
    return pd.DataFrame({
        "id": [1, 2, 3],
        "name": ["Alice", "Bob", "Charlie"],
        "age": [25, 30, 35],
        "status": ["active", "inactive", "active"]
    })

@pytest.fixture
def null_df():
    return pd.DataFrame({
        "id": [1, 2, 3],
        "name": ["Alice", "Bob", None],
        "age": [25, None, 35],
        "status": ["active", "inactive", "active"]
    })

@pytest.fixture
def malformed_df():
    return pd.DataFrame({
        "id": [1, 2, 3],
        "name": ["Alice", "Bob", "Charlie"],
        "ag": [25, 30, 35],
        "stat": ["active", "inactive", "active"]
    })

@pytest.fixture
def sample_schema():
    """A schema to validate against clean_df"""
    return {
        "columns": ["id", "name", "age", "status"],
        "dtypes": {"id": "int64", "age": "int64"},
        "non_nullable": ["id"],
        "value_sets": {"status": ["active", "inactive"]}
    }

@pytest.fixture
def audit_trail():
    return AuditTrail()


@pytest.fixture
def classification_df():
    return pd.DataFrame({
        "feature_a": [2,7,3,8,0,2,5,7,7,4,1,8,3,9,2,6,4,8,3,7],
        "feature_b": [1,2,1,2,1,1,1,2,2,1,1,2,1,2,1,2,1,2,1,2],
        "target":    [0,1,0,1,0,0,0,1,1,0,0,1,0,1,0,1,0,1,0,1]
    })


@pytest.fixture
def regression_df():
    # target is roughly feature_a * 2 + feature_b
    return pd.DataFrame({
        "feature_a": [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
        "feature_b": [2,3,1,4,2,3,1,4,2,3,1,4,2,3,1,4,2,3,1,4],
        "target":    [4,7,7,12,12,15,15,20,20,23,23,28,28,31,31,36,36,39,39,44]
    })


@pytest.fixture
def fitted_classifier(classification_df):
    X = classification_df.drop(columns=["target"])
    y = classification_df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test


@pytest.fixture
def fitted_regressor(regression_df):
    X = regression_df.drop(columns=["target"])
    y = regression_df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test
