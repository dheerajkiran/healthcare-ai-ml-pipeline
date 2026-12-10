"""Lecture 67: construct an independent preprocessing + Random Forest pipeline."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def get_input_feature_columns(config):
    return list(config["input_features"])


def get_preprocessor(config):
    numeric, categorical = config["numeric_features"], config["categorical_features"]
    if set(numeric) & set(categorical) or set(numeric + categorical) != set(config["input_features"]):
        raise ValueError("Numeric/categorical columns must partition the input features")
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]), list(numeric)),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), list(categorical)),
    ])


def build_model_pipeline(config):
    return Pipeline([("preprocessor", get_preprocessor(config)),
                     ("classifier", RandomForestClassifier(**config["params"]))])
