import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.validation import has_fit_parameter

HYPERPARAM_CANDIDATES: List[Dict[str, object]] = [
    {"hidden_layer_sizes": (64, 32, 16), "alpha": 1e-4, "learning_rate_init": 5e-4},
    {"hidden_layer_sizes": (128, 64), "alpha": 1e-4, "learning_rate_init": 7.5e-4},
    {"hidden_layer_sizes": (128, 64, 32), "alpha": 5e-5, "learning_rate_init": 7.5e-4},
]


def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
    df = pd.read_csv(csv_path)
    df = df.drop(columns=["customerID"], errors="ignore")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.dropna(inplace=True)
    return df


def build_preprocessor(df: pd.DataFrame) -> Tuple[Pipeline, list]:
    target_col = "Churn"
    feature_df = df.drop(columns=[target_col])
    categorical_cols = feature_df.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()

    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_transformer, categorical_cols),
            ("numeric", numeric_transformer, numeric_cols),
        ]
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor)])
    return pipeline, categorical_cols + numeric_cols


def build_classifier(random_state: int = 42, **overrides: object) -> MLPClassifier:
    params: Dict[str, object] = {
        "hidden_layer_sizes": (64, 32, 16),
        "activation": "relu",
        "solver": "adam",
        "alpha": 1e-4,
        "batch_size": 32,
        "learning_rate_init": 5e-4,
        "max_iter": 500,
        "early_stopping": True,
        "n_iter_no_change": 20,
        "validation_fraction": 0.2,
        "random_state": random_state,
        "verbose": False,
    }
    params.update(overrides)
    return MLPClassifier(**params)


def _compute_sample_weight(y: pd.Series) -> np.ndarray:
    classes = np.unique(y)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    class_weight_lookup = {cls: weight for cls, weight in zip(classes, class_weights)}
    return y.map(class_weight_lookup).to_numpy()


def _serialize_params(params: Dict[str, object]) -> Dict[str, object]:
    serialized = {}
    for key, value in params.items():
        if isinstance(value, tuple):
            serialized[key] = list(value)
        else:
            serialized[key] = value
    return serialized


def _fit_classifier(
    classifier: MLPClassifier, X: np.ndarray, y: pd.Series, sample_weight: np.ndarray | None
) -> MLPClassifier:
    if sample_weight is not None and has_fit_parameter(classifier, "sample_weight"):
        return classifier.fit(X, y, sample_weight=sample_weight)

    if sample_weight is not None and not getattr(
        classifier, "_warned_missing_sample_weight", False
    ):
        warnings.warn(
            "Sample weights computed but estimator lacks sample_weight support; training without weighting.",
            RuntimeWarning,
            stacklevel=2,
        )
        setattr(classifier, "_warned_missing_sample_weight", True)

    return classifier.fit(X, y)


def cross_validate_hyperparams(
    X: pd.DataFrame,
    y: pd.Series,
    preprocessor_template: Pipeline,
    random_state: int,
    n_splits: int = 5,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    best_params: Dict[str, object] = HYPERPARAM_CANDIDATES[0]
    best_score = -np.inf
    evaluation_details: List[Dict[str, object]] = []

    for candidate in HYPERPARAM_CANDIDATES:
        roc_scores: List[float] = []
        acc_scores: List[float] = []

        for train_idx, val_idx in skf.split(X, y):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            pipeline = clone(preprocessor_template)
            X_train_transformed = pipeline.fit_transform(X_train)
            X_val_transformed = pipeline.transform(X_val)

            if not isinstance(X_train_transformed, np.ndarray):
                X_train_transformed = X_train_transformed.toarray()
                X_val_transformed = X_val_transformed.toarray()

            sample_weight = _compute_sample_weight(y_train)
            classifier = build_classifier(random_state=random_state, **candidate)
            _fit_classifier(classifier, X_train_transformed, y_train, sample_weight)

            y_val_pred = classifier.predict(X_val_transformed)
            y_val_prob = classifier.predict_proba(X_val_transformed)[:, 1]

            acc_scores.append(accuracy_score(y_val, y_val_pred))
            roc_scores.append(roc_auc_score(y_val, y_val_prob))

        mean_acc = float(np.mean(acc_scores))
        mean_roc = float(np.mean(roc_scores))
        std_roc = float(np.std(roc_scores))
        evaluation_details.append(
            {
                "params": _serialize_params(candidate),
                "roc_auc_mean": mean_roc,
                "roc_auc_std": std_roc,
                "accuracy_mean": mean_acc,
            }
        )

        if mean_roc > best_score:
            best_score = mean_roc
            best_params = candidate

    return best_params, evaluation_details


def train(
    df: pd.DataFrame,
    model_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:
    target_col = "Churn"
    if target_col not in df.columns:
        raise ValueError("Dataset must contain a 'Churn' column")

    df[target_col] = df[target_col].map({"Yes": 1, "No": 0}).astype(int)
    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocessor_template, _ = build_preprocessor(df)
    best_classifier_params, cv_details = cross_validate_hyperparams(
        X, y, preprocessor_template, random_state
    )

    pipeline = clone(preprocessor_template)
    X_train_transformed = pipeline.fit_transform(X_train)
    X_test_transformed = pipeline.transform(X_test)

    if isinstance(X_train_transformed, np.ndarray) is False:
        X_train_transformed = X_train_transformed.toarray()
        X_test_transformed = X_test_transformed.toarray()

    sample_weight = _compute_sample_weight(y_train)
    classifier = build_classifier(random_state, **best_classifier_params)
    _fit_classifier(classifier, X_train_transformed, y_train, sample_weight)

    y_pred = classifier.predict(X_test_transformed)
    y_pred_prob = classifier.predict_proba(X_test_transformed)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_prob)
    report = classification_report(y_test, y_pred, output_dict=True)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "churn_mlp_model.joblib"
    preprocessor_path = model_dir / "churn_preprocessor.pkl"
    features_path = model_dir / "feature_columns.json"
    metrics_path = model_dir / "training_metrics.json"

    joblib.dump(classifier, model_path)
    joblib.dump(pipeline, preprocessor_path)
    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(feature_columns, f, indent=2)

    metrics = {
        "accuracy": float(accuracy),
        "roc_auc": float(roc_auc),
        "classification_report": report,
        "best_hyperparams": _serialize_params(best_classifier_params),
        "cross_validation": {
            "folds": 5,
            "details": cv_details,
        },
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Model saved to {model_path}")
    print(f"Preprocessor saved to {preprocessor_path}")
    print(f"Feature columns saved to {features_path}")
    print(f"Test Accuracy: {accuracy:.4f}\nROC-AUC: {roc_auc:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train churn ANN model")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("Data/WA_Fn-UseC_-Telco-Customer-Churn.csv"),
        help="Path to the churn CSV dataset",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models"),
        help="Directory where trained model artifacts will be stored",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_data(args.data_path)
    train(df, args.model_dir, args.test_size, args.random_state)


if __name__ == "__main__":
    main()
