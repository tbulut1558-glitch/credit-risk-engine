"""
model.py
--------
Model training, prediction, evaluation, and persistence utilities for the
Corporate Credit Risk Decision Engine.

The underlying estimator is a scikit-learn GradientBoostingClassifier.
Instantiating and calling methods on third-party library objects (such as
this estimator) is not considered a violation of the "no classes" design
constraint, which applies to code authored in this project: every function
in this module is a pure, standalone function, and estimator objects are
treated purely as data passed between functions.
"""

from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

DEFAULT_MODEL_PARAMETERS: Dict[str, Any] = {
    "n_estimators": 250,
    "learning_rate": 0.05,
    "max_depth": 3,
    "subsample": 0.85,
    "random_state": 42,
}


def train_model(
    training_features: np.ndarray,
    training_targets: np.ndarray,
    model_parameters: Dict[str, Any] = None,
) -> GradientBoostingClassifier:
    """
    Train a gradient boosting classifier on the scaled training features.

    Args:
        training_features (np.ndarray): Scaled feature matrix for training.
        training_targets (np.ndarray): Binary default-flag labels.
        model_parameters (Dict[str, Any]): Hyperparameters to override the
            defaults defined in DEFAULT_MODEL_PARAMETERS.

    Returns:
        GradientBoostingClassifier: The fitted classifier.
    """
    resolved_parameters: Dict[str, Any] = {**DEFAULT_MODEL_PARAMETERS, **(model_parameters or {})}
    classifier: GradientBoostingClassifier = GradientBoostingClassifier(**resolved_parameters)
    classifier.fit(training_features, training_targets)
    return classifier


def predict_default_probability(classifier: GradientBoostingClassifier, features: np.ndarray) -> np.ndarray:
    """
    Predict the probability of default for one or more companies.

    Args:
        classifier (GradientBoostingClassifier): A fitted classifier.
        features (np.ndarray): Scaled feature matrix, one row per company.

    Returns:
        np.ndarray: Array of default probabilities in the range [0, 1].
    """
    probability_matrix: np.ndarray = classifier.predict_proba(features)
    return probability_matrix[:, 1]


def evaluate_model(
    classifier: GradientBoostingClassifier,
    test_features: np.ndarray,
    test_targets: np.ndarray,
    decision_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Evaluate a trained classifier on a held-out test set, computing the
    standard set of binary classification metrics used in credit risk
    model validation.

    Args:
        classifier (GradientBoostingClassifier): A fitted classifier.
        test_features (np.ndarray): Scaled feature matrix for the test set.
        test_targets (np.ndarray): True binary default-flag labels.
        decision_threshold (float): Probability threshold used to convert
            predicted probabilities into binary predictions.

    Returns:
        Dict[str, Any]: Dictionary containing accuracy, precision, recall,
            f1_score, roc_auc, and the confusion matrix as a nested list.
    """
    predicted_probabilities: np.ndarray = predict_default_probability(classifier, test_features)
    predicted_labels: np.ndarray = (predicted_probabilities >= decision_threshold).astype(int)

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(test_targets, predicted_labels)),
        "precision": float(precision_score(test_targets, predicted_labels, zero_division=0)),
        "recall": float(recall_score(test_targets, predicted_labels, zero_division=0)),
        "f1_score": float(f1_score(test_targets, predicted_labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_targets, predicted_probabilities)),
        "confusion_matrix": confusion_matrix(test_targets, predicted_labels).tolist(),
    }
    return metrics


def save_artifacts(
    classifier: GradientBoostingClassifier,
    scaler: StandardScaler,
    feature_columns: List[str],
    metadata: Dict[str, Any],
    artifact_path: str,
) -> None:
    """
    Serialize the trained classifier, fitted scaler, feature column order,
    and run metadata into a single joblib artifact file.

    Args:
        classifier (GradientBoostingClassifier): The fitted classifier.
        scaler (StandardScaler): The fitted feature scaler.
        feature_columns (List[str]): Ordered feature column names expected
            by the model at inference time.
        metadata (Dict[str, Any]): Free-form metadata (metrics, timestamps,
            thresholds, version info) to persist alongside the model.
        artifact_path (str): Destination filesystem path (e.g. "models/risk_model.pkl").

    Returns:
        None
    """
    artifact_bundle: Dict[str, Any] = {
        "classifier": classifier,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "metadata": metadata,
    }
    joblib.dump(artifact_bundle, artifact_path)


def load_artifacts(artifact_path: str) -> Dict[str, Any]:
    """
    Load a previously persisted model bundle from disk.

    Args:
        artifact_path (str): Filesystem path to the joblib artifact file.

    Returns:
        Dict[str, Any]: Dictionary with keys "classifier", "scaler",
            "feature_columns", and "metadata".
    """
    return joblib.load(artifact_path)


def get_feature_importances(classifier: GradientBoostingClassifier, feature_columns: List[str]) -> Dict[str, float]:
    """
    Extract global feature importances from the trained classifier.

    Args:
        classifier (GradientBoostingClassifier): A fitted classifier.
        feature_columns (List[str]): Feature names in the same order used
            during training.

    Returns:
        Dict[str, float]: Mapping of feature name to importance score,
            sorted in descending order of importance.
    """
    importance_pairs: List[tuple] = list(zip(feature_columns, classifier.feature_importances_.tolist()))
    importance_pairs.sort(key=lambda pair: pair[1], reverse=True)
    return dict(importance_pairs)
