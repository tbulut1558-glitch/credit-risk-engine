"""
explainability.py
------------------
SHAP-based explainability and human-readable decision recommendation
utilities for the Corporate Credit Risk Decision Engine.

Every prediction produced by the model is accompanied by a transparent,
auditable explanation of which financial factors drove the outcome, and a
plain-English decision recommendation, so that risk analysts can defend
their credit decisions to internal audit and regulators.
"""

from typing import Any, Dict, List, Tuple

import numpy as np
import shap
from sklearn.ensemble import GradientBoostingClassifier

APPROVE_THRESHOLD: float = 0.15
MANUAL_REVIEW_THRESHOLD: float = 0.40

RATIO_LABELS: Dict[str, str] = {
    "current_ratio": "Current Ratio",
    "debt_to_equity": "Debt-to-Equity Ratio",
    "ebitda_margin": "EBITDA Margin",
    "interest_coverage_ratio": "Interest Coverage Ratio",
    "free_cash_flow_ratio": "Free Cash Flow Ratio",
}


def build_shap_explainer(classifier: GradientBoostingClassifier) -> shap.TreeExplainer:
    """
    Build a SHAP TreeExplainer for a fitted tree-based classifier.

    Args:
        classifier (GradientBoostingClassifier): The fitted classifier to explain.

    Returns:
        shap.TreeExplainer: An explainer object bound to the classifier.
    """
    return shap.TreeExplainer(classifier)


def compute_shap_values(explainer: shap.TreeExplainer, features: np.ndarray) -> np.ndarray:
    """
    Compute SHAP values for one or more feature rows.

    Args:
        explainer (shap.TreeExplainer): A SHAP explainer built for the model.
        features (np.ndarray): Scaled feature matrix, one row per company.

    Returns:
        np.ndarray: SHAP values with the same shape as the input features,
            representing each feature's contribution to the predicted
            default probability (in log-odds space).
    """
    raw_shap_values: Any = explainer.shap_values(features)
    if isinstance(raw_shap_values, list):
        return np.array(raw_shap_values[1])
    return np.array(raw_shap_values)


def get_top_risk_drivers(
    shap_values_row: np.ndarray,
    feature_columns: List[str],
    raw_feature_values: Dict[str, float],
    top_n: int = 5,
) -> List[Tuple[str, float, float]]:
    """
    Identify the top N features driving a single company's default
    probability prediction, ranked by absolute SHAP impact.

    Args:
        shap_values_row (np.ndarray): SHAP values for a single company (1D array).
        feature_columns (List[str]): Feature names, in the same order as
            shap_values_row.
        raw_feature_values (Dict[str, float]): Mapping of feature name to its
            (unscaled, human-readable) raw value for display purposes.
        top_n (int): Number of top drivers to return.

    Returns:
        List[Tuple[str, float, float]]: List of (feature_name, shap_impact,
            raw_value) tuples, sorted by descending absolute impact.
    """
    impact_pairs: List[Tuple[str, float, float]] = [
        (
            feature_name,
            float(shap_values_row[index]),
            float(raw_feature_values.get(feature_name, np.nan)),
        )
        for index, feature_name in enumerate(feature_columns)
    ]
    impact_pairs.sort(key=lambda pair: abs(pair[1]), reverse=True)
    return impact_pairs[:top_n]


def generate_decision_recommendation(
    default_probability: float,
    approve_threshold: float = APPROVE_THRESHOLD,
    manual_review_threshold: float = MANUAL_REVIEW_THRESHOLD,
) -> str:
    """
    Translate a predicted default probability into a discrete credit
    decision recommendation using configurable risk-appetite thresholds.

    Args:
        default_probability (float): Model-predicted probability of default.
        approve_threshold (float): Probabilities below this are auto-approved.
        manual_review_threshold (float): Probabilities below this (but above
            approve_threshold) go to manual review; above it, reject.

    Returns:
        str: One of "Approve", "Manual Review", or "Reject".
    """
    if default_probability < approve_threshold:
        return "Approve"
    if default_probability < manual_review_threshold:
        return "Manual Review"
    return "Reject"


def _describe_driver_direction(feature_name: str, shap_impact: float, raw_value: float) -> str:
    """
    Produce a single human-readable sentence describing how one feature
    influenced the predicted default probability.

    Args:
        feature_name (str): Internal feature column name.
        shap_impact (float): SHAP contribution for this feature (log-odds).
        raw_value (float): The raw, human-readable value of the feature.

    Returns:
        str: A one-sentence explanation of the feature's directional impact.
    """
    display_name: str = RATIO_LABELS.get(feature_name, feature_name.replace("_", " ").title())
    direction: str = "increases" if shap_impact > 0 else "decreases"
    formatted_value: str = f"{raw_value:.2f}" if not np.isnan(raw_value) else "N/A"
    return f"{display_name} of {formatted_value} {direction} the estimated default risk."


def generate_explanation_text(
    top_drivers: List[Tuple[str, float, float]],
    default_probability: float,
    decision: str,
) -> str:
    """
    Compose a full, plain-English explanation paragraph combining the
    predicted probability, the recommended decision, and the top
    contributing risk drivers.

    Args:
        top_drivers (List[Tuple[str, float, float]]): Output of
            get_top_risk_drivers for a single company.
        default_probability (float): Model-predicted probability of default.
        decision (str): Output of generate_decision_recommendation.

    Returns:
        str: A multi-sentence, analyst-readable explanation.
    """
    driver_sentences: List[str] = [
        _describe_driver_direction(feature_name, shap_impact, raw_value)
        for feature_name, shap_impact, raw_value in top_drivers
    ]
    header: str = (
        f"The model estimates a default probability of {default_probability * 100:.1f}%, "
        f"resulting in a recommended decision of \"{decision}\". "
        f"The following factors were the strongest drivers of this assessment:"
    )
    return header + " " + " ".join(driver_sentences)
