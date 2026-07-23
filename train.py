"""
train.py
--------
End-to-end training pipeline for the Corporate Credit Risk Decision Engine.

Running this script will:
    1. Generate a synthetic corporate financial dataset and save it to
       data/synthetic_corporate_data.csv
    2. Anonymize the synthetic company identifiers
    3. Compute the five core financial ratios and engineer the final
       feature set
    4. Split the data into training and test partitions
    5. Scale features and train a gradient boosting classifier
    6. Evaluate the model on the held-out test set
    7. Persist the trained model, scaler, and metadata to models/risk_model.pkl

Usage:
    python train.py
"""

import os
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src import model as model_module
from src import preprocessor as preprocessor_module
from src import security as security_module

DATA_DIRECTORY: str = "data"
MODELS_DIRECTORY: str = "models"
SYNTHETIC_DATA_PATH: str = os.path.join(DATA_DIRECTORY, "synthetic_corporate_data.csv")
MODEL_ARTIFACT_PATH: str = os.path.join(MODELS_DIRECTORY, "risk_model.pkl")
SALT_PATH: str = os.path.join(MODELS_DIRECTORY, "anonymization_salt.key")
NUMBER_OF_SYNTHETIC_COMPANIES: int = 5000
RANDOM_SEED: int = 42


def run_training_pipeline() -> None:
    """
    Execute the complete data generation, preprocessing, training, and
    persistence pipeline, printing progress and evaluation results to the
    console.

    Returns:
        None
    """
    pipeline_start_time: float = time.time()

    os.makedirs(DATA_DIRECTORY, exist_ok=True)
    os.makedirs(MODELS_DIRECTORY, exist_ok=True)

    print("=" * 70)
    print("Corporate Credit Risk Decision Engine - Training Pipeline")
    print("=" * 70)

    print(f"\n[1/6] Generating synthetic corporate dataset ({NUMBER_OF_SYNTHETIC_COMPANIES} companies)...")
    raw_dataset: pd.DataFrame = preprocessor_module.generate_synthetic_corporate_data(
        number_of_companies=NUMBER_OF_SYNTHETIC_COMPANIES,
        random_seed=RANDOM_SEED,
    )
    default_rate: float = float(raw_dataset["default_flag"].mean())
    print(f"       Dataset generated with shape {raw_dataset.shape}. Synthetic default rate: {default_rate * 100:.2f}%")

    print("\n[2/6] Anonymizing company identifiers for data privacy compliance...")
    anonymization_salt: str = security_module.load_or_create_salt(SALT_PATH)
    anonymized_dataset: pd.DataFrame = security_module.anonymize_company_column(
        raw_dataset, column_name="company_name", salt=anonymization_salt
    )
    identifiers_clean: bool = security_module.validate_no_raw_identifiers(
        anonymized_dataset, forbidden_columns=["company_name"]
    )
    print(f"       Anonymization complete. Raw identifiers removed: {identifiers_clean}")

    id_column: pd.Series = anonymized_dataset.pop("anonymized_company_id")
    anonymized_dataset.insert(0, "anonymized_company_id", id_column)
    anonymized_dataset.to_csv(SYNTHETIC_DATA_PATH, index=False)
    print(f"       Anonymized dataset saved to '{SYNTHETIC_DATA_PATH}'")

    print("\n[3/6] Cleaning data and engineering model-ready features...")
    cleaned_dataset: pd.DataFrame = preprocessor_module.handle_missing_values(anonymized_dataset)
    modeling_columns: List[str] = [
        column
        for column in cleaned_dataset.columns
        if column not in ["anonymized_company_id"]
    ]
    encoded_dataset, feature_columns = preprocessor_module.engineer_features(cleaned_dataset[modeling_columns])
    print(f"       Final feature count: {len(feature_columns)}")

    print("\n[4/6] Splitting data into training and test partitions...")
    train_frame, test_frame, train_target, test_target = preprocessor_module.split_data(
        encoded_dataset[feature_columns + ["default_flag"]],
        target_column="default_flag",
        test_size=0.2,
        random_seed=RANDOM_SEED,
    )
    print(f"       Training rows: {len(train_frame)} | Test rows: {len(test_frame)}")

    print("\n[5/6] Scaling features and training the gradient boosting classifier...")
    train_features_scaled, fitted_scaler = preprocessor_module.scale_features(train_frame, feature_columns)
    test_features_scaled, _ = preprocessor_module.scale_features(test_frame, feature_columns, fitted_scaler)

    trained_classifier = model_module.train_model(
        train_features_scaled, train_target.to_numpy()
    )
    print("       Model training complete.")

    evaluation_metrics: Dict[str, Any] = model_module.evaluate_model(
        trained_classifier, test_features_scaled, test_target.to_numpy()
    )
    print("\n[6/6] Evaluation results on held-out test set:")
    print(f"       Accuracy  : {evaluation_metrics['accuracy']:.4f}")
    print(f"       Precision : {evaluation_metrics['precision']:.4f}")
    print(f"       Recall    : {evaluation_metrics['recall']:.4f}")
    print(f"       F1 Score  : {evaluation_metrics['f1_score']:.4f}")
    print(f"       ROC AUC   : {evaluation_metrics['roc_auc']:.4f}")
    print(f"       Confusion Matrix: {evaluation_metrics['confusion_matrix']}")

    feature_importances: Dict[str, float] = model_module.get_feature_importances(trained_classifier, feature_columns)
    top_five_importances: Dict[str, float] = dict(list(feature_importances.items())[:5])
    print(f"\n       Top 5 most important features: {top_five_importances}")

    run_metadata: Dict[str, Any] = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "number_of_training_rows": int(len(train_frame)),
        "number_of_test_rows": int(len(test_frame)),
        "evaluation_metrics": evaluation_metrics,
        "feature_importances": feature_importances,
        "model_type": "GradientBoostingClassifier",
        "random_seed": RANDOM_SEED,
    }

    model_module.save_artifacts(
        classifier=trained_classifier,
        scaler=fitted_scaler,
        feature_columns=feature_columns,
        metadata=run_metadata,
        artifact_path=MODEL_ARTIFACT_PATH,
    )
    print(f"\nModel artifact saved to '{MODEL_ARTIFACT_PATH}'")

    elapsed_seconds: float = time.time() - pipeline_start_time
    print(f"\nTraining pipeline completed in {elapsed_seconds:.2f} seconds.")
    print("=" * 70)


if __name__ == "__main__":
    run_training_pipeline()
