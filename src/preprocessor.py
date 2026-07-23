"""
preprocessor.py
----------------
Synthetic data generation, financial ratio computation, and feature
engineering utilities for the Corporate Credit Risk Decision Engine.

All functions are pure and stateless: given the same inputs, they always
produce the same outputs (with the exception of the random data generator,
which accepts an explicit random seed for reproducibility).
"""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RATIO_COLUMNS: List[str] = [
    "current_ratio",
    "debt_to_equity",
    "ebitda_margin",
    "interest_coverage_ratio",
    "free_cash_flow_ratio",
]

CATEGORICAL_COLUMNS: List[str] = ["sector", "country"]

NUMERIC_RAW_COLUMNS: List[str] = [
    "years_in_business",
    "number_of_employees",
]

SECTORS: List[str] = [
    "Manufacturing",
    "Retail",
    "Technology",
    "Healthcare",
    "Energy",
    "Construction",
    "Logistics",
    "Agriculture",
]

COUNTRIES: List[str] = [
    "France",
    "Germany",
    "United States",
    "United Kingdom",
    "Turkey",
    "Netherlands",
    "Spain",
    "Italy",
]

_NAME_PREFIXES: List[str] = [
    "North", "South", "East", "West", "Global", "United", "Prime", "Apex",
    "Summit", "Vertex", "Atlas", "Pioneer", "Sterling", "Meridian", "Horizon",
    "Union", "Continental", "Metro", "National", "Central",
]

_NAME_CORES: List[str] = [
    "Steel", "Retail", "Data", "Health", "Power", "Build", "Freight", "Grain",
    "Motors", "Textiles", "Foods", "Chemicals", "Logistics", "Systems",
    "Materials", "Energy", "Networks", "Industries", "Ventures", "Traders",
]

_NAME_SUFFIXES: List[str] = ["Corp", "Group", "Holdings", "Inc", "Ltd", "SA", "GmbH", "Partners"]


def generate_synthetic_corporate_data(
    number_of_companies: int = 5000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a synthetic dataset of corporate financial statements and a
    resulting binary default flag, for demonstration and model training
    purposes only (no real company data is used).

    Args:
        number_of_companies (int): Number of synthetic companies to generate.
        random_seed (int): Seed controlling reproducibility of the random draws.

    Returns:
        pd.DataFrame: A dataframe with one row per synthetic company, raw
            financial statement fields, and a "default_flag" target column.
    """
    rng: np.random.Generator = np.random.default_rng(random_seed)

    company_names: List[str] = [
        f"{rng.choice(_NAME_PREFIXES)} {rng.choice(_NAME_CORES)} {rng.choice(_NAME_SUFFIXES)} {index:05d}"
        for index in range(number_of_companies)
    ]
    sectors: np.ndarray = rng.choice(SECTORS, size=number_of_companies)
    countries: np.ndarray = rng.choice(COUNTRIES, size=number_of_companies)

    years_in_business: np.ndarray = rng.integers(1, 60, size=number_of_companies)
    number_of_employees: np.ndarray = rng.integers(5, 20000, size=number_of_companies)

    revenue: np.ndarray = rng.lognormal(mean=13.5, sigma=1.3, size=number_of_companies)
    ebitda_margin_draw: np.ndarray = np.clip(rng.normal(0.14, 0.10, size=number_of_companies), -0.30, 0.55)
    ebitda: np.ndarray = revenue * ebitda_margin_draw
    depreciation_amortization: np.ndarray = revenue * np.clip(
        rng.normal(0.04, 0.02, size=number_of_companies), 0.0, 0.15
    )
    ebit: np.ndarray = ebitda - depreciation_amortization

    current_assets: np.ndarray = revenue * np.clip(rng.normal(0.45, 0.20, size=number_of_companies), 0.05, 1.5)
    current_liabilities: np.ndarray = revenue * np.clip(rng.normal(0.35, 0.20, size=number_of_companies), 0.05, 1.5)

    total_equity: np.ndarray = revenue * np.clip(rng.normal(0.55, 0.35, size=number_of_companies), 0.05, 2.5)
    total_debt: np.ndarray = revenue * np.clip(rng.normal(0.50, 0.35, size=number_of_companies), 0.01, 2.5)

    interest_expense: np.ndarray = total_debt * np.clip(rng.normal(0.06, 0.02, size=number_of_companies), 0.005, 0.20)
    free_cash_flow: np.ndarray = ebitda - (revenue * np.clip(rng.normal(0.08, 0.05, size=number_of_companies), 0.0, 0.30))

    raw_frame: pd.DataFrame = pd.DataFrame(
        {
            "company_name": company_names,
            "sector": sectors,
            "country": countries,
            "years_in_business": years_in_business,
            "number_of_employees": number_of_employees,
            "revenue": revenue,
            "ebitda": ebitda,
            "ebit": ebit,
            "current_assets": current_assets,
            "current_liabilities": current_liabilities,
            "total_equity": total_equity,
            "total_debt": total_debt,
            "interest_expense": interest_expense,
            "free_cash_flow": free_cash_flow,
        }
    )

    ratio_frame: pd.DataFrame = compute_financial_ratios(raw_frame)

    default_flag: np.ndarray = _simulate_default_labels(ratio_frame, rng)
    ratio_frame["default_flag"] = default_flag

    return ratio_frame


def _signed_log1p(values: np.ndarray) -> np.ndarray:
    """
    Apply a sign-preserving log1p transform, safe for negative inputs
    (unlike a plain np.log1p, which is undefined for values below -1).

    Args:
        values (np.ndarray): Input array, potentially containing negative values.

    Returns:
        np.ndarray: Transformed array of the same shape, where each element
            is sign(x) * log1p(|x|).
    """
    return np.sign(values) * np.log1p(np.abs(values))


def _simulate_default_labels(dataframe: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate a binary default flag using a logistic function of the
    financial ratios plus random noise, so that the resulting synthetic
    dataset contains a learnable, economically sensible signal.

    Args:
        dataframe (pd.DataFrame): Dataframe already containing ratio columns.
        rng (np.random.Generator): Random generator for reproducible noise.

    Returns:
        np.ndarray: An array of 0/1 default flags.
    """
    linear_score: np.ndarray = (
        -1.10
        - 0.85 * (dataframe["current_ratio"] - 1.5)
        + 1.30 * (dataframe["debt_to_equity"] - 1.0)
        - 4.50 * dataframe["ebitda_margin"]
        - 0.12 * _signed_log1p(np.clip(dataframe["interest_coverage_ratio"], -50, 500))
        - 1.20 * (dataframe["free_cash_flow_ratio"])
        + rng.normal(0, 0.65, size=len(dataframe))
    )
    default_probability: np.ndarray = 1.0 / (1.0 + np.exp(-linear_score))
    default_flag: np.ndarray = (rng.random(len(dataframe)) < default_probability).astype(int)
    return default_flag


def compute_financial_ratios(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the five core corporate credit risk ratios from raw financial
    statement fields, guarding against division-by-zero edge cases.

    Args:
        dataframe (pd.DataFrame): Dataframe with raw financial statement
            columns (revenue, ebitda, ebit, current_assets,
            current_liabilities, total_equity, total_debt,
            interest_expense, free_cash_flow).

    Returns:
        pd.DataFrame: A copy of the input dataframe with five additional
            ratio columns: current_ratio, debt_to_equity, ebitda_margin,
            interest_coverage_ratio, and free_cash_flow_ratio.
    """
    ratio_frame: pd.DataFrame = dataframe.copy()

    ratio_frame["current_ratio"] = ratio_frame["current_assets"] / ratio_frame["current_liabilities"].replace(0, np.nan)
    ratio_frame["debt_to_equity"] = ratio_frame["total_debt"] / ratio_frame["total_equity"].replace(0, np.nan)
    ratio_frame["ebitda_margin"] = ratio_frame["ebitda"] / ratio_frame["revenue"].replace(0, np.nan)
    ratio_frame["interest_coverage_ratio"] = ratio_frame["ebit"] / ratio_frame["interest_expense"].replace(0, np.nan)
    ratio_frame["free_cash_flow_ratio"] = ratio_frame["free_cash_flow"] / ratio_frame["total_debt"].replace(0, np.nan)

    ratio_frame[RATIO_COLUMNS] = ratio_frame[RATIO_COLUMNS].replace([np.inf, -np.inf], np.nan)
    ratio_frame[RATIO_COLUMNS] = ratio_frame[RATIO_COLUMNS].fillna(ratio_frame[RATIO_COLUMNS].median())

    return ratio_frame


def handle_missing_values(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing numeric values with the column median and missing
    categorical values with the string "Unknown".

    Args:
        dataframe (pd.DataFrame): Dataframe that may contain missing values.

    Returns:
        pd.DataFrame: A cleaned copy of the dataframe with no missing values
            in the numeric or categorical columns used by the model.
    """
    cleaned_frame: pd.DataFrame = dataframe.copy()

    numeric_columns: List[str] = cleaned_frame.select_dtypes(include=[np.number]).columns.tolist()
    for numeric_column in numeric_columns:
        if cleaned_frame[numeric_column].isna().any():
            cleaned_frame[numeric_column] = cleaned_frame[numeric_column].fillna(
                cleaned_frame[numeric_column].median()
            )

    for categorical_column in CATEGORICAL_COLUMNS:
        if categorical_column in cleaned_frame.columns:
            cleaned_frame[categorical_column] = cleaned_frame[categorical_column].fillna("Unknown")

    return cleaned_frame


def engineer_features(dataframe: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build the final model-ready feature matrix by one-hot encoding
    categorical columns and assembling the full list of numeric and
    ratio features.

    Args:
        dataframe (pd.DataFrame): Cleaned dataframe containing raw numeric
            fields, ratio columns, and categorical columns.

    Returns:
        Tuple[pd.DataFrame, List[str]]: A tuple of (feature_dataframe,
            ordered_feature_column_names) ready to be fed into scaling
            and model training.
    """
    encoded_frame: pd.DataFrame = pd.get_dummies(
        dataframe, columns=[col for col in CATEGORICAL_COLUMNS if col in dataframe.columns], prefix=CATEGORICAL_COLUMNS
    )

    categorical_dummy_columns: List[str] = [
        column
        for column in encoded_frame.columns
        if any(column.startswith(f"{prefix}_") for prefix in CATEGORICAL_COLUMNS)
    ]

    feature_columns: List[str] = NUMERIC_RAW_COLUMNS + RATIO_COLUMNS + sorted(categorical_dummy_columns)
    feature_columns = [column for column in feature_columns if column in encoded_frame.columns]

    return encoded_frame, feature_columns


def scale_features(
    feature_dataframe: pd.DataFrame,
    feature_columns: List[str],
    fitted_scaler: StandardScaler = None,
) -> Tuple[np.ndarray, StandardScaler]:
    """
    Standardize features to zero mean and unit variance. If a previously
    fitted scaler is supplied, it is reused (transform-only) so that
    inference-time scaling is consistent with training-time scaling.

    Args:
        feature_dataframe (pd.DataFrame): Dataframe containing the columns
            listed in feature_columns.
        feature_columns (List[str]): Ordered list of columns to scale.
        fitted_scaler (StandardScaler): An already-fitted scaler to reuse.
            If None, a new scaler is fitted on the provided data.

    Returns:
        Tuple[np.ndarray, StandardScaler]: The scaled feature matrix and
            the scaler used (newly fitted or reused).
    """
    feature_matrix: np.ndarray = feature_dataframe[feature_columns].to_numpy(dtype=float)

    if fitted_scaler is None:
        scaler: StandardScaler = StandardScaler()
        scaled_matrix: np.ndarray = scaler.fit_transform(feature_matrix)
        return scaled_matrix, scaler

    scaled_matrix = fitted_scaler.transform(feature_matrix)
    return scaled_matrix, fitted_scaler


def split_data(
    feature_dataframe: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split a feature dataframe and its target column into stratified
    train and test partitions.

    Args:
        feature_dataframe (pd.DataFrame): Full dataframe including the
            target column.
        target_column (str): Name of the binary target column.
        test_size (float): Fraction of data reserved for the test partition.
        random_seed (int): Seed controlling reproducibility of the split.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
            (train_dataframe, test_dataframe, train_target, test_target)
    """
    train_frame, test_frame, train_target, test_target = train_test_split(
        feature_dataframe.drop(columns=[target_column]),
        feature_dataframe[target_column],
        test_size=test_size,
        random_state=random_seed,
        stratify=feature_dataframe[target_column],
    )
    return train_frame, test_frame, train_target, test_target


def align_feature_columns(dataframe: pd.DataFrame, expected_columns: List[str]) -> pd.DataFrame:
    """
    Ensure an inference-time dataframe has exactly the same one-hot encoded
    columns (in the same order) as the training-time feature set, adding
    any missing columns as zeros and dropping unexpected extras.

    Args:
        dataframe (pd.DataFrame): The dataframe produced by engineer_features
            for a new, previously unseen record.
        expected_columns (List[str]): The exact feature column order used
            during model training.

    Returns:
        pd.DataFrame: A dataframe containing exactly expected_columns, in order.
    """
    aligned_frame: pd.DataFrame = dataframe.copy()
    for expected_column in expected_columns:
        if expected_column not in aligned_frame.columns:
            aligned_frame[expected_column] = 0
    return aligned_frame[expected_columns]
