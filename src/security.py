"""
security.py
------------
Data privacy utilities for the Corporate Credit Risk Decision Engine.

This module provides purely functional helpers to pseudonymize sensitive
company identifiers before they are stored, processed, or displayed to risk
analysts. Anonymization is performed using a salted SHA-256 hash, which is
deterministic (the same input + salt always produces the same output, which
preserves referential integrity across datasets) but is a one-way transform:
the original company name cannot be recovered from the anonymized token.

The salt is persisted to disk so that the same raw company name is always
mapped to the same anonymized identifier across both the training pipeline
(train.py) and the inference application (app.py).
"""

import hashlib
import os
import secrets
from typing import List

import pandas as pd

DEFAULT_SALT_PATH: str = os.path.join("models", "anonymization_salt.key")
ANONYMIZED_ID_PREFIX: str = "CORP-"
ANONYMIZED_ID_LENGTH: int = 16


def generate_salt() -> str:
    """
    Generate a new cryptographically secure random salt.

    Returns:
        str: A 32-character hexadecimal random salt.
    """
    return secrets.token_hex(16)


def save_salt(salt: str, salt_path: str = DEFAULT_SALT_PATH) -> None:
    """
    Persist a salt value to disk so it can be reused consistently.

    Args:
        salt (str): The salt value to persist.
        salt_path (str): Filesystem path where the salt should be written.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(salt_path), exist_ok=True)
    with open(salt_path, "w", encoding="utf-8") as salt_file:
        salt_file.write(salt)


def load_or_create_salt(salt_path: str = DEFAULT_SALT_PATH) -> str:
    """
    Load an existing salt from disk, or generate and persist a new one
    if none exists yet.

    Args:
        salt_path (str): Filesystem path where the salt is expected to live.

    Returns:
        str: The loaded or newly generated salt.
    """
    if os.path.exists(salt_path):
        with open(salt_path, "r", encoding="utf-8") as salt_file:
            return salt_file.read().strip()
    new_salt: str = generate_salt()
    save_salt(new_salt, salt_path)
    return new_salt


def anonymize_company_id(company_name: str, salt: str) -> str:
    """
    Deterministically anonymize a single company identifier using a
    salted SHA-256 hash.

    Args:
        company_name (str): The raw, human-readable company name or ID.
        salt (str): The secret salt used to prevent rainbow-table attacks.

    Returns:
        str: An anonymized identifier of the form "CORP-<16 hex chars>".
    """
    normalized_name: str = company_name.strip().lower()
    salted_payload: str = f"{salt}:{normalized_name}"
    digest: str = hashlib.sha256(salted_payload.encode("utf-8")).hexdigest()
    return f"{ANONYMIZED_ID_PREFIX}{digest[:ANONYMIZED_ID_LENGTH].upper()}"


def anonymize_company_column(
    dataframe: pd.DataFrame,
    column_name: str,
    salt: str,
    anonymized_column_name: str = "anonymized_company_id",
) -> pd.DataFrame:
    """
    Replace a raw company identifier column with an anonymized version
    across an entire dataframe, dropping the original identifying column.

    Args:
        dataframe (pd.DataFrame): The input dataframe containing raw identifiers.
        column_name (str): Name of the column holding raw company names/IDs.
        salt (str): The secret salt used for anonymization.
        anonymized_column_name (str): Name of the resulting anonymized column.

    Returns:
        pd.DataFrame: A new dataframe with the anonymized column added and
            the original identifying column removed.
    """
    anonymized_frame: pd.DataFrame = dataframe.copy()
    anonymized_frame[anonymized_column_name] = anonymized_frame[column_name].apply(
        lambda raw_name: anonymize_company_id(str(raw_name), salt)
    )
    anonymized_frame = anonymized_frame.drop(columns=[column_name])
    return anonymized_frame


def mask_sensitive_text(value: str, visible_chars: int = 2) -> str:
    """
    Mask a free-text sensitive value (e.g. a registration number) leaving
    only a few visible characters for human recognition purposes.

    Args:
        value (str): The raw sensitive string.
        visible_chars (int): Number of trailing characters to leave visible.

    Returns:
        str: The masked string, e.g. "********42".
    """
    if len(value) <= visible_chars:
        return "*" * len(value)
    masked_prefix: str = "*" * (len(value) - visible_chars)
    visible_suffix: str = value[-visible_chars:]
    return f"{masked_prefix}{visible_suffix}"


def validate_no_raw_identifiers(dataframe: pd.DataFrame, forbidden_columns: List[str]) -> bool:
    """
    Verify that a dataframe intended for storage or model training does not
    contain any of the forbidden raw identifying columns.

    Args:
        dataframe (pd.DataFrame): The dataframe to validate.
        forbidden_columns (List[str]): Column names that must not be present.

    Returns:
        bool: True if the dataframe is clean (no forbidden columns present).
    """
    present_forbidden: List[str] = [col for col in forbidden_columns if col in dataframe.columns]
    return len(present_forbidden) == 0
