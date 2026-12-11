"""
Titanic Survivor Data Preparation Pipeline
------------------------------------------
Minor Project - Machine Learning

Purpose:
    Prepare the Titanic dataset for downstream machine-learning models.

Pipeline:
    1. Load data
    2. Validate data
    3. Clean text
    4. Drop useless columns
    5. Handle missing values
    6. Encode categorical variables
    7. Split data
    8. Scale features
"""

import logging
from typing import Tuple

import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

REQUIRED_COLUMNS = [
    "survived",
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked",
]


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# CUSTOM EXCEPTION
# ============================================================

class DataValidationError(Exception):
    """Raised when the dataset fails validation."""
    pass


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data() -> pd.DataFrame:
    """
    Load the Titanic dataset from Seaborn.

    Returns:
        pd.DataFrame: Raw Titanic dataset.
    """
    logger.info("Loading Titanic dataset...")

    try:
        df = sns.load_dataset("titanic")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load Titanic dataset: {exc}"
        ) from exc

    logger.info(
        "Dataset loaded successfully: %d rows, %d columns",
        df.shape[0],
        df.shape[1]
    )

    return df


# ============================================================
# 2. VALIDATE DATA
# ============================================================

def validate_data(df: pd.DataFrame) -> None:
    """
    Validate that all required columns exist.

    Args:
        df: Titanic dataset.

    Raises:
        DataValidationError: If required columns are missing.
    """
    logger.info("Validating dataset...")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise DataValidationError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise DataValidationError("Dataset is empty.")

    logger.info("Dataset validation successful.")


# ============================================================
# 3. CLEAN TEXT
# ============================================================

def clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize text columns.

    Args:
        df: Titanic dataset.

    Returns:
        pd.DataFrame: Dataset with cleaned text values.
    """
    logger.info("Cleaning text columns...")

    df = df.copy()

    text_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in text_columns:
        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    logger.info("Text cleaning completed.")

    return df


# ============================================================
# 4. DROP USELESS COLUMNS
# ============================================================

def drop_useless(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove columns that are not required for prediction.

    Columns removed:
        - alive: duplicates the target information
        - class: duplicate representation of pclass
        - deck: mostly missing
        - embark_town: duplicate representation of embarked
        - who: redundant demographic information
        - adult_male: redundant information
        - alone: derivable from other columns

    Args:
        df: Titanic dataset.

    Returns:
        pd.DataFrame: Reduced dataset.
    """
    logger.info("Dropping useless or redundant columns...")

    df = df.copy()

    columns_to_drop = [
        "alive",
        "class",
        "deck",
        "embark_town",
        "who",
        "adult_male",
        "alone",
    ]

    existing_columns = [
        column
        for column in columns_to_drop
        if column in df.columns
    ]

    df = df.drop(columns=existing_columns)

    logger.info(
        "Dropped columns: %s",
        existing_columns
    )

    return df


# ============================================================
# 5. HANDLE MISSING VALUES
# ============================================================

def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values.

    Numerical columns:
        Fill missing values with median.

    Categorical columns:
        Fill missing values with mode.

    Args:
        df: Titanic dataset.

    Returns:
        pd.DataFrame: Dataset without missing values.
    """
    logger.info("Handling missing values...")

    df = df.copy()

    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns

    categorical_columns = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns

    # Numerical → median
    for column in numeric_columns:
        if df[column].isnull().any():
            median_value = df[column].median()
            df[column] = df[column].fillna(median_value)

    # Categorical → mode
    for column in categorical_columns:
        if df[column].isnull().any():
            mode_values = df[column].mode()

            if not mode_values.empty:
                df[column] = df[column].fillna(
                    mode_values.iloc[0]
                )

    remaining_missing = int(df.isnull().sum().sum())

    logger.info(
        "Remaining missing values: %d",
        remaining_missing
    )

    return df


# ============================================================
# 6. ENCODE CATEGORICAL VARIABLES
# ============================================================

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical variables.

    Encoding strategy:
        - sex → binary mapping
        - embarked → one-hot encoding

    Args:
        df: Titanic dataset.

    Returns:
        pd.DataFrame: Fully numerical dataset.
    """
    logger.info("Encoding categorical variables...")

    df = df.copy()

    # Binary encoding
    if "sex" in df.columns:
        df["sex"] = df["sex"].map({
            "male": 0,
            "female": 1
        })

    # One-hot encoding
    if "embarked" in df.columns:
        df = pd.get_dummies(
            df,
            columns=["embarked"],
            prefix="embarked",
            dtype=int
        )

    logger.info("Categorical encoding completed.")

    return df


# ============================================================
# 7. SPLIT DATA
# ============================================================

def split_data(
    df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split the dataset into training and testing sets.

    Uses:
        - 80% training data
        - 20% testing data
        - Stratification based on survived

    Args:
        df: Processed Titanic dataset.

    Returns:
        X_train, X_test, y_train, y_test
    """
    logger.info("Splitting dataset...")

    X = df.drop(columns=["survived"])
    y = df["survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    logger.info(
        "Training set: %d rows | Testing set: %d rows",
        len(X_train),
        len(X_test)
    )

    return X_train, X_test, y_train, y_test


# ============================================================
# 8. SCALE FEATURES
# ============================================================

def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Scale numerical features using StandardScaler.

    Important:
        StandardScaler is fitted ONLY on training data
        to prevent data leakage.

    Args:
        X_train: Training features.
        X_test: Testing features.

    Returns:
        Scaled training and testing features.
    """
    logger.info("Scaling features...")

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_scaled = pd.DataFrame(
        X_train_scaled,
        columns=X_train.columns,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        X_test_scaled,
        columns=X_test.columns,
        index=X_test.index
    )

    logger.info("Feature scaling completed.")

    return X_train_scaled, X_test_scaled


# ============================================================
# MAIN PIPELINE
# ============================================================

def main() -> None:
    """Run the complete Titanic data preparation pipeline."""

    try:
        print("\n" + "=" * 60)
        print("TITANIC SURVIVOR DATA PREPARATION PIPELINE")
        print("=" * 60)

        # 1. Load
        df = load_data()

        # 2. Validate
        validate_data(df)

        # 3. Clean text
        df = clean_text(df)

        # 4. Drop useless columns
        df = drop_useless(df)

        # 5. Handle missing values
        df = handle_missing(df)

        # 6. Encode categorical variables
        df = encode_categoricals(df)

        # Final validation before splitting
        if df.isnull().sum().sum() > 0:
            raise DataValidationError(
                "Missing values still exist after preprocessing."
            )

        # 7. Split
        X_train, X_test, y_train, y_test = split_data(df)

        # 8. Scale
        X_train_scaled, X_test_scaled = scale_features(
            X_train,
            X_test
        )

        # ====================================================
        # FINAL SUMMARY
        # ====================================================

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 60)

        print(f"\nOriginal dataset shape : {df.shape}")
        print(f"Training features      : {X_train_scaled.shape}")
        print(f"Testing features       : {X_test_scaled.shape}")
        print(f"Training target        : {y_train.shape}")
        print(f"Testing target         : {y_test.shape}")

        print("\nFinal feature columns:")
        print(list(X_train_scaled.columns))

        print("\nMissing values:")
        print(
            "Training:",
            int(X_train_scaled.isnull().sum().sum())
        )
        print(
            "Testing :",
            int(X_test_scaled.isnull().sum().sum())
        )

        print("\nSample scaled training data:")
        print(X_train_scaled.head())

        print("\n" + "=" * 60)
        print("ML-READY DATASET CREATED")
        print("=" * 60)

    except (DataValidationError, RuntimeError) as exc:
        logger.error("Pipeline failed: %s", exc)

    except Exception as exc:
        logger.exception(
            "Unexpected error occurred: %s",
            exc
        )


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()