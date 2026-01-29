import pandas as pd

class DataValidationError(Exception):
    pass

def validate_dataset(df: pd.DataFrame):
    """
    Performs basic production-grade validation checks.
    """

    # 1. Check empty dataset
    if df.empty:
        raise DataValidationError("Dataset is empty")

    # 2. Minimum column check (ID + label + features)
    if df.shape[1] < 5:
        raise DataValidationError("Dataset has too few columns")

    # 3. Check missing values
    missing_ratio = df.isnull().mean().max()
    if missing_ratio > 0.3:
        raise DataValidationError("Too many missing values in dataset")

    # 4. Check label column values (Diagnosis)
    labels = df.iloc[:, 1].unique()
    if not set(labels).issubset({"M", "B"}):
        raise DataValidationError("Invalid label values detected")

    # 5. Duplicate rows
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        print(f"WARNING: {dup_count} duplicate rows found")

    print("✅ Data validation passed")

    return True
