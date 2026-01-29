from validation import validate_dataset
import pandas as pd
import yaml
import os
import math

def preprocess(input_path, output_path):
    """
    Preprocess the data by:
    - validating dataset
    - performing feature engineering
    - saving processed dataset
    """

    # Read input
    df = pd.read_csv(input_path)

    # Validate dataset
    validate_dataset(df)

    # ---------------- Feature Engineering ----------------
    # Dataset format:
    # [ID, Diagnosis, radius_mean, texture_mean, perimeter_mean, area_mean,
    #  smoothness_mean, compactness_mean, symmetry_mean, ...]

    radius_mean = df.iloc[:, 2]
    texture_mean = df.iloc[:, 3]
    perimeter_mean = df.iloc[:, 4]
    area_mean = df.iloc[:, 5]
    smoothness_mean = df.iloc[:, 6]
    compactness_mean = df.iloc[:, 7]
    symmetry_mean = df.iloc[:, 8]

    df["radius_texture_ratio"] = radius_mean / (texture_mean + 1e-6)
    df["area_log"] = area_mean.apply(lambda x: math.log(x + 1))
    df["perimeter_smoothness_product"] = perimeter_mean * smoothness_mean
    df["compactness_symmetry_ratio"] = compactness_mean / (symmetry_mean + 1e-6)

    # -----------------------------------------------------

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save with headers (important)
    df.to_csv(output_path, index=False)

    print(f"Preprocessed data saved to {output_path}")

if __name__ == "__main__":
    params = yaml.safe_load(open("params.yaml"))['preprocess']

    preprocess(
        params['input'],
        params['output']
    )
