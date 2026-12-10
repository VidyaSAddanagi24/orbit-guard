import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from orbitguard_ml.features import extract_features, FORBIDDEN_COLUMNS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
train = pd.read_csv(DATA_DIR / "train_normal.csv")

X = extract_features(train)
print("Feature columns:", list(X.columns))
print("Shape:", X.shape)
print("Forbidden columns present?", any(c in X.columns for c in FORBIDDEN_COLUMNS))
print("Missing values:", int(X.isna().sum().sum()))
print(X.describe().loc[["min", "mean", "max"]].round(4))

# Invalid-input test: a negative residual should be rejected
bad = train.head(3).copy()
bad.loc[0, "position_residual_km"] = -1
try:
    extract_features(bad)
except ValueError as e:
    print("Caught invalid input:", e)