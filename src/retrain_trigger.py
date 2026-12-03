"""Self-healing retraining trigger.

Reads the drift score produced by the monitor and, when the score exceeds
the configured threshold, retrains the fraud-detection model and saves a
new versioned artifact.
"""

import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.monitor import main as run_monitor

logger = logging.getLogger(__name__)

DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.3"))
MODELS_DIR = Path("models")


def validate_data_file(data_path: str) -> None:
    """Validate that the data file exists and is readable.
    
    Args:
        data_path: Path to the CSV file to validate.
        
    Raises:
        FileNotFoundError: If the file does not exist.
        PermissionError: If the file is not readable.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    if not path.is_file():
        raise FileNotFoundError(f"Path is not a file: {data_path}")
    if not os.access(path, os.R_OK):
        raise PermissionError(f"Data file is not readable: {data_path}")


def validate_fraud_classes(df: pd.DataFrame, data_path: str) -> None:
    """Validate that the dataframe contains both fraud classes (0 and 1).
    
    Args:
        df: The dataframe to validate.
        data_path: Path to the data file (used for error reporting).
        
    Raises:
        ValueError: If the dataframe does not contain both classes 0 and 1.
    """
    y = df["is_fraud"]
    unique_classes = set(y.unique())
    if unique_classes != {0, 1}:
        raise ValueError(
            f"Training data must contain both fraud classes (0 and 1), "
            f"found: {sorted(unique_classes)} in {data_path}"
        )


def train_model(data_path: str = "data/reference.csv") -> RandomForestClassifier:
    """Train a fraud-detection model and report held-out accuracy.

    When called from ``heal()`` after drift is detected, ``data_path`` should
    point to the *current* data so the new model learns the shifted distribution.
    The default (reference data) is kept for standalone / test use.
    """
    validate_data_file(data_path)
    df = pd.read_csv(data_path)

    feature_cols = [
        "user_transaction_count",
        "user_transaction_amount_avg",
        "user_transaction_amount_max",
    ]
    X = df[feature_cols]
    y = df["is_fraud"]

    if len(X) == 0:
        raise ValueError(f"No rows in training data: {data_path}")

    if y.isna().any() or X.isna().any().any():
        raise ValueError(f"NaN values detected in training data: {data_path}")

    validate_fraud_classes(df, data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    print(f"Model trained — held-out accuracy: {accuracy:.4f}")
    return model


def save_model(model: RandomForestClassifier) -> Path:
    """Persist the model with a UTC-timestamped filename."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = MODELS_DIR / f"fraud_model_{timestamp}.pkl"
    # joblib (pickle-based) is used here because scikit-learn objects are not
    # expressible in a safer format (e.g. ONNX would be preferable for
    # cross-platform serving, but is out of scope for this pipeline).
    # Models are written by this process and read back only within the same
    # trusted CI/CD environment — never loaded from an external or user-supplied
    # source.  If the threat model changes (e.g. model registry from untrusted
    # parties), migrate to skops or ONNX with an explicit type allowlist.
    joblib.dump(model, path)
    print(f"Model saved to {path}")
    return path


def heal() -> None:
    """Run the full self-healing loop: monitor → decide → retrain."""
    try:
        drift_score = run_monitor()
    except Exception as e:
        logger.error(f"Monitoring failed: {e}", exc_info=True)
        print(f"Error during monitoring: {e}", file=sys.stderr)
        sys.exit(1)

    if not np.isfinite(drift_score):
        logger.error(f"Invalid drift score: {drift_score}")
        print(f"Error: drift score is not a valid finite number: {drift_score}", file=sys.stderr)
        sys.exit(1)

    logger.info(f"Drift threshold: {DRIFT_THRESHOLD}")
    logger.info(f"Current drift: {drift_score:.4f}")
    print(f"\nDrift threshold: {DRIFT_THRESHOLD}")
    print(f"Current drift:   {drift_score:.4f}")

    if drift_score >= DRIFT_THRESHOLD:
        logger.warning(f"Drift detected (score {drift_score:.4f} >= {DRIFT_THRESHOLD}). Triggering retraining...")
        print("Drift Detected! Triggering retraining...")
        # Retrain on the *current* (drifted) data so the new model fits the
        # production distribution, not the stale reference distribution.
        try:
            model = train_model(data_path="data/current.csv")
            save_model(model)
            print("Self-healing retraining complete.")
        except (FileNotFoundError, PermissionError, ValueError, pd.errors.ParserError) as e:
            logger.error(f"Retraining failed: {e}", exc_info=True)
            print(f"Error during retraining: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        logger.info(f"No significant drift detected (score {drift_score:.4f} < {DRIFT_THRESHOLD}).")
        print("No significant drift detected. Model is healthy.")


if __name__ == "__main__":
    heal()
