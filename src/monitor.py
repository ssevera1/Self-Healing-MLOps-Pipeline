"""Drift monitoring using Evidently AI.

Compares a reference (historical) dataset against a current (new logs)
dataset and reports per-column data drift scores.
"""

import concurrent.futures
import json
import logging
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from evidently.legacy.report import Report
from evidently.legacy.metric_preset import DataDriftPreset


logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "user_transaction_count",
    "user_transaction_amount_avg",
    "user_transaction_amount_max",
]

REPORT_PATH = Path("data/drift_report.json")

_LOAD_DATASETS_MAX_ATTEMPTS = 3
_LOAD_DATASETS_RETRY_DELAY_SECS = 1.0
_LOAD_DATASETS_READ_TIMEOUT_SECS = 30.0
# Overall budget for one dataset across all attempts, so three attempts
# cannot cost three full read timeouts plus backoff.
_LOAD_DATASETS_DEADLINE_SECS = 60.0
# OSErrors that will fail identically on every attempt (bad path or
# permissions), so retrying them only delays the error.
_PERMANENT_OS_ERRORS = (PermissionError, IsADirectoryError, NotADirectoryError)


def _validate_feature_columns(label: str, df: pd.DataFrame) -> None:
    """Raise ValueError if df is missing any of FEATURE_COLUMNS."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{label} dataset is missing expected columns: {missing}")


def _read_csv_with_timeout(
    path: str,
    timeout_secs: float = _LOAD_DATASETS_READ_TIMEOUT_SECS,
) -> pd.DataFrame:
    """Read CSV file, raising TimeoutError if it exceeds timeout_secs.

    Runs the read in a worker thread rather than using signal.alarm,
    since SIGALRM only works on the main thread and is POSIX-only.

    Not a `with` block: ThreadPoolExecutor.__exit__ calls
    shutdown(wait=True), which would join the stuck worker and make the
    timeout bound nothing. shutdown(wait=False) returns at once and leaves
    a hung read to finish (or stay stuck) in a background thread, which is
    the cost of not blocking the caller.
    """
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(pd.read_csv, path)
    try:
        return future.result(timeout=timeout_secs)
    except concurrent.futures.TimeoutError:
        # On Python 3.11+ this class is the builtin TimeoutError, so it can
        # also be an error raised by read_csv itself. Only relabel it when
        # the read is still running, which means our timeout fired.
        if future.done():
            raise
        raise TimeoutError(
            f"CSV read of {path} exceeded {timeout_secs}s timeout"
        ) from None
    finally:
        executor.shutdown(wait=False)


def load_datasets(
    reference_path: str = "data/reference.csv",
    current_path: str = "data/current.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load reference and current datasets from CSV files with retry logic.

    Makes up to _LOAD_DATASETS_MAX_ATTEMPTS attempts per file, with
    exponential backoff, on transient read failures (OSError, e.g. disk
    delays or temporary unavailability, and read timeouts), all within
    _LOAD_DATASETS_DEADLINE_SECS. A malformed CSV (ParserError) and
    permanent OSErrors (permissions, a directory instead of a file) fail
    immediately since they will fail identically on every attempt.
    """
    def _load_single_dataset(path: str, label: str) -> pd.DataFrame:
        """Load a single CSV with retries on transient failures."""
        deadline = time.monotonic() + _LOAD_DATASETS_DEADLINE_SECS
        for attempt in range(_LOAD_DATASETS_MAX_ATTEMPTS):
            remaining = deadline - time.monotonic()
            try:
                return _read_csv_with_timeout(
                    path, timeout_secs=min(_LOAD_DATASETS_READ_TIMEOUT_SECS, remaining)
                )
            except FileNotFoundError:
                logger.error(f"{label} dataset not found at {path}")
                raise
            except pd.errors.ParserError as exc:
                logger.error(f"Failed to parse {label} dataset at {path}: {exc}")
                raise
            except _PERMANENT_OS_ERRORS as exc:
                logger.error(f"Cannot read {label} dataset at {path}: {exc}")
                raise
            except (OSError, TimeoutError) as exc:
                wait_time = _LOAD_DATASETS_RETRY_DELAY_SECS * (2 ** attempt)
                last_attempt = attempt == _LOAD_DATASETS_MAX_ATTEMPTS - 1
                # Leave at least a second for the next read after backing off.
                out_of_time = deadline - time.monotonic() < wait_time + 1.0
                if last_attempt or out_of_time:
                    logger.error(
                        f"Failed to load {label} dataset from {path} after {attempt + 1} attempt(s): {exc}"
                    )
                    raise
                logger.warning(
                    f"Failed to load {label} dataset from {path} (attempt {attempt + 1}/{_LOAD_DATASETS_MAX_ATTEMPTS}): {exc}. "
                    f"Retrying in {wait_time}s..."
                )
                time.sleep(wait_time)
        raise RuntimeError(
            f"Failed to load {label} dataset from {path}: _LOAD_DATASETS_MAX_ATTEMPTS "
            f"is {_LOAD_DATASETS_MAX_ATTEMPTS}, so no read attempt was made"
        )

    reference = _load_single_dataset(reference_path, "reference")
    current = _load_single_dataset(current_path, "current")

    for label, df in (("reference", reference), ("current", current)):
        _validate_feature_columns(label, df)
    return reference[FEATURE_COLUMNS], current[FEATURE_COLUMNS]


def _validate_drift_report_structure(report_dict: dict) -> list:
    """Validate drift report structure and return its metrics list.

    Returning the validated list lets callers use it with a concrete type
    instead of re-reading it from the dict as ``Any | None``.

    Raises RuntimeError if report structure is invalid.
    """
    if not isinstance(report_dict, dict):
        logger.error("Drift report is not a dict: %s", type(report_dict))
        raise RuntimeError("Drift report must be a dict")

    metrics = report_dict.get("metrics")
    if not isinstance(metrics, list):
        logger.error(
            "Drift report 'metrics' field is malformed: expected list, got %s",
            type(metrics),
        )
        raise RuntimeError("Drift report 'metrics' field must be a list")

    if not metrics:
        logger.warning("Drift report has empty metrics list")

    return metrics


def run_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> dict:
    """Run an Evidently DataDrift report and return the result dict."""
    # Validate that feature columns exist, in case a caller bypasses load_datasets.
    for label, df in (("reference", reference), ("current", current)):
        _validate_feature_columns(label, df)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)

    result = report.as_dict()

    # Persist the full JSON report for downstream consumers
    _write_report_atomically(result, REPORT_PATH)

    return result


def _write_report_atomically(result: dict, path: Path) -> None:
    """Serialize to a sibling temp file, then os.replace() it into place.

    Writing in place would truncate the previous good report before
    json.dump streams the new one, so a mid-write failure would leave
    invalid JSON on disk - which load_drift_report would then misreport as
    "malformed JSON" rather than a write failure, and which
    .github/workflows/mlops.yml uploads as an artifact via `if: always()`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(result, f, indent=2)
        os.replace(tmp_path, path)
    except (TypeError, ValueError) as exc:
        tmp_path.unlink(missing_ok=True)
        logger.error("Failed to serialize drift report to JSON: %s", exc)
        raise RuntimeError(f"Drift report serialization failed: {exc}") from exc
    except (IOError, OSError) as exc:
        tmp_path.unlink(missing_ok=True)
        logger.error("Failed to write drift report to %s: %s", path, exc)
        raise RuntimeError(f"Unable to persist drift report: {exc}") from exc
    logger.info("Drift report persisted to %s", path)


def load_drift_report(path: Path | None = None) -> dict:
    """Load persisted drift report from JSON file.

    REPORT_PATH is resolved at call time, not bound as a default, so this
    stays in step with run_drift_report when the module global is
    reassigned (which tests/test_monitor.py does).

    Raises RuntimeError if the file is missing, inaccessible, or malformed.
    """
    path = path if path is not None else REPORT_PATH

    if not path.exists():
        logger.error("Drift report file not found: %s", path)
        raise RuntimeError(f"Drift report missing at {path}")

    if not path.is_file():
        logger.error("Drift report path is not a file: %s", path)
        raise RuntimeError(f"Drift report path must be a file: {path}")

    if not os.access(path, os.R_OK):
        logger.error("Drift report file is not readable: %s", path)
        raise RuntimeError(f"Drift report file is not readable: {path}")

    try:
        with open(path, "r") as f:
            report_dict = json.load(f)
    except json.JSONDecodeError as exc:
        logger.error("Drift report is malformed JSON at %s: %s", path, exc)
        raise RuntimeError(f"Drift report is malformed JSON: {exc}") from exc
    except (IOError, OSError) as exc:
        logger.error("Failed to read drift report at %s: %s", path, exc)
        raise RuntimeError(f"Unable to read drift report: {exc}") from exc
    except ValueError as exc:
        logger.error("Drift report content is invalid at %s: %s", path, exc)
        raise RuntimeError(f"Drift report content is invalid: {exc}") from exc

    logger.debug("Loaded drift report from %s", path)
    return report_dict


def extract_drift_score(report_dict: dict) -> float:
    """Extract the dataset-level drift share from the Evidently report.

    The drift share is the fraction of columns that are detected as drifted
    (value between 0.0 and 1.0).
    """
    metrics = _validate_drift_report_structure(report_dict)
    if logger.isEnabledFor(logging.DEBUG):
        try:
            logger.debug(
                "Raw drift report metrics: %s",
                json.dumps(metrics, indent=2, default=str),
            )
        except (TypeError, ValueError) as exc:
            logger.debug("Could not serialize raw drift report metrics: %s", exc)
    logger.debug("Extracting drift score from report with %d metrics", len(metrics))
    for metric in metrics:
        if not isinstance(metric, dict):
            logger.warning("Skipping non-dict metric entry: %s", type(metric))
            continue

        metric_id = metric.get("metric", "")
        if metric_id == "DatasetDriftMetric":
            logger.debug("Found DatasetDriftMetric, extracting drift_share")
            result = metric.get("result")
            if not isinstance(result, dict):
                logger.error(
                    "DatasetDriftMetric 'result' field is malformed: expected dict, got %s",
                    type(result),
                )
                raise RuntimeError(
                    "Unexpected Evidently report schema — 'result' must be a dict"
                )

            if "drift_share" not in result:
                logger.error(
                    "DatasetDriftMetric 'result' is missing 'drift_share' key"
                )
                raise RuntimeError(
                    "Unexpected Evidently report schema — missing 'drift_share' key"
                )

            drift_share_raw = result["drift_share"]
            try:
                drift_score = float(drift_share_raw)
                if not math.isfinite(drift_score) or not 0.0 <= drift_score <= 1.0:
                    raise ValueError(
                        f"drift_share must be a finite number in [0.0, 1.0], got: {drift_score}"
                    )
                logger.info("Drift score extracted: %.4f", drift_score)
                return drift_score
            except (ValueError, TypeError) as exc:
                logger.error(
                    "Failed to convert drift_share to float. Raw value: %s (%s), Error: %s",
                    drift_share_raw,
                    type(drift_share_raw),
                    exc,
                )
                raise RuntimeError(
                    f"Unexpected Evidently report schema — drift_share is malformed: {exc}"
                ) from exc
    # Metric not present — treat as no drift detected (fail-safe: don't retrain
    # on ambiguous report data).
    logger.warning("DatasetDriftMetric not present in report; defaulting drift score to 0.0")
    return 0.0


def main() -> float:
    """Run monitoring pipeline and return the drift score."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    
    print("Loading datasets...")
    reference, current = load_datasets()

    print(f"Reference shape: {reference.shape}")
    print(f"Current shape:   {current.shape}")

    print("Running Evidently DataDrift report...")
    report_dict = run_drift_report(reference, current)

    drift_score = extract_drift_score(report_dict)
    print(f"Drift score (share of drifted columns): {drift_score:.4f}")
    print(f"Full report saved to {REPORT_PATH}")

    return drift_score


if __name__ == "__main__":
    score = main()
    sys.exit(0)
