"""Prepare ETTh1 data for a PatchTST baseline."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "patchtst_etth1.yaml"

Config = dict[str, Any]
FloatArray = npt.NDArray[np.float64]


class ScalerStats(TypedDict):
    """Training-data normalization statistics."""

    mean: FloatArray
    std: FloatArray


class SplitIndices(TypedDict):
    """Chronological dataset split boundaries."""

    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]
    test_end: int


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> Config:
    """Load YAML configuration."""

    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid YAML configuration.")

    return cast(Config, config)


def load_dataset(config: Config) -> pd.DataFrame:
    """Load and validate the original dataset."""

    ds_cfg: Config = config["dataset"]

    root_path = Path(ds_cfg["root_path"])

    if not root_path.is_absolute():
        root_path = PROJECT_ROOT / root_path

    file_path = root_path / ds_cfg["data_path"]

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    logger.info("Loading dataset: %s", file_path)

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("Dataset is empty.")

    date_col = str(ds_cfg.get("date_column", "date"))

    if date_col not in df.columns:
        raise ValueError(f"Missing timestamp column: {date_col}")

    df[date_col] = pd.to_datetime(df[date_col], errors="raise")
    df = df.sort_values(date_col).reset_index(drop=True)

    # Duplicate timestamps usually signal broken exports or timezone/DST collisions.
    if df[date_col].duplicated().any():
        raise ValueError("Duplicate timestamps detected; inspect source data.")

    feature_cols = [column for column in df.columns if column != date_col]

    if not feature_cols:
        raise ValueError("No numerical features found.")

    for column in feature_cols:
        df[column] = pd.to_numeric(df[column], errors="raise")

    logger.info(
        "Loaded shape %s (%s to %s)",
        df.shape,
        df[date_col].min(),
        df[date_col].max(),
    )

    return df


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str,
    date_col: str,
) -> pd.DataFrame:
    """Handle missing numerical values without introducing future leakage."""

    num_cols = [column for column in df.columns if column != date_col]

    missing_before = int(df[num_cols].isna().sum().sum())

    logger.info(
        "Missing numerical values before processing: %d",
        missing_before,
    )

    if missing_before == 0:
        return df

    if strategy == "none":
        raise ValueError("Missing values found with strategy='none'.")

    if strategy == "ffill":
        # Forward-fill only so future values never leak into earlier windows.
        df[num_cols] = df[num_cols].ffill()
    else:
        raise ValueError(f"Unsupported missing-value strategy: {strategy}")

    if df[num_cols].isna().any().any():
        raise ValueError("NaNs remain after ffill (likely at the start of the series).")

    return df


def select_features(
    df: pd.DataFrame,
    config: Config,
) -> list[str]:
    """Select numerical features according to the configured feature mode."""

    ds_cfg: Config = config["dataset"]

    mode = ds_cfg.get("features", "M")
    target = ds_cfg.get("target", "OT")
    date_col = ds_cfg.get("date_column", "date")

    num_cols = [column for column in df.columns if column != date_col]

    if target not in num_cols:
        raise ValueError(f"Target column '{target}' not found.")

    if mode == "S":
        selected = [str(target)]
    elif mode in ("M", "MS"):
        selected = num_cols
    else:
        raise ValueError(f"Unsupported feature mode: {mode}")

    logger.info("Selected features (%s): %s", mode, selected)

    return selected


def create_split_indices(
    df: pd.DataFrame,
    config: Config,
) -> SplitIndices:
    """Compute chronological [start, end) split boundaries."""

    ds_cfg: Config = config["dataset"]

    strategy = ds_cfg.get("split_strategy", "official_etth1")
    total_rows = len(df)

    if strategy == "official_etth1":
        # Standard ETTh1 benchmark uses 30-day hourly months: 12m / 4m / 4m.
        train_end = 12 * 30 * 24
        val_end = train_end + 4 * 30 * 24
        test_end = val_end + 4 * 30 * 24

    elif strategy == "ratios":
        r_train = float(ds_cfg["train_ratio"])
        r_val = float(ds_cfg["validation_ratio"])
        r_test = float(ds_cfg["test_ratio"])

        if not np.isclose(r_train + r_val + r_test, 1.0):
            raise ValueError("Split ratios must sum to 1.0.")

        train_end = int(total_rows * r_train)
        val_end = train_end + int(total_rows * r_val)
        test_end = total_rows

    else:
        raise ValueError(f"Unsupported split strategy: {strategy}")

    if test_end > total_rows:
        raise ValueError(f"Need {test_end} rows for split, got {total_rows}.")

    if train_end <= 0 or val_end <= train_end:
        raise ValueError("Invalid chronological split boundaries.")

    logger.info(
        "Splits (%s) -> train: [0, %d), val: [%d, %d), test: [%d, %d)",
        strategy,
        train_end,
        train_end,
        val_end,
        val_end,
        test_end,
    )

    return {
        "train": (0, train_end),
        "val": (train_end, val_end),
        "test": (val_end, test_end),
        "test_end": test_end,
    }


def fit_scaler(train_values: FloatArray) -> ScalerStats:
    """Fit z-score statistics on training rows only (ddof=0)."""

    mean = np.asarray(
        train_values.mean(axis=0),
        dtype=np.float64,
    )

    std = np.asarray(
        train_values.std(axis=0, ddof=0),
        dtype=np.float64,
    )

    # Avoid division by zero on constant columns.
    std = np.asarray(
        np.where(std == 0, 1.0, std),
        dtype=np.float64,
    )

    return {
        "mean": mean,
        "std": std,
    }


def transform_data(
    values: FloatArray,
    scaler: ScalerStats,
) -> FloatArray:
    """Standardize numerical features using training-set statistics."""

    transformed = (values - scaler["mean"]) / scaler["std"]

    return np.asarray(
        transformed,
        dtype=np.float64,
    )


def prepare_splits(
    df: pd.DataFrame,
    feature_cols: list[str],
    date_col: str,
    split_indices: SplitIndices,
    seq_len: int,
    scaler: ScalerStats,
) -> dict[str, pd.DataFrame]:
    """Scale features and prepend seq_len lookback rows to val/test splits."""

    train_start, train_end = split_indices["train"]

    if train_end < seq_len:
        raise ValueError("Training split must contain at least seq_len rows.")

    values = np.asarray(
        df[feature_cols].to_numpy(dtype=np.float64),
        dtype=np.float64,
    )

    scaled = transform_data(values, scaler)
    dates = df[date_col].to_numpy()

    val_start, val_end = split_indices["val"]
    test_start, test_end = split_indices["test"]

    # Prepending seq_len context lets the first val/test
    # window form without cross-file stitching.
    windows: dict[str, tuple[int, int]] = {
        "train": (train_start, train_end),
        "val": (max(0, val_start - seq_len), val_end),
        "test": (max(0, test_start - seq_len), test_end),
    }

    prepared: dict[str, pd.DataFrame] = {}

    for name, (start, end) in windows.items():
        split_df = pd.DataFrame(
            scaled[start:end],
            columns=feature_cols,
        )

        split_df.insert(
            0,
            date_col,
            dates[start:end],
        )

        prepared[name] = split_df

        logger.info(
            "Prepared %s: shape=%s",
            name,
            split_df.shape,
        )

    return prepared


def save_outputs(
    prepared: dict[str, pd.DataFrame],
    scaler: ScalerStats,
    feature_cols: list[str],
    split_indices: SplitIndices,
    config: Config,
    output_dir: Path,
) -> None:
    """Save processed splits, scaler statistics, and dataset metadata."""

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name, split_df in prepared.items():
        out_path = output_dir / f"{name}.csv"

        split_df.to_csv(
            out_path,
            index=False,
        )

        logger.info("Saved %s", out_path)

    scaler_meta = {
        "method": "standardization",
        "fit_on": "training_data_only",
        "features": feature_cols,
        "mean": scaler["mean"].tolist(),
        "std": scaler["std"].tolist(),
    }

    with (output_dir / "scaler.json").open("w", encoding="utf-8") as file:
        json.dump(
            scaler_meta,
            file,
            indent=4,
        )

    ds_cfg: Config = config["dataset"]

    metadata = {
        "dataset": ds_cfg["name"],
        "feature_columns": feature_cols,
        "target": ds_cfg["target"],
        "sequence_length": ds_cfg["seq_len"],
        "prediction_length": ds_cfg["pred_len"],
        "split_strategy": ds_cfg.get("split_strategy", "official_etth1"),
        "split_indices": {
            "train": list(split_indices["train"]),
            "val": list(split_indices["val"]),
            "test": list(split_indices["test"]),
        },
        "train_rows": split_indices["train"][1],
        "validation_rows": (split_indices["val"][1] - split_indices["val"][0]),
        "test_rows": split_indices["test"][1] - split_indices["test"][0],
        "validation_context_length": ds_cfg["seq_len"],
        "test_context_length": ds_cfg["seq_len"],
    }

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    logger.info("Saved metadata to %s", output_dir)


def main() -> None:
    """Run the ETTh1 preprocessing pipeline."""

    parser = argparse.ArgumentParser(
        description="Prepare ETTh1 for PatchTST forecasting."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to YAML config.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory override.",
    )

    args = parser.parse_args()

    logger.info("Starting ETTh1 preprocessing pipeline.")

    config = load_config(args.config)
    ds_cfg: Config = config["dataset"]

    date_col = str(ds_cfg.get("date_column", "date"))
    seq_len = int(ds_cfg["seq_len"])

    df = load_dataset(config)

    df = handle_missing_values(
        df,
        str(ds_cfg.get("missing_value_strategy", "none")),
        date_col,
    )

    feature_cols = select_features(df, config)
    split_indices = create_split_indices(df, config)

    train_start, train_end = split_indices["train"]

    train_values = np.asarray(
        df.iloc[train_start:train_end][feature_cols].to_numpy(dtype=np.float64),
        dtype=np.float64,
    )

    scaler = fit_scaler(train_values)

    prepared = prepare_splits(
        df,
        feature_cols,
        date_col,
        split_indices,
        seq_len,
        scaler,
    )

    if args.output_dir is not None:
        output_dir = (
            args.output_dir
            if args.output_dir.is_absolute()
            else Path.cwd() / args.output_dir
        )
    else:
        output_dir = PROJECT_ROOT / "data" / "processed" / str(ds_cfg["name"])

    save_outputs(
        prepared,
        scaler,
        feature_cols,
        split_indices,
        config,
        output_dir,
    )

    logger.info("ETTh1 preprocessing completed successfully.")


if __name__ == "__main__":
    main()
