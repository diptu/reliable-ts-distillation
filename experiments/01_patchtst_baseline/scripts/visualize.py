from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------
# Project configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

LOGGER = logging.getLogger("visualize")


def resolve_path(
    path: str | Path,
    config_path: Path | None = None,
) -> Path:
    """Resolve paths relative to the project or experiment directory."""

    path = Path(path)

    if path.is_absolute():
        return path

    # First try the project-root-relative path.
    project_candidate = PROJECT_ROOT / path

    if project_candidate.exists():
        return project_candidate

    # Experiment directory is the parent of the configs directory.
    if config_path is not None:
        experiment_root = config_path.resolve().parent.parent
        experiment_candidate = experiment_root / path

        if experiment_candidate.exists():
            return experiment_candidate

        # For new output directories, use the experiment directory.
        if path.parts and path.parts[0] == "results":
            return experiment_candidate

    return project_candidate


def load_config(config_path: Path) -> dict[str, Any]:
    """Load experiment YAML configuration."""

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"Invalid YAML configuration: expected a dictionary in {config_path}"
        )

    return cast(dict[str, Any], config)


def setup_logging() -> None:
    """Configure application logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ---------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------


def load_predictions(path: Path) -> pd.DataFrame:
    """Load model predictions."""

    if not path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {path}\nRun predict.py before visualize.py."
        )

    df = pd.read_csv(path)

    required_columns = {
        "sample_index",
        "forecast_origin",
        "target_timestamp",
        "horizon_step",
        "actual",
        "prediction",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Prediction file is missing columns: {sorted(missing)}")

    df["forecast_origin"] = pd.to_datetime(
        df["forecast_origin"],
        errors="coerce",
    )

    df["target_timestamp"] = pd.to_datetime(
        df["target_timestamp"],
        errors="coerce",
    )

    for column in ["actual", "prediction", "horizon_step"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Prediction file contains missing or invalid values.")

    if not np.isfinite(df[["actual", "prediction"]].to_numpy()).all():
        raise ValueError("Prediction file contains non-finite values.")

    df["error"] = df["actual"] - df["prediction"]
    df["absolute_error"] = df["error"].abs()

    return df


def load_optional_csv(path: Path) -> pd.DataFrame | None:
    """Load an optional evaluation CSV."""

    if not path.exists():
        LOGGER.warning(
            "Optional evaluation file not found: %s",
            path,
        )
        return None

    return pd.read_csv(path)


# ---------------------------------------------------------
# Plot 1: Selected forecast windows
# ---------------------------------------------------------


def plot_forecast_windows(
    df: pd.DataFrame,
    output_dir: Path,
    max_windows: int = 3,
) -> None:
    """
    Compare actual and predicted values for selected
    individual forecast windows.
    """

    sample_indices = sorted(df["sample_index"].unique())

    if len(sample_indices) > max_windows:
        positions = np.linspace(
            0,
            len(sample_indices) - 1,
            max_windows,
            dtype=int,
        )

        selected_indices = [sample_indices[position] for position in positions]
    else:
        selected_indices = sample_indices

    if not selected_indices:
        LOGGER.warning("No forecast windows available. Skipping forecast plot.")
        return

    fig, axes = plt.subplots(
        len(selected_indices),
        1,
        figsize=(12, 4 * len(selected_indices)),
        squeeze=False,
    )

    for ax, sample_index in zip(
        axes.flatten(),
        selected_indices,
        strict=False,
    ):
        window = df[df["sample_index"] == sample_index].sort_values("horizon_step")

        ax.plot(
            window["horizon_step"],
            window["actual"],
            label="Actual",
            linewidth=1.8,
        )

        ax.plot(
            window["horizon_step"],
            window["prediction"],
            label="Predicted",
            linewidth=1.8,
            linestyle="--",
        )

        ax.set_title(f"Forecast Window - Sample {sample_index}")

        ax.set_xlabel("Forecast Horizon Step")
        ax.set_ylabel("OT (standardized units)")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(
        "PatchTST: Actual vs Predicted Forecast Windows",
        fontsize=14,
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "01_forecast_windows.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------
# Plot 2: Unique timestamp predictions
# ---------------------------------------------------------


def plot_unique_timestamp_predictions(
    df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Compare actual values with predictions aggregated
    across overlapping forecast windows.

    This is supplementary to standard sliding-window
    evaluation.
    """

    df = df.copy()

    df["target_timestamp"] = pd.to_datetime(
        df["target_timestamp"],
        errors="coerce",
    )

    required = {
        "target_timestamp",
        "actual",
        "prediction",
    }

    if not required.issubset(df.columns):
        LOGGER.warning("Unique timestamp CSV has unexpected columns. Skipping plot.")
        return

    df = df.sort_values("target_timestamp")

    fig, ax = plt.subplots(figsize=(15, 5))

    ax.plot(
        df["target_timestamp"],
        df["actual"],
        label="Actual",
        linewidth=1.5,
    )

    ax.plot(
        df["target_timestamp"],
        df["prediction"],
        label="Predicted",
        linewidth=1.3,
        linestyle="--",
    )

    ax.set_title("PatchTST: Actual vs Predicted - Unique Timestamps")

    ax.set_xlabel("Timestamp")
    ax.set_ylabel("OT (standardized units)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        output_dir / "02_unique_timestamp_predictions.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------
# Plot 3: Prediction error distribution
# ---------------------------------------------------------


def plot_error_distribution(
    df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot the distribution of forecast errors."""

    errors = df["error"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(
        errors,
        bins=60,
        edgecolor="black",
        alpha=0.75,
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1.5,
        label="Zero Error",
    )

    ax.axvline(
        np.mean(errors),
        linestyle=":",
        linewidth=1.5,
        label=f"Mean Error: {np.mean(errors):.4f}",
    )

    ax.set_title("PatchTST: Forecast Error Distribution")
    ax.set_xlabel("Forecast Error (Actual - Prediction)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_dir / "03_error_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------
# Plot 4: Horizon-wise MAE and RMSE
# ---------------------------------------------------------


def plot_horizon_metrics(
    horizon_df: pd.DataFrame | None,
    output_dir: Path,
) -> None:
    """Plot MAE and RMSE for each forecast horizon step."""

    if horizon_df is None or horizon_df.empty:
        LOGGER.warning("Horizon metrics unavailable. Skipping horizon plot.")
        return

    required = {"horizon_step", "mae", "rmse"}

    if not required.issubset(horizon_df.columns):
        LOGGER.warning(
            "Horizon metrics CSV must contain: %s",
            sorted(required),
        )
        return

    horizon_df = horizon_df.sort_values("horizon_step")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        horizon_df["horizon_step"],
        horizon_df["mae"],
        label="MAE",
        linewidth=1.8,
    )

    ax.plot(
        horizon_df["horizon_step"],
        horizon_df["rmse"],
        label="RMSE",
        linewidth=1.8,
    )

    ax.set_title("Forecast Error by Horizon Step")
    ax.set_xlabel("Forecast Horizon Step")
    ax.set_ylabel("Error (standardized units)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "04_horizon_mae_rmse.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------
# Plot 5: Horizon-wise MSE
# ---------------------------------------------------------


def plot_horizon_mse(
    horizon_df: pd.DataFrame | None,
    output_dir: Path,
) -> None:
    """Plot MSE for each forecast horizon step."""

    if horizon_df is None or horizon_df.empty:
        LOGGER.warning("Horizon metrics unavailable. Skipping MSE plot.")
        return

    if not {"horizon_step", "mse"}.issubset(horizon_df.columns):
        LOGGER.warning("MSE column not found in horizon metrics. Skipping.")
        return

    horizon_df = horizon_df.sort_values("horizon_step")

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        horizon_df["horizon_step"],
        horizon_df["mse"],
        linewidth=1.8,
        label="MSE",
    )

    ax.set_title("Mean Squared Error by Forecast Horizon")
    ax.set_xlabel("Forecast Horizon Step")
    ax.set_ylabel("MSE (standardized units)")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "05_horizon_mse.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------
# Plot 6: Actual vs predicted scatter
# ---------------------------------------------------------


def plot_prediction_scatter(
    df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Plot actual vs predicted values with ideal reference."""

    actual = df["actual"].to_numpy()
    predicted = df["prediction"].to_numpy()

    lower = min(actual.min(), predicted.min())
    upper = max(actual.max(), predicted.max())

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        actual,
        predicted,
        alpha=0.2,
        s=8,
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
        linewidth=1.5,
        label="Ideal Prediction",
    )

    ax.set_title("PatchTST: Actual vs Predicted")
    ax.set_xlabel("Actual OT (standardized units)")
    ax.set_ylabel("Predicted OT (standardized units)")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output_dir / "06_actual_vs_predicted.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------


def main() -> None:
    """Run the visualization pipeline."""

    parser = argparse.ArgumentParser(
        description="Visualize PatchTST baseline evaluation results."
    )

    parser.add_argument(
        "--config",
        type=str,
        default="experiments/01_patchtst_baseline/configs/patchtst_etth1_h96.yaml",
        help="Experiment YAML configuration.",
    )

    parser.add_argument(
        "--predictions",
        type=str,
        default=None,
        help="Path to test_predictions.csv.",
    )

    parser.add_argument(
        "--unique-predictions",
        type=str,
        default=None,
        help="Path to unique_timestamp_predictions.csv.",
    )

    parser.add_argument(
        "--horizon-metrics",
        type=str,
        default=None,
        help="Path to horizon_metrics.csv.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory where plots will be saved.",
    )

    parser.add_argument(
        "--max-windows",
        type=int,
        default=3,
        help="Number of forecast windows to visualize.",
    )

    args = parser.parse_args()

    setup_logging()

    config_path = resolve_path(args.config)
    config = load_config(config_path)

    output_config: dict[str, Any] = config.get("output", {})

    predictions_path = resolve_path(
        args.predictions
        or str(
            Path(
                output_config.get(
                    "predictions_dir",
                    "experiments/01_patchtst_baseline/results/predictions",
                )
            )
            / "test_predictions.csv"
        )
    )

    unique_predictions_path = resolve_path(
        args.unique_predictions
        or str(
            Path(
                output_config.get(
                    "metrics_dir",
                    "experiments/01_patchtst_baseline/results/metrics",
                )
            )
            / "unique_timestamp_predictions.csv"
        )
    )

    horizon_metrics_path = resolve_path(
        args.horizon_metrics
        or str(
            Path(
                output_config.get(
                    "metrics_dir",
                    "experiments/01_patchtst_baseline/results/metrics",
                )
            )
            / "horizon_metrics.csv"
        )
    )

    output_dir = resolve_path(
        args.output_dir
        or str(
            output_config.get(
                "plots_dir",
                "experiments/01_patchtst_baseline/results/plots",
            )
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOGGER.info("Loading predictions: %s", predictions_path)

    predictions_df = load_predictions(predictions_path)

    unique_df = load_optional_csv(unique_predictions_path)

    horizon_df = load_optional_csv(horizon_metrics_path)

    LOGGER.info("Generating visualizations...")

    plot_forecast_windows(
        predictions_df,
        output_dir,
        max_windows=args.max_windows,
    )

    if unique_df is not None:
        plot_unique_timestamp_predictions(
            unique_df,
            output_dir,
        )

    plot_error_distribution(
        predictions_df,
        output_dir,
    )

    plot_horizon_metrics(
        horizon_df,
        output_dir,
    )

    plot_horizon_mse(
        horizon_df,
        output_dir,
    )

    plot_prediction_scatter(
        predictions_df,
        output_dir,
    )

    LOGGER.info(
        "Visualization completed. Figures saved to: %s",
        output_dir,
    )


if __name__ == "__main__":
    main()
