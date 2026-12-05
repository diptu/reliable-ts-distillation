"""
Train the PatchTST baseline on ETTh1.

Input:
    x: [batch, seq_len, 7]

Target:
    y: [batch, pred_len, 1] -- OT only

Model output:
    forecast: [batch, pred_len, 7]

The OT channel is selected from the model output before calculating loss.
The test dataset is intentionally not used during training.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

# ---------------------------------------------------------
# Project paths and imports
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT_DIR = PROJECT_ROOT / "experiments" / "01_patchtst_baseline"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dataset import create_dataloaders, create_datasets  # noqa: E402
from src.models.patchtst import PatchTST  # noqa: E402

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG = EXPERIMENT_DIR / "configs" / "patchtst_etth1.yaml"


# ---------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set random seeds for reproducible training."""

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------


def load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate the YAML configuration."""

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML dictionary.")

    return cast(dict[str, Any], config)


def resolve_path(path: str | Path) -> Path:
    """Resolve relative paths against the project root."""

    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


# ---------------------------------------------------------
# Device
# ---------------------------------------------------------


def get_device(requested: str = "auto") -> torch.device:
    """Select and validate the computation device."""

    if requested != "auto":
        device = torch.device(requested)

        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")

        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is unavailable.")

        return device

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ---------------------------------------------------------
# MLflow
# ---------------------------------------------------------


def initialize_mlflow(
    config: dict[str, Any],
) -> tuple[Any | None, Any | None]:
    """
    Initialize MLflow if enabled.

    Returns:
        Tuple containing the MLflow module and an optional active run.
    """

    tracking_config = config.get("mlflow", {})

    if not tracking_config.get("enabled", False):
        LOGGER.info("MLflow tracking is disabled.")
        return None, None

    try:
        import mlflow

        tracking_uri = tracking_config.get("tracking_uri")

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        experiment_name = tracking_config.get(
            "experiment_name",
            "01_patchtst_baseline",
        )

        mlflow.set_experiment(experiment_name)

        LOGGER.info(
            "MLflow initialized: experiment=%s, uri=%s",
            experiment_name,
            mlflow.get_tracking_uri(),
        )

        return mlflow, None

    except Exception as exc:
        LOGGER.warning(
            "Could not initialize MLflow. Continuing without tracking: %s",
            exc,
        )
        return None, None


# ---------------------------------------------------------
# Model and optimizer
# ---------------------------------------------------------


def build_model(
    config: dict[str, Any],
    device: torch.device,
    enc_in: int,
) -> PatchTST:
    """Build PatchTST using the actual dataset feature count."""

    model_config = dict(config["model"])

    # Derive input channels from the loaded dataset.
    model_config["enc_in"] = enc_in

    LOGGER.info("Model input channels (enc_in): %d", enc_in)

    model = PatchTST.from_config(model_config)
    model = model.to(device)

    total_params = sum(parameter.numel() for parameter in model.parameters())

    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    LOGGER.info("Model: PatchTST")
    LOGGER.info("Total parameters: %s", f"{total_params:,}")
    LOGGER.info("Trainable parameters: %s", f"{trainable_params:,}")

    return model


def build_optimizer(
    model: nn.Module,
    training_config: dict[str, Any],
) -> torch.optim.Optimizer:
    """Build the configured optimizer."""

    optimizer_name = training_config.get(
        "optimizer",
        "Adam",
    ).lower()

    learning_rate = float(training_config.get("learning_rate", 0.0001))

    weight_decay = float(training_config.get("weight_decay", 0.0001))

    if optimizer_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    training_config: dict[str, Any],
    epochs: int,
) -> (
    torch.optim.lr_scheduler.LRScheduler
    | torch.optim.lr_scheduler.ReduceLROnPlateau
    | None
):
    """Build the configured learning-rate scheduler."""

    scheduler_config = training_config.get("lr_scheduler", {})

    if not scheduler_config.get("enabled", False):
        return None

    scheduler_type = scheduler_config.get("type", "cosine").lower()

    if scheduler_type == "cosine":
        min_lr = float(scheduler_config.get("min_lr", 1e-6))

        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=min_lr,
        )

    if scheduler_type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(scheduler_config.get("factor", 0.5)),
            patience=int(scheduler_config.get("patience", 2)),
            min_lr=float(scheduler_config.get("min_lr", 1e-6)),
        )

    raise ValueError(f"Unsupported scheduler: {scheduler_type}")


# ---------------------------------------------------------
# Training and validation
# ---------------------------------------------------------


def run_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    target_idx: int,
    optimizer: torch.optim.Optimizer | None = None,
    max_grad_norm: float | None = None,
) -> float:
    """
    Run one training or validation epoch.

    Training mode is enabled when an optimizer is supplied.
    Returns sample-weighted mean MSE.
    """

    if optimizer is not None:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_elements = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(optimizer is not None):
            # [B, pred_len, enc_in]
            forecast = model(x)

            # Select OT only: [B, pred_len, 1]
            forecast = forecast[:, :, target_idx : target_idx + 1]

            if forecast.shape != y.shape:
                raise RuntimeError(
                    f"Prediction/target shape mismatch: {forecast.shape} vs {y.shape}"
                )

            loss = criterion(forecast, y)

            if optimizer is not None:
                loss.backward()

                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=max_grad_norm,
                    )

                optimizer.step()

        number_of_elements = y.numel()

        total_loss += loss.item() * number_of_elements
        total_elements += number_of_elements

    if total_elements == 0:
        raise RuntimeError("DataLoader produced no samples.")

    return total_loss / total_elements


# ---------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_val_loss: float,
    config: dict[str, Any],
    target_idx: int,
    feature_names: list[str],
) -> None:
    """Save the best model checkpoint."""

    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "config": config,
        "target": "OT",
        "target_idx": target_idx,
        "feature_names": feature_names,
    }

    torch.save(checkpoint, path)

    LOGGER.info("Saved best checkpoint: %s", path)


# ---------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------


def train(
    config_path: Path,
    device_arg: str = "auto",
    disable_mlflow: bool = False,
) -> None:
    """Execute the PatchTST training pipeline."""

    config = load_config(config_path)

    experiment_config = config.get("experiment", {})
    dataset_config = config.get("dataset", {})
    training_config = config.get("training", {})
    output_config = config.get("output", {})

    # -----------------------------------------------------
    # 1. Reproducibility and device
    # -----------------------------------------------------

    seed = int(experiment_config.get("seed", 2026))

    deterministic = config.get("reproducibility", {}).get("deterministic", True)

    set_seed(seed, deterministic)

    device = get_device(device_arg)

    LOGGER.info("Project root: %s", PROJECT_ROOT)
    LOGGER.info(
        "Experiment: %s",
        experiment_config.get("name", "patchtst_baseline"),
    )
    LOGGER.info("Seed: %d", seed)
    LOGGER.info("Device: %s", device)

    # -----------------------------------------------------
    # 2. Dataset and DataLoaders
    # -----------------------------------------------------

    data_dir = resolve_path(
        dataset_config.get(
            "processed_dir",
            "data/processed/ETTh1",
        )
    )

    seq_len = int(dataset_config.get("seq_len", 336))
    pred_len = int(dataset_config.get("pred_len", 96))
    target = dataset_config.get("target", "OT")

    datasets = create_datasets(
        data_dir=data_dir,
        seq_len=seq_len,
        pred_len=pred_len,
        target=target,
    )

    batch_size = int(training_config.get("batch_size", 32))

    num_workers = int(training_config.get("num_workers", 0))

    dataloaders = create_dataloaders(
        datasets=datasets,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    # Find target channel by name.
    feature_names = datasets["train"].feature_names

    if target not in feature_names:
        raise ValueError(
            f"Target '{target}' not found in model features: {feature_names}"
        )

    target_idx = feature_names.index(target)

    LOGGER.info("Input features: %s", feature_names)
    LOGGER.info(
        "Target: %s (channel index %d)",
        target,
        target_idx,
    )

    for split in ("train", "val"):
        LOGGER.info(
            "%s samples: %d",
            split,
            len(datasets[split]),
        )

    # -----------------------------------------------------
    # 3. Model, optimizer, scheduler
    # -----------------------------------------------------

    model = build_model(
        config=config,
        device=device,
        enc_in=len(feature_names),
    )

    optimizer = build_optimizer(
        model,
        training_config,
    )

    epochs = int(training_config.get("train_epochs", 20))

    scheduler = build_scheduler(
        optimizer,
        training_config,
        epochs,
    )

    criterion = nn.MSELoss()

    use_early_stopping = training_config.get(
        "early_stopping",
        True,
    )

    patience = int(training_config.get("patience", 5))

    gradient_clipping_config = training_config.get(
        "gradient_clipping",
        {},
    )

    use_gradient_clipping = gradient_clipping_config.get(
        "enabled",
        False,
    )

    max_grad_norm = None

    if use_gradient_clipping:
        max_grad_norm = float(gradient_clipping_config.get("max_norm", 1.0))

    # -----------------------------------------------------
    # 4. Output directory
    # -----------------------------------------------------

    checkpoint_dir = resolve_path(
        output_config.get(
            "checkpoint_dir",
            "experiments/01_patchtst_baseline/checkpoints",
        )
    )

    checkpoint_path = checkpoint_dir / f"patchtst_etth1_h{pred_len}_best.pth"

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # 5. MLflow
    # -----------------------------------------------------

    mlflow = None
    mlflow_run = None

    if not disable_mlflow:
        try:
            mlflow, _ = initialize_mlflow(config)

            if mlflow is not None:
                tracking_uri = "http://127.0.0.1:5000"

                mlflow.set_tracking_uri(tracking_uri)

                LOGGER.info(
                    "Using MLflow tracking server: %s",
                    tracking_uri,
                )

                mlflow_run = mlflow.start_run(
                    run_name=f"patchtst_etth1_h{pred_len}_seed{seed}"
                )

                mlflow.log_params(
                    {
                        "model": "PatchTST",
                        "dataset": "ETTh1",
                        "target": target,
                        "seq_len": seq_len,
                        "pred_len": pred_len,
                        "batch_size": batch_size,
                        "epochs": epochs,
                        "learning_rate": training_config.get(
                            "learning_rate",
                            0.0001,
                        ),
                        "seed": seed,
                        "target_idx": target_idx,
                    }
                )

        except Exception as exc:
            LOGGER.warning(
                "Could not initialize MLflow. Continuing without tracking: %s",
                exc,
            )
            mlflow = None
            mlflow_run = None
    # -----------------------------------------------------
    # 6. Training loop
    # -----------------------------------------------------

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    LOGGER.info("Starting PatchTST training.")

    try:
        for epoch in range(1, epochs + 1):
            train_loss = run_epoch(
                model=model,
                loader=dataloaders["train"],
                criterion=criterion,
                device=device,
                target_idx=target_idx,
                optimizer=optimizer,
                max_grad_norm=max_grad_norm,
            )

            val_loss = run_epoch(
                model=model,
                loader=dataloaders["val"],
                criterion=criterion,
                device=device,
                target_idx=target_idx,
                optimizer=None,
            )

            current_lr = optimizer.param_groups[0]["lr"]

            if scheduler is not None:
                if isinstance(
                    scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

            LOGGER.info(
                "Epoch [%d/%d] | train_loss=%.6f | val_loss=%.6f | lr=%.8f",
                epoch,
                epochs,
                train_loss,
                val_loss,
                current_lr,
            )

            if mlflow is not None:
                mlflow.log_metrics(
                    {
                        "train_mse": train_loss,
                        "val_mse": val_loss,
                        "learning_rate": current_lr,
                    },
                    step=epoch,
                )

            # Save the best model using validation loss.
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0

                save_checkpoint(
                    path=checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    best_val_loss=best_val_loss,
                    config=config,
                    target_idx=target_idx,
                    feature_names=feature_names,
                )

            else:
                epochs_without_improvement += 1

            if use_early_stopping and epochs_without_improvement >= patience:
                LOGGER.info(
                    "Early stopping at epoch %d. Best epoch: %d",
                    epoch,
                    best_epoch,
                )
                break

        LOGGER.info("Training completed.")
        LOGGER.info("Best epoch: %d", best_epoch)
        LOGGER.info(
            "Best validation MSE: %.6f",
            best_val_loss,
        )
        LOGGER.info("Best checkpoint: %s", checkpoint_path)

        if mlflow is not None:
            mlflow.log_metrics(
                {
                    "best_val_mse": best_val_loss,
                    "best_epoch": best_epoch,
                }
            )

            mlflow.log_artifact(str(checkpoint_path))

    finally:
        if mlflow is not None and mlflow_run is not None:
            mlflow.end_run()


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------


def main() -> None:
    """Parse command-line arguments and start training."""

    parser = argparse.ArgumentParser(description="Train PatchTST on ETTh1.")

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to experiment YAML configuration.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
    )

    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    train(
        config_path=args.config,
        device_arg=args.device,
        disable_mlflow=args.no_mlflow,
    )


if __name__ == "__main__":
    main()
