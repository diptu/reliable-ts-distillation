"""
Sliding-window PyTorch Dataset for ETTh1 PatchTST training and evaluation.

Expected files:
    data/processed/ETTh1/
        train.csv
        val.csv
        test.csv

Each sample:
    x: [seq_len, 7]  — multivariate input
    y: [pred_len, 1] — OT forecasting target
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "ETTh1"

SplitName = Literal["train", "val", "test"]


class ETTh1Dataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Chronological sliding-window dataset for ETTh1."""

    def __init__(
        self,
        data_path: str | Path,
        seq_len: int = 336,
        pred_len: int = 96,
        target: str = "OT",
        features: list[str] | None = None,
        split: SplitName = "train",
        context_len: int = 336,
    ) -> None:
        self.data_path = Path(data_path)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.target = target
        self.split = split
        self.context_len = context_len

        # --------------------------------------------------
        # 1. Validate configuration
        # --------------------------------------------------

        if seq_len <= 0 or pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive.")

        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {split}")

        if split == "train" and context_len != 0:
            raise ValueError("Training split must use context_len=0.")

        if split in {"val", "test"} and context_len < seq_len:
            raise ValueError("Validation/test context_len must be at least seq_len.")

        if not self.data_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.data_path}")

        # --------------------------------------------------
        # 2. Load and validate CSV
        # --------------------------------------------------

        self.df = pd.read_csv(self.data_path)

        if "date" not in self.df.columns:
            raise ValueError("CSV must contain a 'date' column.")

        self.df["date"] = pd.to_datetime(self.df["date"])

        if self.df["date"].duplicated().any():
            raise ValueError("Duplicate timestamps detected.")

        if not self.df["date"].is_monotonic_increasing:
            raise ValueError("Timestamps must be sorted chronologically.")

        # --------------------------------------------------
        # 3. Select input features
        # --------------------------------------------------

        if features is None:
            # Keep target last for deterministic feature ordering.
            features = [
                column for column in self.df.columns if column not in {"date", target}
            ] + [target]

        missing = [
            column for column in [*features, target] if column not in self.df.columns
        ]

        if missing:
            raise ValueError(f"Missing columns in dataset: {missing}")

        self.feature_names = features

        # Multivariate input: seven variables.
        self.data_x = self.df[self.feature_names].to_numpy(dtype=np.float32)

        # Univariate forecasting target: OT.
        self.data_y = self.df[[self.target]].to_numpy(dtype=np.float32)

        if not np.isfinite(self.data_x).all():
            raise ValueError("Non-finite values found in input features.")

        if not np.isfinite(self.data_y).all():
            raise ValueError("Non-finite values found in target.")

        # --------------------------------------------------
        # 4. Calculate valid forecast window boundaries
        # --------------------------------------------------

        # Training:
        # First 336 observations are required as input history.
        #
        # Validation/test:
        # The CSV begins with 336 historical context observations.
        # These observations are input-only and are not forecast targets.

        self.origin_start = seq_len if split == "train" else context_len

        self.target_end = len(self.df)

        # Number of complete sliding windows.
        self.num_samples = self.target_end - self.origin_start - pred_len + 1

        if self.num_samples <= 0:
            raise ValueError(
                f"Not enough observations for {split}: "
                f"rows={len(self.df)}, "
                f"origin_start={self.origin_start}, "
                f"seq_len={seq_len}, "
                f"pred_len={pred_len}."
            )

        LOGGER.info(
            "%s loaded: rows=%d, features=%d, samples=%d",
            split,
            len(self.df),
            len(self.feature_names),
            self.num_samples,
        )

    # ------------------------------------------------------
    # 5. Dataset interface
    # ------------------------------------------------------

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= self.num_samples:
            raise IndexError(index)

        # Forecast origin.
        origin = self.origin_start + index

        # Historical input window.
        x_start = origin - self.seq_len
        x_end = origin

        # Future prediction window.
        y_start = origin
        y_end = origin + self.pred_len

        x = self.data_x[x_start:x_end]
        y = self.data_y[y_start:y_end]

        # Ensure every sample has consistent dimensions.
        if x.shape != (self.seq_len, len(self.feature_names)):
            raise RuntimeError(f"Invalid input shape: {x.shape}")

        if y.shape != (self.pred_len, 1):
            raise RuntimeError(f"Invalid target shape: {y.shape}")

        return (
            torch.from_numpy(x.copy()),
            torch.from_numpy(y.copy()),
        )


# ==========================================================
# Dataset factory
# ==========================================================


def create_datasets(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    seq_len: int = 336,
    pred_len: int = 96,
    target: str = "OT",
) -> dict[str, ETTh1Dataset]:
    data_dir = Path(data_dir)

    datasets = {}

    for split in ("train", "val", "test"):
        context_len = 0 if split == "train" else seq_len

        datasets[split] = ETTh1Dataset(
            data_path=data_dir / f"{split}.csv",
            seq_len=seq_len,
            pred_len=pred_len,
            target=target,
            split=split,
            context_len=context_len,
        )

    return datasets


# ==========================================================
# DataLoader factory
# ==========================================================


def create_dataloaders(
    datasets: dict[str, ETTh1Dataset],
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=False,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
        ),
    }


# ==========================================================
# Dataset inspection
# ==========================================================


def inspect_dataset(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    seq_len: int = 336,
    pred_len: int = 96,
    batch_size: int = 32,
) -> None:
    datasets = create_datasets(
        data_dir=data_dir,
        seq_len=seq_len,
        pred_len=pred_len,
    )

    dataloaders = create_dataloaders(
        datasets=datasets,
        batch_size=batch_size,
    )

    expected_samples = {
        "train": 8640 - seq_len - pred_len + 1,
        "val": 2880 - pred_len + 1,
        "test": 2880 - pred_len + 1,
    }

    for split, loader in dataloaders.items():
        dataset = datasets[split]

        x, y = next(iter(loader))

        print(f"\n{'=' * 45}")
        print(f"{split.upper()} DATASET")
        print(f"{'=' * 45}")

        print(f"CSV rows:       {len(dataset.df)}")
        print(f"Dataset samples: {len(dataset)}")
        print(f"Expected samples: {expected_samples[split]}")
        print(f"Number of batches: {len(loader)}")
        print(f"Input shape:    {tuple(x.shape)}")
        print(f"Target shape:   {tuple(y.shape)}")

        assert len(dataset) == expected_samples[split], (
            f"{split}: unexpected sample count."
        )

        assert x.shape == (
            min(batch_size, len(dataset)),
            seq_len,
            len(dataset.feature_names),
        )

        assert y.shape == (
            min(batch_size, len(dataset)),
            pred_len,
            1,
        )

        # Check first sample's chronological boundaries.
        first_x, first_y = dataset[0]

        assert first_x.shape == (
            seq_len,
            len(dataset.feature_names),
        )

        assert first_y.shape == (pred_len, 1)

        print("Shape validation: PASSED")


# ==========================================================
# Main
# ==========================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect ETTh1 sliding-window datasets."
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
    )

    parser.add_argument(
        "--seq-len",
        type=int,
        default=336,
    )

    parser.add_argument(
        "--pred-len",
        type=int,
        default=96,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    inspect_dataset(
        data_dir=args.data_dir,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
