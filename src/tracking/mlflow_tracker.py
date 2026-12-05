from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import yaml

LOGGER = logging.getLogger(__name__)


class MLflowTracker:
    """Reusable MLflow experiment and run tracker."""

    def __init__(
        self,
        config: dict[str, Any],
        enabled: bool = True,
        run_name: str | None = None,
    ) -> None:
        self.config = config
        self.tracking_config: dict[str, Any] = config.get("mlflow", {})

        self.enabled = enabled and self.tracking_config.get("enabled", False)

        self.mlflow: ModuleType | None = None
        self.run: Any | None = None
        self.run_name = run_name or "training_run"

    def start(self) -> MLflowTracker:
        """Initialize MLflow and start a run."""

        if not self.enabled:
            LOGGER.info("MLflow tracking is disabled.")
            return self

        import mlflow

        self.mlflow = mlflow

        tracking_uri = self.tracking_config.get(
            "tracking_uri",
            "http://127.0.0.1:5000",
        )

        experiment_name = self.tracking_config.get(
            "experiment_name",
            "reliable-ts-distillation",
        )

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        run = mlflow.start_run(run_name=self.run_name)
        self.run = run

        LOGGER.info(
            "MLflow run started: %s",
            run.info.run_id,
        )

        return self

    def log_params(self, params: dict[str, Any]) -> None:
        """Log experiment parameters."""

        if self.mlflow is None:
            return

        client = cast(Any, self.mlflow)

        clean_params = {
            str(key): str(value) for key, value in params.items() if value is not None
        }

        if clean_params:
            client.log_params(clean_params)

    def log_config(self) -> None:
        """Save the complete configuration as an MLflow artifact."""

        if self.mlflow is None:
            return

        client = cast(Any, self.mlflow)

        config_text = yaml.safe_dump(
            self.config,
            sort_keys=False,
        )

        client.log_text(
            config_text,
            "config.yaml",
        )

    def set_tags(self, tags: dict[str, Any]) -> None:
        """Set MLflow run tags."""

        if self.mlflow is None:
            return

        client = cast(Any, self.mlflow)

        clean_tags = {
            str(key): str(value) for key, value in tags.items() if value is not None
        }

        if clean_tags:
            client.set_tags(clean_tags)

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int | None = None,
    ) -> None:
        """Log finite numerical metrics."""

        if self.mlflow is None:
            return

        client = cast(Any, self.mlflow)

        clean_metrics: dict[str, float] = {}

        for key, value in metrics.items():
            if value is None:
                continue

            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue

            if math.isfinite(numeric_value):
                clean_metrics[str(key)] = numeric_value

        if clean_metrics:
            client.log_metrics(
                clean_metrics,
                step=step,
            )

    def log_artifact(
        self,
        path: str | Path,
        artifact_path: str | None = None,
    ) -> None:
        """Log a local file as an MLflow artifact."""

        if self.mlflow is None:
            return

        client = cast(Any, self.mlflow)

        path = Path(path)

        if not path.exists():
            LOGGER.warning(
                "Artifact does not exist: %s",
                path,
            )
            return

        client.log_artifact(
            str(path),
            artifact_path=artifact_path,
        )

    def end(self, status: str | None = None) -> None:
        """End the active MLflow run."""

        if self.mlflow is None or self.run is None:
            return

        if status is None:
            status = "FAILED" if sys.exc_info()[0] is not None else "FINISHED"

        client = cast(Any, self.mlflow)
        client.end_run(status=status)

        LOGGER.info(
            "MLflow run ended with status: %s",
            status,
        )

        self.run = None
