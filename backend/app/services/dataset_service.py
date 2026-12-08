"""Read existing dataset and evaluation metadata without scanning or modifying data."""

import csv
import json
from pathlib import Path
from typing import Any

from backend.app.config import settings


class DatasetService:
    def __init__(self, project_root: Path = settings.project_root) -> None:
        self.project_root = project_root
        self.metrics_dir = project_root / "reports" / "metrics"
        self.figures_dir = (project_root / "reports" / "figures").resolve()

    def _read_json(self, filename: str) -> dict[str, Any] | None:
        path = self.metrics_dir / filename
        if not path.is_file():
            return None
        with path.open(encoding="utf-8") as file:
            return self._public_metadata(json.load(file))

    @classmethod
    def _public_metadata(cls, value: Any) -> Any:
        if isinstance(value, dict):
            private_path_fields = {"checkpoint", "checkpoint_path", "dataset_path", "model_path"}
            return {
                key: cls._public_metadata(item)
                for key, item in value.items()
                if key.lower() not in private_path_fields
            }
        if isinstance(value, list):
            return [cls._public_metadata(item) for item in value]
        return value

    def _read_csv(self, filename: str) -> list[dict[str, str]]:
        path = self.metrics_dir / filename
        if not path.is_file():
            return []
        with path.open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    def status(self) -> dict[str, Any]:
        summary = self._read_json("dataset_summary.json")
        distributions = self._read_csv("class_distribution.csv")
        return {
            "status": "ready" if summary is not None else "metadata_missing",
            "summary": summary,
            "class_distribution": distributions,
            "available_reports": [
                name
                for name in (
                    "dataset_summary.json",
                    "class_distribution.csv",
                    "phase6_binary_evaluation.json",
                    "phase6_multiclass_evaluation.json",
                    "phase6_ftir_evaluation.json",
                )
                if (self.metrics_dir / name).is_file()
            ],
        }

    def inspect(self) -> dict[str, Any]:
        summary = self._read_json("dataset_summary.json")
        if summary is None:
            return {
                "status": "metadata_missing",
                "message": "No saved dataset inspection report is available.",
            }
        return {
            "status": "ready",
            "message": "Returning the saved dataset inspection report; no data was modified.",
            "report": summary,
        }

    def report(self) -> dict[str, Any]:
        return {
            "dataset_summary": self._read_json("dataset_summary.json"),
            "class_distribution": self._read_csv("class_distribution.csv"),
            "binary_evaluation": self._read_json("phase6_binary_evaluation.json"),
            "multiclass_evaluation": self._read_json("phase6_multiclass_evaluation.json"),
            "ftir_evaluation": self._read_json("phase6_ftir_evaluation.json"),
        }

    def model_metrics(self) -> dict[str, Any]:
        metrics = {
            "binary": self._read_json("phase6_binary_evaluation.json"),
            "multiclass": self._read_json("phase6_multiclass_evaluation.json"),
            "ftir": self._read_json("phase6_ftir_evaluation.json"),
        }
        return {
            "status": "ready" if any(value is not None for value in metrics.values()) else "not_trained",
            **metrics,
        }

    def chart_path(self, chart_name: str) -> Path | None:
        if Path(chart_name).name != chart_name:
            return None
        candidate = (self.figures_dir / chart_name).resolve()
        if candidate.parent != self.figures_dir or not candidate.is_file():
            return None
        return candidate


dataset_service = DatasetService()
