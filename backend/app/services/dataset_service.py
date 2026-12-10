"""Read existing dataset and evaluation metadata without scanning or modifying data."""

import csv
import json
from pathlib import Path
from typing import Any

from backend.app.config import settings


class DatasetService:
    def __init__(self, project_root: Path = settings.project_root) -> None:
        self.project_root = project_root
        self.data_dir = project_root / "data"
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

    def _read_split_summary(
        self,
        *,
        dataset_id: str,
        title: str,
        modality: str,
        task: str,
        csv_rel_path: str,
        class_col: str,
        split_method: str,
    ) -> dict[str, Any] | None:
        path = self.data_dir / csv_rel_path
        if not path.is_file():
            return None
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            return None

        split_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0, "excluded": 0}
        class_counts: dict[str, int] = {}
        for row in rows:
            raw_split = (row.get("split") or "").strip().lower()
            if raw_split in split_counts:
                split_counts[raw_split] += 1
            cls_name = (row.get(class_col) or "Unknown").strip()
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

        total = len(rows)
        excluded = split_counts["excluded"]
        clean_total = total - excluded
        splits = []
        for key, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
            count = split_counts[key]
            splits.append(
                {
                    "key": key,
                    "label": label,
                    "count": count,
                    "percent_clean": round((count / clean_total) * 100.0, 1) if clean_total else 0.0,
                    "percent_total": round((count / total) * 100.0, 1) if total else 0.0,
                }
            )
        if excluded > 0:
            splits.append(
                {
                    "key": "excluded",
                    "label": "Excluded (Dupes)",
                    "count": excluded,
                    "percent_clean": 0.0,
                    "percent_total": round((excluded / total) * 100.0, 1) if total else 0.0,
                }
            )

        return {
            "id": dataset_id,
            "title": title,
            "modality": modality,
            "task": task,
            "split_method": split_method,
            "total_samples": total,
            "clean_samples": clean_total,
            "excluded_samples": excluded,
            "num_classes": len(class_counts),
            "class_counts": dict(sorted(class_counts.items())),
            "splits": splits,
        }

    def all_datasets_overview(self) -> list[dict[str, Any]]:
        specs = [
            {
                "dataset_id": "dataset_I",
                "title": "Dataset I — Binary Chilli Powder Images",
                "modality": "RGB Images (224×224)",
                "task": "Binary Classification (Pure vs. Adulterated)",
                "csv_rel_path": "dataset_I_phase2_splits.csv",
                "class_col": "label",
                "split_method": "Stratified leak-free split (MD5 duplicates excluded)",
            },
            {
                "dataset_id": "dataset_II",
                "title": "Dataset II — 19-Class Chilli Adulterant Patches",
                "modality": "RGB Patches (224×224)",
                "task": "19-Class Classification (6 Adulterants × 3 Concentrations + Pure)",
                "csv_rel_path": "dataset_II_phase3_splits.csv",
                "class_col": "class_name",
                "split_method": "Stratified leak-free split (MD5 duplicates excluded)",
            },
            {
                "dataset_id": "dataset_III",
                "title": "Dataset III — ATR-FTIR Mid-IR Spectroscopy",
                "modality": "ATR-FTIR Spectra (1,610 wavenumbers · 700–3700 cm⁻¹)",
                "task": "Binary Classification (Pure vs. Sudan IV) + Concentration %",
                "csv_rel_path": "dataset_III_ftir/processed/dataset_III_splits.csv",
                "class_col": "class_name",
                "split_method": "Group-aware split (GroupShuffleSplit on physical group_id)",
            },
        ]
        items = []
        for spec in specs:
            entry = self._read_split_summary(**spec)
            if entry is not None:
                items.append(entry)
        return items

    def status(self) -> dict[str, Any]:
        summary = self._read_json("dataset_summary.json")
        distributions = self._read_csv("class_distribution.csv")
        datasets = self.all_datasets_overview()
        return {
            "status": "ready" if (summary is not None or datasets) else "metadata_missing",
            "summary": summary,
            "class_distribution": distributions,
            "datasets": datasets,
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
            "binary_benchmark": self._read_json("binary_architecture_benchmark.json"),
        }
        return {
            "status": "ready" if any(value is not None for value in metrics.values()) else "not_trained",
            **metrics,
        }

    def _safe_figure_path(self, directory: Path, chart_name: str) -> Path | None:
        if Path(chart_name).name != chart_name:
            return None
        resolved_dir = directory.resolve()
        candidate = (resolved_dir / chart_name).resolve()
        if candidate.parent != resolved_dir or not candidate.is_file():
            return None
        return candidate

    def chart_path(self, chart_name: str) -> Path | None:
        return self._safe_figure_path(self.figures_dir, chart_name)

    def gradcam_chart_path(self, chart_name: str) -> Path | None:
        return self._safe_figure_path(self.figures_dir / "gradcam", chart_name)

    def ftir_chart_path(self, chart_name: str) -> Path | None:
        return self._safe_figure_path(self.figures_dir / "ftir", chart_name)

    def gradcam_examples(self) -> dict[str, Any]:
        gradcam_dir = self.figures_dir / "gradcam"
        if not gradcam_dir.is_dir():
            return {"status": "missing", "examples": []}
        examples = []
        for path in sorted(gradcam_dir.glob("*.png")):
            stem = path.stem
            mode = "binary" if stem.startswith("binary_") else "multiclass"
            label = stem.replace("_", " ").title()
            examples.append(
                {
                    "name": path.name,
                    "mode": mode,
                    "label": label,
                    "url": f"/api/dataset/gradcam/{path.name}",
                }
            )
        return {"status": "ready" if examples else "missing", "examples": examples}


dataset_service = DatasetService()
