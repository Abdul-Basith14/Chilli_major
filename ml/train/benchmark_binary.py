"""Benchmark ResNet18, EfficientNet-B0, and ConvNeXt-Tiny on Dataset I leak-free splits."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from ml.models.binary_cnn import BinaryArch, BinaryBackboneClassifier, BinaryCNN
from ml.utils.transforms import get_eval_transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_CSV = PROJECT_ROOT / "data" / "dataset_I_phase2_splits.csv"
DATASET_ROOT = PROJECT_ROOT / "data" / "dataset_I"
MODELS_DIR = PROJECT_ROOT / "ml" / "models"
OUTPUT_JSON = PROJECT_ROOT / "reports" / "metrics" / "binary_architecture_benchmark.json"

SEED = 42
IMAGE_SIZE = (224, 224)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_train_transforms() -> T.Compose:
    return T.Compose(
        [
            T.Resize(IMAGE_SIZE),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.12, contrast=0.12),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def resolve_sample_path(raw_path: str) -> Path:
    parts = Path(raw_path).parts[-3:]
    resolved = DATASET_ROOT / parts[0] / parts[1] / parts[2]
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing dataset image: {resolved}")
    return resolved


class SplitImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: T.Compose) -> None:
        self.paths = [resolve_sample_path(p) for p in frame["path"].tolist()]
        self.labels = [int(v) for v in frame["label_idx"].tolist()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, self.labels[idx]


@dataclass
class EvalResult:
    metrics: dict[str, float]
    probs: np.ndarray
    labels: np.ndarray


def compute_metrics(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    preds = np.argmax(probs, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, preds, average="macro", zero_division=0)),
        "auc_roc": float(roc_auc_score(labels, probs[:, 1])),
    }


def evaluate_model(model: nn.Module, loader: DataLoader, device: str = "cpu") -> EvalResult:
    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.inference_mode():
        for x, y in loader:
            logits = model(x.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())
    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    return EvalResult(metrics=compute_metrics(labels_arr, probs_arr), probs=probs_arr, labels=labels_arr)


def measure_cpu_latency(models_list: list[nn.Module], runs: int = 40, warmup: int = 5) -> dict[str, float]:
    sample = torch.randn(1, 3, 224, 224)
    for model in models_list:
        model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            for model in models_list:
                _ = model(sample)
        timings_ms: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            for model in models_list:
                _ = model(sample)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def train_architecture(
    arch: BinaryArch,
    train_df: pd.DataFrame,
    val_loader: DataLoader,
    epochs: int = 10,
    patience: int = 4,
    batch_size: int = 32,
) -> tuple[BinaryBackboneClassifier, Path, dict[str, Any]]:
    set_seed(SEED)
    train_dataset = SplitImageDataset(train_df, get_train_transforms())
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    counts = train_df["label_idx"].value_counts().to_dict()
    total = float(len(train_df))
    weights = torch.tensor(
        [total / (2.0 * counts[0]), total / (2.0 * counts[1])],
        dtype=torch.float32,
    )
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

    model = BinaryBackboneClassifier(
        arch=arch,
        num_classes=2,
        pretrained=True,
        fine_tune_mode="partial",
        dropout_p=0.3,
    )
    optimizer = torch.optim.AdamW(model.parameter_groups(backbone_lr=1.5e-4, head_lr=6e-4, weight_decay=1e-4))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_score = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    best_state: dict[str, Any] | None = None
    no_improve = 0
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
        scheduler.step()

        val_res = evaluate_model(model, val_loader)
        val_m = val_res.metrics
        score = 0.5 * val_m["balanced_accuracy"] + 0.5 * val_m["f1_macro"]
        print(
            f"[{arch}] epoch {epoch:02d}/{epochs} "
            f"loss={running_loss / len(train_dataset):.4f} "
            f"val_bal_acc={val_m['balanced_accuracy']:.4f} "
            f"val_f1={val_m['f1_macro']:.4f} "
            f"val_auc={val_m['auc_roc']:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[{arch}] early stopping at epoch {epoch}", flush=True)
                break

    train_seconds = round(time.perf_counter() - train_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    model.eval()

    ckpt_path = MODELS_DIR / f"binary_{arch}_best.pth"
    torch.save(
        {
            "arch": arch,
            "fine_tune_mode": "partial",
            "num_classes": 2,
            "class_to_idx": {"Pure": 0, "Adulterated": 1},
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "val_metrics": best_val_metrics,
        },
        ckpt_path,
    )
    info = {
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
        "val_metrics": best_val_metrics,
        "val_selection_score": float(best_score),
    }
    return model, ckpt_path, info


def main() -> None:
    torch.set_num_threads(min(8, torch.get_num_threads()))
    df = pd.read_csv(SPLITS_CSV)
    clean_df = df[df["leakage_flag"] == False].copy()  # noqa: E712

    train_df = clean_df[clean_df["split"] == "train"].reset_index(drop=True)
    val_df = clean_df[clean_df["split"] == "val"].reset_index(drop=True)
    test_df = clean_df[clean_df["split"] == "test"].reset_index(drop=True)

    eval_tf = get_eval_transforms(IMAGE_SIZE)
    val_loader = DataLoader(SplitImageDataset(val_df, eval_tf), batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(SplitImageDataset(test_df, eval_tf), batch_size=32, shuffle=False, num_workers=0)

    results: list[dict[str, Any]] = []
    trained_entries: list[dict[str, Any]] = []

    # 1. Existing Phase 2 ResNet18 baseline
    baseline_path = MODELS_DIR / "binary_exp_b_best.pth"
    if baseline_path.is_file():
        ckpt = torch.load(baseline_path, map_location="cpu", weights_only=True)
        baseline_model = BinaryCNN(num_classes=2, pretrained=False, freeze_backbone=False)
        baseline_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        val_res = evaluate_model(baseline_model, val_loader)
        test_res = evaluate_model(baseline_model, test_loader)
        latency = measure_cpu_latency([baseline_model])
        size_mb = round(baseline_path.stat().st_size / (1024 * 1024), 2)
        entry = {
            "id": "resnet18_phase2_baseline",
            "label": "ResNet18 (Phase 2 Baseline)",
            "arch": "resnet18",
            "checkpoint": baseline_path.name,
            "size_mb": size_mb,
            "latency_cpu": latency,
            "val_metrics": val_res.metrics,
            "test_metrics": test_res.metrics,
            "val_selection_score": float(
                0.5 * val_res.metrics["balanced_accuracy"] + 0.5 * val_res.metrics["f1_macro"]
            ),
        }
        results.append(entry)
        trained_entries.append({**entry, "model": baseline_model, "val_probs": val_res.probs, "test_probs": test_res.probs})

    # 2. Fairly train ResNet18, EfficientNet-B0, and ConvNeXt-Tiny on the exact same leak-free split
    for arch in ("resnet18", "efficientnet_b0", "convnext_tiny"):
        model, ckpt_path, train_info = train_architecture(
            arch=arch,
            train_df=train_df,
            val_loader=val_loader,
            epochs=10,
            patience=4,
            batch_size=32,
        )
        val_res = evaluate_model(model, val_loader)
        test_res = evaluate_model(model, test_loader)
        latency = measure_cpu_latency([model])
        size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
        pretty = {
            "resnet18": "ResNet18 (Fine-Tuned)",
            "efficientnet_b0": "EfficientNet-B0",
            "convnext_tiny": "ConvNeXt-Tiny",
        }[arch]
        entry = {
            "id": arch,
            "label": pretty,
            "arch": arch,
            "checkpoint": ckpt_path.name,
            "size_mb": size_mb,
            "latency_cpu": latency,
            "best_epoch": train_info["best_epoch"],
            "train_seconds": train_info["train_seconds"],
            "val_metrics": val_res.metrics,
            "test_metrics": test_res.metrics,
            "val_selection_score": train_info["val_selection_score"],
        }
        results.append(entry)
        trained_entries.append({**entry, "model": model, "val_probs": val_res.probs, "test_probs": test_res.probs})

    # 3. Evaluate 2-model ensemble of the top 2 distinct architectures by validation score
    distinct_by_arch: dict[str, dict[str, Any]] = {}
    for item in sorted(trained_entries, key=lambda x: x["val_selection_score"], reverse=True):
        if item["arch"] not in distinct_by_arch:
            distinct_by_arch[item["arch"]] = item
    top2 = list(distinct_by_arch.values())[:2]
    if len(top2) == 2:
        ens_val_probs = 0.5 * top2[0]["val_probs"] + 0.5 * top2[1]["val_probs"]
        ens_test_probs = 0.5 * top2[0]["test_probs"] + 0.5 * top2[1]["test_probs"]
        ens_val_metrics = compute_metrics(val_df["label_idx"].to_numpy(), ens_val_probs)
        ens_test_metrics = compute_metrics(test_df["label_idx"].to_numpy(), ens_test_probs)
        ens_latency = measure_cpu_latency([top2[0]["model"], top2[1]["model"]])
        ens_entry = {
            "id": f"ensemble_{top2[0]['arch']}_{top2[1]['arch']}",
            "label": f"Ensemble ({top2[0]['label']} + {top2[1]['label']})",
            "arch": "ensemble",
            "members": [top2[0]["checkpoint"], top2[1]["checkpoint"]],
            "size_mb": round(top2[0]["size_mb"] + top2[1]["size_mb"], 2),
            "latency_cpu": ens_latency,
            "val_metrics": ens_val_metrics,
            "test_metrics": ens_test_metrics,
            "val_selection_score": float(
                0.5 * ens_val_metrics["balanced_accuracy"] + 0.5 * ens_val_metrics["f1_macro"]
            ),
        }
        results.append(ens_entry)

    # Select winner strictly by validation score (no test leakage!)
    winner = max(results, key=lambda x: x["val_selection_score"])
    payload = {
        "split_source": SPLITS_CSV.name,
        "train_images": int(len(train_df)),
        "val_images": int(len(val_df)),
        "test_images": int(len(test_df)),
        "selection_criterion": "0.5 * val_balanced_accuracy + 0.5 * val_f1_macro",
        "winner_id": winner["id"],
        "winner_label": winner["label"],
        "candidates": results,
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Benchmark saved to {OUTPUT_JSON}. Winner by val: {winner['label']}", flush=True)


if __name__ == "__main__":
    main()
