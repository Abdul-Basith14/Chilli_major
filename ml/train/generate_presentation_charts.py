"""Generate 300-DPI presentation-ready charts for the ChilliGuard Major Project."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_curve
from torch.utils.data import DataLoader

from ml.models.binary_cnn import BinaryBackboneClassifier, BinaryCNN
from ml.train.benchmark_binary import (
    DATASET_ROOT,
    IMAGE_SIZE,
    MODELS_DIR,
    SPLITS_CSV,
    SplitImageDataset,
    evaluate_model,
    resolve_sample_path,
)
from ml.utils.gradcam import generate_gradcam_overlay
from ml.utils.transforms import get_eval_transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
OUT_DIR = PROJECT_ROOT / "reports" / "figures" / "presentation"

plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def chart_01_dataset_overview() -> Path:
    summary = json.loads((METRICS_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    bench = json.loads((METRICS_DIR / "binary_architecture_benchmark.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle("ChilliGuard — Dataset & Leak-Free Split Overview", fontsize=14, fontweight="bold", y=0.98)

    # Left: Class distribution & split
    classes = ["Pure (C1_PKT)", "Adulterated (C2_AKT)"]
    counts = [summary["class_counts"]["C1_PKT"], summary["class_counts"]["C2_AKT"]]
    colors = ["#4d7c0f", "#dc2626"]
    bars = ax1.bar(classes, counts, color=colors, width=0.52, edgecolor="#1f2937", linewidth=0.8)
    ax1.set_title("Dataset I Class Imbalance (1,339 Images)")
    ax1.set_ylabel("Image Count")
    ax1.set_ylim(0, 1220)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, counts):
        pct = val / sum(counts) * 100
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 25,
            f"{val:,} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
        )

    # Right: Leak-free split & multi-modal scale
    splits = ["Train\n(Clean)", "Validation\n(Clean)", "Held-Out Test\n(Untouched)", "Excluded\n(Dupes)"]
    split_counts = [bench["train_images"], bench["val_images"], bench["test_images"], 8]
    split_colors = ["#2563eb", "#0891b2", "#059669", "#9ca3af"]
    bars2 = ax2.bar(splits, split_counts, color=split_colors, width=0.55, edgecolor="#1f2937", linewidth=0.8)
    ax2.set_title("Dataset I Leak-Free Split Allocation")
    ax2.set_ylabel("Image Count")
    ax2.set_ylim(0, 1050)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars2, split_counts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 20,
            f"{val}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
        )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "01_dataset_overview_summary.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_02_binary_benchmark(bench: dict) -> Path:
    candidates = bench["candidates"]
    short_names = [
        "ResNet18\n(Baseline)",
        "ResNet18\n(Fine-Tuned)*",
        "EfficientNet-B0",
        "ConvNeXt-Tiny",
        "Ensemble\n(RN18 + CNX)",
    ]
    metrics_keys = [
        ("accuracy", "Test Accuracy", "#3b82f6"),
        ("balanced_accuracy", "Balanced Accuracy", "#10b981"),
        ("f1_macro", "Macro F1", "#f59e0b"),
        ("auc_roc", "AUC-ROC", "#8b5cf6"),
    ]

    x = np.arange(len(candidates))
    width = 0.19

    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    for i, (key, label, color) in enumerate(metrics_keys):
        vals = [c["test_metrics"][key] * 100.0 for c in candidates]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color, edgecolor="#1f2937", linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.7,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )

    ax.set_title("Binary Architecture Benchmark on Held-Out Test Set (N = 278 Images)", pad=12)
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontweight="bold")
    ax.set_ylim(60, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=4, frameon=True)
    fig.text(
        0.99,
        0.005,
        "*Deployed winner selected strictly by validation score (0.9635)",
        ha="right",
        va="bottom",
        fontsize=8,
        style="italic",
        color="#374151",
    )

    fig.tight_layout(rect=[0, 0.03, 1, 1])
    out = OUT_DIR / "02_binary_architecture_benchmark.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_03_accuracy_vs_latency(bench: dict) -> Path:
    candidates = bench["candidates"]
    labels = {
        "resnet18_phase2_baseline": "ResNet18 (Baseline)",
        "resnet18": "ResNet18 (Fine-Tuned) [Deployed]",
        "efficientnet_b0": "EfficientNet-B0",
        "convnext_tiny": "ConvNeXt-Tiny",
        "ensemble_resnet18_convnext_tiny": "Ensemble (RN18 + CNX)",
    }
    colors = {
        "resnet18_phase2_baseline": "#6b7280",
        "resnet18": "#16a34a",
        "efficientnet_b0": "#2563eb",
        "convnext_tiny": "#d97706",
        "ensemble_resnet18_convnext_tiny": "#7c3aed",
    }

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for c in candidates:
        lat = c["latency_cpu"]["mean_ms"]
        bal_acc = c["test_metrics"]["balanced_accuracy"] * 100.0
        size = c["size_mb"]
        cid = c["id"]
        ax.scatter(
            lat,
            bal_acc,
            s=size * 12,
            color=colors[cid],
            alpha=0.82,
            edgecolors="#111827",
            linewidths=1.2,
            zorder=3,
        )
        dx, dy = 2.8, 0.3
        if cid == "ensemble_resnet18_convnext_tiny":
            dx, dy = -31, -1.8
        elif cid == "convnext_tiny":
            dx, dy = -12, -2.2
        elif cid == "efficientnet_b0":
            dx, dy = 3.2, 0.8
        elif cid == "resnet18_phase2_baseline":
            dx, dy = 3.0, -1.5
        ax.annotate(
            f"{labels[cid]}\n({bal_acc:.1f}% bal acc, {lat:.1f} ms, {size:.1f} MB)",
            (lat, bal_acc),
            xytext=(lat + dx, bal_acc + dy),
            fontsize=8.2,
            fontweight="bold" if cid == "resnet18" else "normal",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=colors[cid], alpha=0.88),
            zorder=4,
        )

    ax.set_title("Accuracy vs. CPU Inference Latency Trade-Off (Bubble Size = Model MB)")
    ax.set_xlabel("Mean CPU Inference Latency (ms / image)")
    ax.set_ylabel("Test Balanced Accuracy (%)")
    ax.set_xlim(18, 125)
    ax.set_ylim(79, 98.5)
    ax.grid(True, linestyle="--", alpha=0.35, zorder=0)

    fig.tight_layout()
    out = OUT_DIR / "03_accuracy_vs_latency_tradeoff.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_04_confusion_and_roc(test_loader: DataLoader, test_labels: np.ndarray) -> Path:
    specs = [
        ("ResNet18 (Baseline, AUC=0.8899)", "binary_exp_b_best.pth", "legacy", "#6b7280", "--"),
        ("EfficientNet-B0 (AUC=0.9738)", "binary_efficientnet_b0_best.pth", "efficientnet_b0", "#2563eb", "-."),
        ("ConvNeXt-Tiny (AUC=0.9913)", "binary_convnext_tiny_best.pth", "convnext_tiny", "#d97706", ":"),
        ("ResNet18 Fine-Tuned (AUC=0.9892)", "binary_resnet18_best.pth", "resnet18", "#16a34a", "-"),
    ]

    probs_by_name: dict[str, np.ndarray] = {}
    for label, ckpt_name, kind, _, _ in specs:
        ckpt = torch.load(MODELS_DIR / ckpt_name, map_location="cpu", weights_only=True)
        if kind == "legacy":
            m = BinaryCNN(num_classes=2, pretrained=False, freeze_backbone=False)
        else:
            m = BinaryBackboneClassifier(arch=kind, num_classes=2, pretrained=False, fine_tune_mode="partial")
        m.load_state_dict(ckpt["model_state_dict"], strict=True)
        res = evaluate_model(m, test_loader)
        probs_by_name[label] = res.probs

    ens_probs = 0.5 * probs_by_name["ResNet18 Fine-Tuned (AUC=0.9892)"] + 0.5 * probs_by_name["ConvNeXt-Tiny (AUC=0.9913)"]
    winner_preds = np.argmax(probs_by_name["ResNet18 Fine-Tuned (AUC=0.9892)"], axis=1)
    cm = confusion_matrix(test_labels, winner_preds)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    fig.suptitle("Held-Out Test Evaluation (N = 278 Images)", fontsize=14, fontweight="bold", y=0.98)

    # Left: Confusion Matrix for deployed ResNet18 Fine-Tuned
    im = ax1.imshow(cm, cmap="Greens")
    ax1.set_title("Deployed ResNet18 (Fine-Tuned) Confusion Matrix")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Pure (Pred)", "Adulterated (Pred)"])
    ax1.set_yticklabels(["Pure (True)", "Adulterated (True)"])
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm[i].sum() * 100.0
            ax1.text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#111827",
                fontweight="bold",
                fontsize=11,
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Right: Multi-model ROC curve
    for label, _, _, color, ls in specs:
        fpr, tpr, _ = roc_curve(test_labels, probs_by_name[label][:, 1])
        ax2.plot(fpr, tpr, label=label, color=color, linestyle=ls, linewidth=2.0)
    fpr_e, tpr_e, _ = roc_curve(test_labels, ens_probs[:, 1])
    ax2.plot(fpr_e, tpr_e, label="Ensemble RN18+CNX (AUC=0.9954)", color="#7c3aed", linestyle="-", linewidth=2.2)
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.35, linewidth=1.0)
    ax2.set_title("ROC Curves Across Benchmarked Architectures")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "04_deployed_resnet18_confusion_and_roc.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_05_multimodal_summary(bench: dict) -> Path:
    multi = json.loads((METRICS_DIR / "phase6_multiclass_evaluation.json").read_text(encoding="utf-8"))
    ftir = json.loads((METRICS_DIR / "phase6_ftir_evaluation.json").read_text(encoding="utf-8"))
    winner = next(c for c in bench["candidates"] if c["id"] == bench["winner_id"])["test_metrics"]

    pipelines = [
        "Binary Image\n(ResNet18 Fine-Tuned)\nN = 278",
        "19-Class Image\n(ResNet18 Partial FT)\nN = 1,093",
        "ATR-FTIR Spectral\n(SNV + Linear SVM)\nN = 31",
    ]
    primary_metric = [winner["accuracy"] * 100, multi["accuracy"] * 100, ftir["accuracy"] * 100]
    secondary_metric = [winner["balanced_accuracy"] * 100, multi["top5_accuracy"] * 100, ftir["f1_macro"] * 100]
    secondary_labels = ["Balanced Acc", "Top-5 Acc", "Macro F1"]

    x = np.arange(len(pipelines))
    width = 0.32

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    b1 = ax.bar(x - width / 2, primary_metric, width, label="Top-1 / Test Accuracy (%)", color="#2563eb", edgecolor="#1f2937")
    b2 = ax.bar(x + width / 2, secondary_metric, width, label="Secondary Key Metric (%)", color="#10b981", edgecolor="#1f2937")

    for bar, val in zip(b1, primary_metric):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    for bar, val, lbl in zip(b2, secondary_metric, secondary_labels):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%\n({lbl})", ha="center", va="bottom", fontweight="bold", fontsize=8.5)

    ax.set_title("ChilliGuard Multi-Modal Pipeline Performance Summary")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(pipelines, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "05_multimodal_system_performance.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def chart_06_live_gradcam_showcase(test_df: pd.DataFrame) -> Path:
    ckpt = torch.load(MODELS_DIR / "binary_resnet18_best.pth", map_location="cpu", weights_only=True)
    model = BinaryBackboneClassifier(arch="resnet18", num_classes=2, pretrained=False, fine_tune_mode="partial")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    pure_rows = test_df[test_df["label"] == "Pure"].head(2)
    adult_rows = test_df[test_df["label"] == "Adulterated"].head(2)
    samples = pd.concat([pure_rows, adult_rows], ignore_index=True)

    eval_tf = get_eval_transforms(IMAGE_SIZE)
    target_layer = model.gradcam_target_layer()

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
    fig.suptitle("Explainable AI — Live Grad-CAM Attention Maps (ResNet18 Fine-Tuned)", fontsize=14, fontweight="bold", y=0.98)

    for idx, row in samples.iterrows():
        img_path = resolve_sample_path(row["path"])
        with Image.open(img_path) as raw:
            rgb = raw.convert("RGB")
        tensor = eval_tf(rgb).unsqueeze(0)
        logits, data_uri = generate_gradcam_overlay(
            model=model,
            target_layer=target_layer,
            input_tensor=tensor,
            rgb_image=rgb,
        )
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        raw_png = base64.b64decode(data_uri.split(",", 1)[1])
        overlay = Image.open(io.BytesIO(raw_png)).convert("RGB")
        pred_label = "Pure" if pred_idx == 0 else "Adulterated"
        conf = float(probs[pred_idx].item()) * 100.0

        r = idx // 2
        c = (idx % 2) * 2
        axes[r, c].imshow(rgb)
        axes[r, c].set_title(f"Original (True: {row['label']})", fontsize=9.5)
        axes[r, c].axis("off")

        axes[r, c + 1].imshow(overlay)
        axes[r, c + 1].set_title(f"Grad-CAM: {pred_label} ({conf:.1f}%)", fontsize=9.5, fontweight="bold")
        axes[r, c + 1].axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=1.6)
    out = OUT_DIR / "06_live_gradcam_showcase.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
    title_color: str = "#111827",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h - 0.028,
        title,
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + (h - 0.036) / 2,
        body,
        ha="center",
        va="center",
        fontsize=8.0,
        color="#374151",
        linespacing=1.35,
        zorder=3,
    )


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color="#4b5563", lw=1.4),
        zorder=1,
    )
    if label:
        ax.text(
            (x1 + x2) / 2,
            (y1 + y2) / 2 + 0.012,
            label,
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#374151",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
        )


def chart_07_system_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(13.5, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.965,
        "ChilliGuard — System Architecture",
        ha="center",
        va="top",
        fontsize=15,
        fontweight="bold",
        color="#111827",
    )
    ax.text(
        0.5,
        0.932,
        "End-to-End Web Platform for Red Chilli Powder Adulteration Detection & Explainable AI",
        ha="center",
        va="top",
        fontsize=9.5,
        color="#4b5563",
    )

    # Layer 1: Presentation / Frontend
    _draw_box(
        ax,
        0.04,
        0.74,
        0.27,
        0.15,
        "1. Client UI (React 18 + Vite)",
        "Dashboard · Dataset Overview\nSample Detection (/detect)\nModel Performance · About",
        fc="#eff6ff",
        ec="#2563eb",
        title_color="#1e40af",
    )

    # Layer 2: API Gateway / FastAPI
    _draw_box(
        ax,
        0.37,
        0.74,
        0.28,
        0.15,
        "2. FastAPI Backend (REST + SPA)",
        "POST /api/predict (binary | multiclass | ftir)\nGET /api/model/status & /metrics\nGET /api/dataset/* & Grad-CAM Gallery",
        fc="#ecfdf5",
        ec="#059669",
        title_color="#065f46",
    )

    # Layer 3: Output / Explainability
    _draw_box(
        ax,
        0.71,
        0.74,
        0.25,
        0.15,
        "3. Prediction & XAI Output",
        "Verdict + Confidence Score\nTop-5 Class Probabilities\nGrad-CAM Heatmap Overlay (PNG)\nSudan IV Concentration (% w/w)",
        fc="#fefce8",
        ec="#ca8a04",
        title_color="#854d0e",
    )

    _draw_arrow(ax, 0.31, 0.815, 0.37, 0.815, "HTTP / JSON")
    _draw_arrow(ax, 0.65, 0.815, 0.71, 0.815, "Response")

    # Layer 4: Inference & Preprocessing Pipelines
    _draw_box(
        ax,
        0.04,
        0.38,
        0.28,
        0.24,
        "Binary Image Pipeline",
        "Input: RGB Image (JPEG/PNG/WebP)\nResize 224x224 + ImageNet Norm\nModel: ResNet18 (Fine-Tuned)\n93.5% Acc · 0.989 AUC (N=278)\nGrad-CAM on layer4[-1]",
        fc="#f0fdf4",
        ec="#16a34a",
        title_color="#166534",
    )
    _draw_box(
        ax,
        0.36,
        0.38,
        0.28,
        0.24,
        "19-Class Image Pipeline",
        "Input: RGB Image (224x224)\nModel: ResNet18 Partial Fine-Tune\n19 Adulterant & % Classes\n96.3% Top-5 Acc (N=1,093)\nGrad-CAM on layer4[-1]",
        fc="#faf5ff",
        ec="#7c3aed",
        title_color="#5b21b6",
    )
    _draw_box(
        ax,
        0.68,
        0.38,
        0.28,
        0.24,
        "ATR-FTIR Spectral Pipeline",
        "Input: CSV / XLSX / XLS / NPY\nResample to 1,610 Wavenumbers\nSNV + Linear SVM (100% Acc, N=31)\nSG 1st Deriv + SNV + Ridge\nEstimates Sudan IV % w/w",
        fc="#fff7ed",
        ec="#ea580c",
        title_color="#9a3412",
    )

    _draw_arrow(ax, 0.45, 0.74, 0.18, 0.62, "binary")
    _draw_arrow(ax, 0.51, 0.74, 0.50, 0.62, "multiclass")
    _draw_arrow(ax, 0.57, 0.74, 0.82, 0.62, "ftir")

    # Layer 5: Storage / Artifacts
    _draw_box(
        ax,
        0.04,
        0.10,
        0.44,
        0.17,
        "Trained Checkpoints & Model Artifacts (ml/models/)",
        "binary_resnet18_best.pth · binary_efficientnet_b0_best.pth · binary_convnext_tiny_best.pth\nmulticlass_exp_c_best.pth · ftir_classifier_best.joblib",
        fc="#f9fafb",
        ec="#6b7280",
        title_color="#1f2937",
    )
    _draw_box(
        ax,
        0.52,
        0.10,
        0.44,
        0.17,
        "Datasets, Splits & Evaluation Reports (data/ & reports/)",
        "Dataset I (1,339 RGB, leak-free splits) · Dataset III (ATR-FTIR spectra)\nEvaluation JSONs · Benchmark Metrics · EDA & Grad-CAM Figures",
        fc="#f9fafb",
        ec="#6b7280",
        title_color="#1f2937",
    )

    _draw_arrow(ax, 0.18, 0.38, 0.22, 0.27)
    _draw_arrow(ax, 0.50, 0.38, 0.34, 0.27)
    _draw_arrow(ax, 0.82, 0.38, 0.44, 0.27)
    _draw_arrow(ax, 0.74, 0.27, 0.82, 0.38)

    fig.tight_layout()
    out = OUT_DIR / "07_system_architecture.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bench = json.loads((METRICS_DIR / "binary_architecture_benchmark.json").read_text(encoding="utf-8"))

    df = pd.read_csv(SPLITS_CSV)
    test_df = df[(df["leakage_flag"] == False) & (df["split"] == "test")].reset_index(drop=True)  # noqa: E712
    test_loader = DataLoader(
        SplitImageDataset(test_df, get_eval_transforms(IMAGE_SIZE)),
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )
    test_labels = test_df["label_idx"].to_numpy()

    generated = [
        chart_01_dataset_overview(),
        chart_02_binary_benchmark(bench),
        chart_03_accuracy_vs_latency(bench),
        chart_04_confusion_and_roc(test_loader, test_labels),
        chart_05_multimodal_summary(bench),
        chart_06_live_gradcam_showcase(test_df),
        chart_07_system_architecture(),
    ]
    for path in generated:
        print(f"Generated: {path}", flush=True)


if __name__ == "__main__":
    main()
