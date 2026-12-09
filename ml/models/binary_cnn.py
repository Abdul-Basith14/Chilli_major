"""CNN architectures used by the binary chilli-powder classifier."""

from typing import Literal

import torch
from torch import nn
from torchvision import models
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_B0_Weights,
    ResNet18_Weights,
)

BinaryArch = Literal["resnet18", "efficientnet_b0", "convnext_tiny"]


class BinaryCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout_p: float = 0.3,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        if freeze_backbone:
            for parameter in backbone.parameters():
                parameter.requires_grad = False

        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_features, num_classes))
        for parameter in backbone.fc.parameters():
            parameter.requires_grad = True
        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def gradcam_target_layer(self) -> nn.Module:
        return self.model.layer4[-1]

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def parameter_count(self) -> tuple[int, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return total, trainable


class BinaryBackboneClassifier(nn.Module):
    """Unified binary classifier supporting ResNet18, EfficientNet-B0, and ConvNeXt-Tiny."""

    def __init__(
        self,
        arch: BinaryArch = "efficientnet_b0",
        num_classes: int = 2,
        pretrained: bool = True,
        fine_tune_mode: Literal["frozen", "partial", "full"] = "partial",
        dropout_p: float = 0.3,
    ) -> None:
        super().__init__()
        self.arch = arch.lower()
        self.num_classes = num_classes
        self.fine_tune_mode = fine_tune_mode.lower()

        if self.arch == "resnet18":
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet18(weights=weights)
            self._set_backbone_trainable(backbone, [backbone.layer4])
            in_features = backbone.fc.in_features
            backbone.fc = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_features, num_classes))
            self._unfreeze(backbone.fc)
        elif self.arch == "efficientnet_b0":
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.efficientnet_b0(weights=weights)
            self._set_backbone_trainable(backbone, [backbone.features[-2], backbone.features[-1]])
            in_features = backbone.classifier[1].in_features
            backbone.classifier = nn.Sequential(
                nn.Dropout(p=dropout_p),
                nn.Linear(in_features, num_classes),
            )
            self._unfreeze(backbone.classifier)
        elif self.arch == "convnext_tiny":
            weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.convnext_tiny(weights=weights)
            self._set_backbone_trainable(backbone, [backbone.features[-2], backbone.features[-1]])
            in_features = backbone.classifier[2].in_features
            backbone.classifier[2] = nn.Sequential(
                nn.Dropout(p=dropout_p),
                nn.Linear(in_features, num_classes),
            )
            self._unfreeze(backbone.classifier)
        else:
            raise ValueError(f"Unsupported binary architecture: {arch!r}")

        self.model = backbone

    @staticmethod
    def _unfreeze(module: nn.Module) -> None:
        for param in module.parameters():
            param.requires_grad = True

    def _set_backbone_trainable(self, backbone: nn.Module, partial_modules: list[nn.Module]) -> None:
        if self.fine_tune_mode == "full":
            self._unfreeze(backbone)
            return
        for param in backbone.parameters():
            param.requires_grad = False
        if self.fine_tune_mode == "partial":
            for module in partial_modules:
                self._unfreeze(module)
        elif self.fine_tune_mode != "frozen":
            raise ValueError(f"Unsupported fine_tune_mode: {self.fine_tune_mode!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def gradcam_target_layer(self) -> nn.Module:
        if self.arch == "resnet18":
            return self.model.layer4[-1]
        return self.model.features[-1]

    def parameter_groups(
        self,
        backbone_lr: float = 1e-4,
        head_lr: float = 5e-4,
        weight_decay: float = 1e-4,
    ) -> list[dict]:
        head_prefix = "fc." if self.arch == "resnet18" else "classifier."
        backbone_params = [
            p for n, p in self.model.named_parameters() if p.requires_grad and not n.startswith(head_prefix)
        ]
        head_params = [
            p for n, p in self.model.named_parameters() if p.requires_grad and n.startswith(head_prefix)
        ]
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
        return groups
