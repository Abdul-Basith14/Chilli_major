"""ResNet18 architecture used by the 19-class image classifier."""

from typing import Optional

import torch
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights


class MulticlassCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 19,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        fine_tune_mode: Optional[str] = None,
        dropout_p: float = 0.3,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        if fine_tune_mode is None:
            fine_tune_mode = "frozen" if freeze_backbone else "full"
        fine_tune_mode = fine_tune_mode.lower()
        if fine_tune_mode not in {"frozen", "partial", "full"}:
            raise ValueError(
                f"Invalid fine_tune_mode {fine_tune_mode!r}. "
                "Must be 'frozen', 'partial', or 'full'."
            )

        for parameter in backbone.parameters():
            parameter.requires_grad = False
        if fine_tune_mode == "full":
            for parameter in backbone.parameters():
                parameter.requires_grad = True
        elif fine_tune_mode == "partial":
            for parameter in backbone.layer4.parameters():
                parameter.requires_grad = True

        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_features, num_classes))
        for parameter in backbone.fc.parameters():
            parameter.requires_grad = True
        self.model = backbone
        self.num_classes = num_classes
        self.fine_tune_mode = fine_tune_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def get_parameter_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float = 0.0001,
    ) -> list[dict]:
        backbone_parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad and not name.startswith("fc.")
        ]
        head_parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad and name.startswith("fc.")
        ]
        groups = []
        if backbone_parameters:
            groups.append(
                {"params": backbone_parameters, "lr": backbone_lr, "weight_decay": weight_decay}
            )
        groups.append({"params": head_parameters, "lr": head_lr, "weight_decay": weight_decay})
        return groups

    def parameter_count(self) -> tuple[int, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return total, trainable
