"""ResNet18 architecture used by the binary image classifier."""

import torch
from torch import nn
from torchvision import models
from torchvision.models import ResNet18_Weights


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

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def parameter_count(self) -> tuple[int, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return total, trainable
