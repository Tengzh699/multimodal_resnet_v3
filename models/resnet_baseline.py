from torchvision.models import resnet18, ResNet18_Weights
import torch.nn as nn


class ResNet18_Baseline(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = resnet18(weights=weights)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)
