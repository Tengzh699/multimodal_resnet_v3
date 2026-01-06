import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class SPP(nn.Module):
    def __init__(self, pool_sizes=(1, 2, 4)):
        super().__init__()
        self.pool_sizes = pool_sizes

    def forward(self, x):
        b, c, _, _ = x.size()
        outputs = []
        for size in self.pool_sizes:
            pool = nn.AdaptiveMaxPool2d((size, size))
            pooled = pool(x)
            outputs.append(pooled.view(b, -1))
        return torch.cat(outputs, dim=1)

class ResNet18_SPP(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        self.features = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )

        self.spp = SPP(pool_sizes=(1, 2, 4))

        spp_out_dim = 512 * (1*1 + 2*2 + 4*4)
        self.fc = nn.Linear(spp_out_dim, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.spp(x)
        return self.fc(x)
