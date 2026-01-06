import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

# ----- CBAM 注意力模块 -----
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = self.ca(x) * x
        out = self.sa(out) * out
        return out

# ----- Spatial Pyramid Pooling -----
class SpatialPyramidPooling(nn.Module):
    def __init__(self, pool_sizes=[1, 2, 4]):
        super(SpatialPyramidPooling, self).__init__()
        self.pool_sizes = pool_sizes

    def forward(self, x):
        features = [x]
        for size in self.pool_sizes:
            pooled = F.adaptive_avg_pool2d(x, output_size=(size, size))
            upsampled = F.interpolate(pooled, size=x.size()[2:], mode='bilinear', align_corners=True)
            features.append(upsampled)
        out = torch.cat(features, dim=1)
        return out

# ----- MultiModalResNet18 with CBAM + SPP -----
class MultiModalResNet18_AttnSPP(nn.Module):
    def __init__(self, num_classes=2):
        super(MultiModalResNet18_AttnSPP, self).__init__()
        self.backbone_c = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.backbone_d = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.backbone_c = nn.Sequential(*list(self.backbone_c.children())[:-2])
        self.backbone_d = nn.Sequential(*list(self.backbone_d.children())[:-2])

        self.cbam = CBAM(512)
        self.spp = SpatialPyramidPooling(pool_sizes=[1, 2, 4])
        self.spp_out_channels = 512 * 4

        self.fc = nn.Sequential(
            nn.Conv2d(self.spp_out_channels * 2, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, img_c, img_d):
        f_c = self.backbone_c(img_c)
        f_d = self.backbone_d(img_d)
        f_c = self.cbam(f_c)
        f_d = self.cbam(f_d)
        f_c = self.spp(f_c)
        f_d = self.spp(f_d)
        fused = torch.cat([f_c, f_d], dim=1)
        out = self.fc(fused)
        out = out.view(out.size(0), -1)
        logits = self.classifier(out)
        return logits
