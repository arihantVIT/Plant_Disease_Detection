import torch
import torch.nn as nn
import torchvision
from torchvision.models.resnet import ResNet101_Weights

class ResNetFPNBackbone(nn.Module):
    """
    ResNet-101 backbone with FPN-like feature extraction.
    Outputs feature maps P3, P4, P5, P6.
    """
    def __init__(self, pretrained=True, out_channels=256):
        super().__init__()
        # Load ResNet-101
        weights = ResNet101_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = torchvision.models.resnet101(weights=weights)

        # Extract layers
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1  # stride 4
        self.layer2 = resnet.layer2  # stride 8 (P3)
        self.layer3 = resnet.layer3  # stride 16 (P4)
        self.layer4 = resnet.layer4  # stride 32 (P5)

        # P6 via stride-2 conv on C5 (layer4)
        self.p6_conv = nn.Conv2d(2048, 2048, kernel_size=3, stride=2, padding=1)

        # Adaptation layers to 256 channels (as per config/SPEC)
        self.adapter3 = nn.Conv2d(512, out_channels, kernel_size=1)
        self.adapter4 = nn.Conv2d(1024, out_channels, kernel_size=1)
        self.adapter5 = nn.Conv2d(2048, out_channels, kernel_size=1)
        self.adapter6 = nn.Conv2d(2048, out_channels, kernel_size=1)

    def forward(self, x):
        # Base layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        c1 = self.layer1(x)
        c2 = self.layer2(c1)  # Stride 8
        c3 = self.layer3(c2)  # Stride 16
        c4 = self.layer4(c3)  # Stride 32

        p6 = self.p6_conv(c4) # Stride 64

        # Apply adapters
        p3 = self.adapter3(c2)
        p4 = self.adapter4(c3)
        p5 = self.adapter5(c4)
        p6 = self.adapter6(p6)

        return [p3, p4, p5, p6]
