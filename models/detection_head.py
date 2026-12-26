import torch
import torch.nn as nn

class DetectionHead(nn.Module):
    """
    4-layer shared detection head for each level's fused feature map.
    Outputs classification (12 anchors × 2 classes) and regression (12 anchors × 4 deltas)
    predictions.
    """
    def __init__(self, in_channels=256, num_anchors=12):
        super().__init__()
        # 4 consecutive 3×3 convs
        self.conv1 = nn.Conv2d(in_channels, 256, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        # Classification head: (12 anchors × 2 classes) per spatial loc
        self.cls = nn.Conv2d(256, num_anchors * 2, kernel_size=1)
        # Regression head: (12 anchors × 4 deltas) per spatial loc
        self.reg = nn.Conv2d(256, num_anchors * 4, kernel_size=1)

    def forward(self, x):
        # Four 3×3 convs + ReLU
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        # Class and bbox delta predictions
        cls_logits = self.cls(x)  # Shape: [N, 24, Hi, Wi] (12 anchors × 2 classes)
        bbox_deltas = self.reg(x) # Shape: [N, 48, Hi, Wi] (12 anchors × 4 deltas)
        return cls_logits, bbox_deltas
