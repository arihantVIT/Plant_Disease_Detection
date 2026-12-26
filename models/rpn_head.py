import torch
import torch.nn as nn

class RPNHead(nn.Module):
    """
    RPN Head implementing the paper's 7-layer architecture.
    Shared weights across all feature map levels.
    """
    def __init__(self, in_channels=256, num_anchors=12):
        super().__init__()

        # Paper architecture: [1024, 1024, 256, 512, 512, 512, 512]
        # Convs: [3, 1, 1, 1, 1, 1, 1]
        self.conv1 = nn.Conv2d(in_channels, 1024, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(1024, 1024, kernel_size=1)
        self.conv3 = nn.Conv2d(1024, 256, kernel_size=1)
        self.conv4 = nn.Conv2d(256, 512, kernel_size=1)
        self.conv5 = nn.Conv2d(512, 512, kernel_size=1)
        self.conv6 = nn.Conv2d(512, 512, kernel_size=1)
        self.conv7 = nn.Conv2d(512, 512, kernel_size=1)

        self.relu = nn.ReLU(inplace=True)

        # Final output feature channel is 512 (as per spec)
        # Note: The detection head/transmission module will consume these 512-ch features

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.relu(self.conv4(x))
        x = self.relu(self.conv5(x))
        x = self.relu(self.conv6(x))
        x = self.relu(self.conv7(x))
        return x
