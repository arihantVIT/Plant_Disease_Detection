import torch
import torch.nn as nn

class TransmissionModule(nn.Module):
    """
    Implements the paper's transmission (feature‑fusion) module.
    For each adjacent pair of pyramid levels (P_i, P_{i+1}) it:
      1. Applies two 3×3 convs (256 channels) to the lower‑level feature.
      2. Upsamples the higher‑level feature with a 4×4 deconv (stride=2, padding=1).
      3. Adds the two paths element‑wise.
      4. Passes the sum through a final 3×3 conv (256 channels).
    The topmost level (P6) has no higher‑level input; it is processed only
    by the lower‑path convs (i.e., a single 3×3 conv).
    """
    def __init__(self, in_channels=512, out_channels=256):
        super().__init__()
        # Lower path: two 3×3 convs
        self.lower_conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.lower_conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        # Higher path: 4×4 deconv (upsample 2×)
        self.deconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
        # Fusion conv after element‑wise sum
        self.fusion_conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, lower_feat, higher_feat=None):
        """
        lower_feat : Tensor from the lower pyramid level (e.g., P3, P4, P5)
        higher_feat: Tensor from the next higher level (e.g., P4, P5, P6) or None for P6.
        Returns the fused feature map (out_channels channels).
        """
        # Lower path – two convs + ReLU
        lower = self.relu(self.lower_conv1(lower_feat))
        lower = self.relu(self.lower_conv2(lower))
        if higher_feat is None:
            # Top level (P6) – no higher input, just return lower path output
            return lower
        # Higher path – deconvolution + ReLU
        higher = self.relu(self.deconv(higher_feat))
        # Element‑wise sum and final fusion conv
        fused = lower + higher
        fused = self.relu(self.fusion_conv(fused))
        return fused
