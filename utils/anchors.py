import torch
import math

class AnchorGenerator:
    """
    Anchor generator implementing the paper's scheme:
    - 4 feature levels (strides: 8, 16, 32, 64)
    - 12 anchors per spatial location: 4 scales × 3 aspect ratios
      - Scales: [32, 64, 128, 256] (FPN-adapted from paper's absolute [20, 40, 80, 160])
      - Ratios: [1:1, 1:2, 2:1] ([1.0, 0.5, 2.0])
    """
    def __init__(self, scales=(32, 64, 128, 256), ratios=(1.0, 0.5, 2.0), strides=(8, 16, 32, 64)):
        self.scales = scales
        self.ratios = ratios
        self.strides = strides

        # Pre-compute base anchors for each scale and ratio
        self.base_anchors = self._generate_base_anchors()

    def _generate_base_anchors(self):
        base_anchors = []
        for scale in self.scales:
            for ratio in self.ratios:
                # ratio = w / h => w = scale * sqrt(ratio), h = scale / sqrt(ratio)
                w = scale * math.sqrt(ratio)
                h = scale / math.sqrt(ratio)
                # Center at (0, 0)
                anchor = [-0.5 * w, -0.5 * h, 0.5 * w, 0.5 * h]
                base_anchors.append(anchor)
        return torch.tensor(base_anchors, dtype=torch.float32)

    def _grid_anchors(self, grid_height, grid_width, stride, device):
        """
        Generate anchors for a single feature map of size (grid_height, grid_width).
        """
        base_anchors = self.base_anchors.to(device)
        num_anchors = len(base_anchors)

        # Shift x, y coordinates
        shift_x = torch.arange(0, grid_width, device=device, dtype=torch.float32) * stride
        shift_y = torch.arange(0, grid_height, device=device, dtype=torch.float32) * stride

        # Meshgrid
        shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing='ij')
        shift_x = shift_x.reshape(-1)
        shift_y = shift_y.reshape(-1)

        # shifts: [K, 4] where K = grid_height * grid_width
        shifts = torch.stack((shift_x, shift_y, shift_x, shift_y), dim=1)

        # Broadcast add: [K, 1, 4] + [1, num_anchors, 4] = [K, num_anchors, 4] -> [K * num_anchors, 4]
        anchors = shifts[:, None, :] + base_anchors[None, :, :]
        anchors = anchors.reshape(-1, 4)
        return anchors

    def forward(self, feature_maps):
        """
        Generate anchors for all feature map levels.
        feature_maps: list of feature tensors [P3, P4, P5, P6]
        Returns: list of anchor tensors per level, each of shape (H * W * num_anchors, 4)
        """
        all_anchors = []
        for level_idx, fmap in enumerate(feature_maps):
            device = fmap.device
            grid_height, grid_width = fmap.shape[-2], fmap.shape[-1]
            stride = self.strides[level_idx]

            anchors_level = self._grid_anchors(grid_height, grid_width, stride, device)
            all_anchors.append(anchors_level)

        return all_anchors
