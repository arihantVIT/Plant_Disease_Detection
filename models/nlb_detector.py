import torch
import torch.nn as nn
from models.backbone import ResNetFPNBackbone
from models.rpn_head import RPNHead
from models.transmission_module import TransmissionModule
from models.detection_head import DetectionHead

class NLBDetector(nn.Module):
    """
    Full Northern Maize Leaf Blight Detector.
    Components: ResNet-101 (FPN) -> RPN Heads -> Transmission Module -> Detection Heads.
    """
    def __init__(self, num_anchors=12):
        super().__init__()
        # Backbone (P3-P6)
        self.backbone = ResNetFPNBackbone()

        # RPN Heads (Shared weights)
        self.rpn_head = RPNHead(in_channels=256, num_anchors=num_anchors)

        # Transmission Module (for each pyramid level fusion)
        self.tm = TransmissionModule(in_channels=512, out_channels=256)

        # Detection Heads (Shared weights across levels)
        self.detection_head = DetectionHead(in_channels=256, num_anchors=num_anchors)

    def forward(self, x):
        # 1. Feature Extraction
        pyramid = self.backbone(x)  # [P3, P4, P5, P6]

        # 2. RPN Processing: P_i -> Features_i
        # Paper architecture lists shared convs across all pyramid levels
        features = [self.rpn_head(p) for p in pyramid]

        # 3. Transmission Module: Fusion of P6 down to P3
        # Features: [F3, F4, F5, F6] where F_i is 512-ch
        # Transmission modules:
        # TM3: lower=F3, higher=F4
        # TM4: lower=F4, higher=F5
        # TM5: lower=F5, higher=F6
        # TM6: lower=F6, higher=None

        fused = []
        # Fused 6
        fused_6 = self.tm(features[3], None)
        # Fused 5
        fused_5 = self.tm(features[2], features[3])
        # Fused 4
        fused_4 = self.tm(features[1], features[2])
        # Fused 3
        fused_3 = self.tm(features[0], features[1])

        fused_list = [fused_3, fused_4, fused_5, fused_6]

        # 4. Detection Head: shared across fused pyramid levels
        outputs = []
        for feat in fused_list:
            cls_logits, bbox_deltas = self.detection_head(feat)
            outputs.append((cls_logits, bbox_deltas))

        return outputs
