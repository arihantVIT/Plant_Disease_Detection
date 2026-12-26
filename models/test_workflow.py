import torch
from backbone import ResNetFPNBackbone
from rpn_head import RPNHead
from transmission_module import TransmissionModule
from detection_head import DetectionHead

def test_workflow():
    # Initialize components
    backbone = ResNetFPNBackbone(pretrained=False)
    rpn = RPNHead(in_channels=256)
    tm = TransmissionModule(in_channels=512, out_channels=256)
    det_head = DetectionHead(in_channels=256)
    backbone.eval()
    rpn.eval()
    tm.eval()
    det_head.eval()

    # Dummy input image (320x320)
    img = torch.randn(1, 3, 320, 320)

    # Forward through full pipeline
    with torch.no_grad():
        # Backbone → P3-P6 (256ch)
        p_feats = backbone(img)
        # RPN Head → 512ch features
        rpn_feats = [rpn(f) for f in p_feats]
        # Transmission Module → fused 256ch features
        fused_feats = []
        for i in range(len(rpn_feats)-1):
            fused_feats.append(tm(rpn_feats[i], rpn_feats[i+1]))
        fused_feats.append(tm(rpn_feats[-1], None))  # P6
        # Detection Head → cls_logits + bbox_deltas
        outputs = []
        for f in fused_feats:
            outputs.append(det_head(f))
        cls_logits_batch, bbox_deltas_batch = list(zip(*outputs))

        # Verify output shapes
        expected_shapes = [
            # Fused feat shapes: (256, 40, 40), (256, 20, 20), etc.
            # Detection Head output for each level:
            #   cls: (1, 12*2, H, W) = (24, H, W)
            #   reg: (1, 12*4, H, W) = (48, H, W)
            # 40x40: H=40, W=40
            ( (1, 24, 40, 40), (1, 48, 40, 40) ),
            # 20x20: H=20, W=20
            ( (1, 24, 20, 20), (1, 48, 20, 20) ),
            # 10x10: H=10, W=10
            ( (1, 24, 10, 10), (1, 48, 10, 10) ),
            # 5x5: H=5, W=5
            ( (1, 24, 5, 5), (1, 48, 5, 5) )
        ]
        # Check cls_logits shapes
        for i, (cls, exp) in enumerate(zip(cls_logits_batch, [e[0] for e in expected_shapes])):
            assert cls.shape == exp, f"CLS Level {i} shape mismatch: expected {exp}, got {cls.shape}"
            print(f"CLS shape level {i}: {cls.shape} - OK")
        # Check bbox_deltas shapes
        for i, (reg, exp) in enumerate(zip(bbox_deltas_batch, [e[1] for e in expected_shapes])):
            assert reg.shape == exp, f"REG Level {i} shape mismatch: expected {exp}, got {reg.shape}"
            print(f"REG shape level {i}: {reg.shape} - OK")

    print("Full workflow test (up to detection head) passed!")

if __name__ == "__main__":
    test_workflow()
