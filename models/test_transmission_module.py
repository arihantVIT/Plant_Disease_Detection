import torch
from backbone import ResNetFPNBackbone
from rpn_head import RPNHead
from transmission_module import TransmissionModule

def test_workflow():
    # Initialize components
    backbone = ResNetFPNBackbone(pretrained=False)
    rpn = RPNHead(in_channels=256)
    tm = TransmissionModule(in_channels=512, out_channels=256)
    backbone.eval()
    rpn.eval()
    tm.eval()

    # Dummy input image (320x320)
    img = torch.randn(1, 3, 320, 320)

    # Forward through backbone → get P3‑P6 (256‑channel each)
    with torch.no_grad():
        p_feats = backbone(img)  # list of 4 tensors: P3,P4,P5,P6 (256 ch)
        # Pass each through RPN head (produces 512‑channel features)
        rpn_feats = [rpn(f) for f in p_feats]
        # Apply Transmission Module across adjacent levels
        # P3 fused with P4, P4 fused with P5, P5 fused with P6, P6 alone
        fused = []
        for i in range(len(rpn_feats)-1):
            fused.append(tm(rpn_feats[i], rpn_feats[i+1]))
        fused.append(tm(rpn_feats[-1], None))  # top level P6

        # Verify output shapes: each fused map should be (1, 256, H, W)
        expected_shapes = [
            (1, 256, 40, 40),  # P3 fused (from 40x40)
            (1, 256, 20, 20),  # P4 fused
            (1, 256, 10, 10),  # P5 fused
            (1, 256, 5, 5)     # P6 fused (no upsample)
        ]
        for i, (feat, exp) in enumerate(zip(fused, expected_shapes)):
            assert feat.shape == exp, f"Level {i} shape mismatch: expected {exp}, got {feat.shape}"
            print(f"Fused level {i} shape {feat.shape} – OK")

    print("Full backbone → RPN → Transmission Module workflow test passed!")

if __name__ == "__main__":
    test_workflow()
