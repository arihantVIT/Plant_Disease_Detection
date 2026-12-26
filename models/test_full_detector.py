import torch
from models.nlb_detector import NLBDetector

def test_full_detector():
    model = NLBDetector()
    model.eval()

    # Input batch size 1, 3 channels, 320x320
    x = torch.randn(1, 3, 320, 320)

    with torch.no_grad():
        outputs = model(x)

    assert len(outputs) == 4, "Should have 4 outputs for 4 pyramid levels"

    # Check shapes for 320x320
    # Expected: P3: 40x40, P4: 20x20, P5: 10x10, P6: 5x5
    expected_shapes = [(40, 40), (20, 20), (10, 10), (5, 5)]

    for i, (cls_logits, bbox_deltas) in enumerate(outputs):
        h, w = expected_shapes[i]
        assert cls_logits.shape == (1, 24, h, w), f"Level {i} cls shape mismatch: {cls_logits.shape}"
        assert bbox_deltas.shape == (1, 48, h, w), f"Level {i} reg shape mismatch: {bbox_deltas.shape}"
        print(f"Level {i} output shape {cls_logits.shape} - OK")

    print("Full detector forward pass test passed!")

if __name__ == "__main__":
    test_full_detector()
