import torch
from backbone import ResNetFPNBackbone

def test_backbone():
    # Initialize backbone
    backbone = ResNetFPNBackbone(pretrained=False)
    backbone.eval()

    # Create dummy input: 1 batch, 3 channels, 320x320
    input_tensor = torch.randn(1, 3, 320, 320)

    with torch.no_grad():
        features = backbone(input_tensor)

    # Expected: 4 feature maps
    assert len(features) == 4, f"Expected 4 feature maps, got {len(features)}"

    # Expected sizes (for 320x320 input):
    # P3 (stride 8): 40x40
    # P4 (stride 16): 20x20
    # P5 (stride 32): 10x10
    # P6 (stride 64): 5x5
    expected_shapes = [(1, 256, 40, 40), (1, 256, 20, 20), (1, 256, 10, 10), (1, 256, 5, 5)]

    for i, (feat, shape) in enumerate(zip(features, expected_shapes)):
        assert feat.shape == shape, f"Level P{i+3} shape mismatch: expected {shape}, got {feat.shape}"
        print(f"Level P{i+3} shape: {feat.shape} - OK")

    print("Backbone test passed!")

if __name__ == "__main__":
    test_backbone()
