import torch
from rpn_head import RPNHead

def test_rpn_head():
    # RPN head expects 256 input channels (from FPN backbone)
    rpn = RPNHead(in_channels=256)
    rpn.eval()

    # Dummy input from backbone level P3 (40x40)
    input_tensor = torch.randn(1, 256, 40, 40)

    with torch.no_grad():
        output = rpn(input_tensor)

    # Expected output: 512 channels, same spatial size
    expected_shape = (1, 512, 40, 40)

    assert output.shape == expected_shape, f"Expected shape {expected_shape}, got {output.shape}"
    print(f"RPN Head output shape: {output.shape} - OK")
    print("RPN Head test passed!")

if __name__ == "__main__":
    test_rpn_head()
