"""resnet50_conv3x3.py's convolution in layer 1's form: 64 input channels, half the lanes, so two taps go side by side
on them and the first alone, and 28 pixels a row, a whole tile's, so a tap reads the image where it lies, zeros around
it. Breaks if a tap's lanes read another's pixels, if the lanes past the first tap's 64 are summed, or if a tap's pixels
are copied but for the lanes."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet50_conv3x3 import spec  # noqa: E402

SPEC = spec(64, 28, expect_ir={"2-target-independent.mlir": {
    "pytorchsim.transfer": 0, "linalg.generic": 0, "pytorchsim.dot": 8, "pytorchsim.fused_dot": 1,
    "pytorchsim.padded_view": 8}})
