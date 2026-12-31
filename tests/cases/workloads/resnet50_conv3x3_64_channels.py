"""resnet50_conv3x3.py's convolution in layer 1's form: 64 input channels, half the lanes, and 28 pixels a row, a whole
tile's. Breaks if the lanes past a tap's 64 are summed, or if a tap reads past the image's last column."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet50_conv3x3 import spec  # noqa: E402

SPEC = spec(64, 28, expect_ir={"2-target-independent.mlir": {
    "pytorchsim.transfer": 0, "linalg.generic": 0, "pytorchsim.dot": 8, "pytorchsim.fused_dot": 1}})
