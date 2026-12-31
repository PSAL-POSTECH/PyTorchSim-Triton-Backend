"""resnet50_conv3x3.py's convolution at the head of layer 2: stride 2, so a tap's pixels are every second one of every
second row of the image's slot. Breaks if they are taken for one run of it, as the pixels of a stride of 1 are."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from resnet50_conv3x3 import spec  # noqa: E402

SPEC = spec(128, 28, stride=2)
