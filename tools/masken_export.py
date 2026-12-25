"""Wandelt die Gewichte aus masken_training.py in ONNX um (fester Eingang 512x512, 8 Kanäle).

python3 tools/masken_export.py gewichte.pt alignator/models/vordergrund.onnx
"""
import sys

import cv2
import numpy as np
import torch

from masken_training import Net


class Ready(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.sigmoid(self.net(x))


net = Net()
net.load_state_dict(torch.load(sys.argv[1]))
net = Ready(net).eval()
x = torch.rand(1, 8, 512, 512) * 2 - 1
torch.onnx.export(net, x, sys.argv[2], opset_version=11, dynamo=False, input_names=["bild"], output_names=["himmel"])
check = cv2.dnn.readNetFromONNX(sys.argv[2])
check.setInput(x.numpy())
print("Abweichung", np.abs(check.forward() - net(x).detach().numpy()).max())
