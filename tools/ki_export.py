"""Schreibt die trainierten Gewichte als ONNX und NPZ: ki_export.py gewichte.npz alignator/models"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper

with np.load(sys.argv[1]) as f:
    layers = [(f[f"w{i}"].astype(np.float32), f[f"b{i}"].astype(np.float32)) for i in range(len(f.files) // 2)]
nodes, inits, name = [], [], "x"
for i, (w, b) in enumerate(layers):
    inits += [numpy_helper.from_array(np.ascontiguousarray(w.transpose(3, 2, 0, 1)), f"w{i}"),
              numpy_helper.from_array(b, f"b{i}")]
    last = i == len(layers) - 1
    nodes.append(helper.make_node("Conv", [name, f"w{i}", f"b{i}"], ["y" if last else f"c{i}"],
                                  kernel_shape=[3, 3], pads=[1] * 4))
    if not last:
        nodes.append(helper.make_node("LeakyRelu", [f"c{i}"], [f"r{i}"], alpha=0.1))
        name = f"r{i}"
shape = [1, 12, "h", "w"]
graph = helper.make_graph(nodes, "entrauschen", [helper.make_tensor_value_info("x", T.FLOAT, shape)],
                          [helper.make_tensor_value_info("y", T.FLOAT, shape)], inits)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, os.path.join(sys.argv[2], "entrauschen.onnx"))
np.savez_compressed(os.path.join(sys.argv[2], "entrauschen.npz"),
                    **{f"w{i}": w for i, (w, _) in enumerate(layers)}, **{f"b{i}": b for i, (_, b) in enumerate(layers)})
