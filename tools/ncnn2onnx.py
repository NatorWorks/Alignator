"""Wandelt das kleine Himmelsmodell (ncnn, MIT, xiongzhu666) nach ONNX um.

Aufruf: python3 ncnn2onnx.py modell.param modell.bin ausgabe.onnx
"""
import struct
import sys

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper


def convert(param, binfile, out, size=384):
    lines = open(param).read().split("\n")[2:]
    data = open(binfile, "rb").read()
    pos = 0
    nodes, inits, channels, outputs = [], [], {}, []
    for line in filter(None, (x.split() for x in lines)):
        kind, name, ni, no = line[0], line[1], int(line[2]), int(line[3])
        ins, outs = line[4:4 + ni], line[4 + ni:4 + ni + no]
        p = {int(k): float(v) for k, v in (x.split("=") for x in line[4 + ni + no:])}
        if kind == "Input":
            channels[outs[0]] = 3
        elif kind == "Convolution":
            n, k, nw = int(p[0]), int(p[1]), int(p[6])
            cin = nw // (n * k * k)
            flag = struct.unpack_from("<I", data, pos)[0]
            pos += 4
            if flag == 0x01306B47:
                w = np.frombuffer(data, "<f2", nw, pos).astype(np.float32)
                pos += (nw * 2 + 3) // 4 * 4
            elif flag == 0:
                w = np.frombuffer(data, "<f4", nw, pos).copy()
                pos += nw * 4
            else:
                raise ValueError(f"unbekanntes Gewichtsformat {flag:#x}")
            wname = [name + "_w"]
            inits.append(numpy_helper.from_array(w.reshape(n, cin, k, k), wname[0]))
            if p.get(5):
                inits.append(numpy_helper.from_array(
                    np.frombuffer(data, "<f4", n, pos).copy(), name + "_b"))
                wname.append(name + "_b")
                pos += n * 4
            act = int(p.get(9, 0))
            if act not in (0, 1, 4):  # keine, ReLU, Sigmoid
                raise ValueError("unbekannte Aktivierung")
            target = name + "_conv" if act else outs[0]
            pad, stride, dil = int(p.get(4, 0)), int(p.get(3, 1)), int(p.get(2, 1))
            nodes.append(helper.make_node("Conv", [ins[0]] + wname, [target], kernel_shape=[k, k],
                                          pads=[pad] * 4, strides=[stride] * 2,
                                          dilations=[dil] * 2))
            if act:
                nodes.append(helper.make_node("Relu" if act == 1 else "Sigmoid", [target], [outs[0]]))
                if act == 4:
                    outputs.append(outs[0])
            channels[outs[0]] = n
        elif kind == "Split":
            for o in outs:
                nodes.append(helper.make_node("Identity", ins, [o]))
                channels[o] = channels[ins[0]]
        elif kind == "Pooling":
            assert p.get(0, 0) == 0
            k, s = int(p[1]), int(p.get(2, 1))
            nodes.append(helper.make_node("MaxPool", ins, outs, kernel_shape=[k, k],
                                          strides=[s, s], ceil_mode=1))
            channels[outs[0]] = channels[ins[0]]
        elif kind == "Interp":
            assert p[0] == 2
            sizes = name + "_size"
            inits.append(numpy_helper.from_array(
                np.array([1, channels[ins[0]], int(p[3]), int(p[4])], np.int64), sizes))
            nodes.append(helper.make_node("Resize", [ins[0], "", "", sizes], outs, mode="linear",
                                          coordinate_transformation_mode="half_pixel"))
            channels[outs[0]] = channels[ins[0]]
        elif kind == "Concat":
            nodes.append(helper.make_node("Concat", ins, outs, axis=1))
            channels[outs[0]] = sum(channels[i] for i in ins)
        elif kind == "BinaryOp":
            assert p.get(0, 0) == 0
            nodes.append(helper.make_node("Add", ins, outs))
            channels[outs[0]] = channels[ins[0]]
        elif kind == "Sigmoid":
            nodes.append(helper.make_node("Sigmoid", ins, outs))
            channels[outs[0]] = channels[ins[0]]
            outputs.append(outs[0])
        else:
            raise ValueError("unbekannte Schicht " + kind)
    assert pos == len(data), (pos, len(data))
    final = "1959" if "1959" in outputs else outputs[0]
    graph = helper.make_graph(
        nodes, "skyseg", [helper.make_tensor_value_info("input.1", T.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info(final, T.FLOAT, [1, 1, size, size])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, out)


if __name__ == "__main__":
    convert(*sys.argv[1:4])
