# Depthwise QDQ convs wide enough for whole 8-pixel blocks inside the image, and one 1-row conv.
# References come from ONNX Runtime.
# Usage: python generate_onnx_models_int8_conv_arm.py   (run from testdata/dnn/onnx)
import os
import numpy as np
import onnx
import onnxruntime as rt
from onnx import helper as h, TensorProto as TP, numpy_helper as nh
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantType, QuantFormat

rng = np.random.default_rng(31135)


class Reader(CalibrationDataReader):
    def __init__(self, shape):
        self.data = iter([{"x": rng.uniform(-1, 1, shape).astype(np.float32)} for _ in range(8)])

    def get_next(self):
        return next(self.data, None)


def dw_conv(c, k, stride, pad, shape):
    w = (rng.standard_normal([c, 1, k[0], k[1]]) * 0.3).astype(np.float32)
    b = (rng.standard_normal([c]) * 0.1).astype(np.float32)
    nodes = [h.make_node("Conv", ["x", "w", "b"], ["c"], kernel_shape=k, strides=[stride] * 2,
                         pads=[pad[0], pad[1], pad[0], pad[1]], group=c),
             h.make_node("Relu", ["c"], ["y"])]
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", TP.FLOAT, shape)],
                     [h.make_tensor_value_info("y", TP.FLOAT, None)], [nh.from_array(w, "w"), nh.from_array(b, "b")])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 7
    return m


def quantized(name, model, shape, act=QuantType.QUInt8):
    tmp = os.path.join("models", "dummy_" + name + ".onnx")
    path = os.path.join("models", name + ".onnx")
    onnx.save(model, tmp)
    quantize_static(tmp, path, Reader(shape), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=act, weight_type=QuantType.QInt8)
    os.remove(tmp)
    x = rng.uniform(-1, 1, shape).astype(np.float32)
    y = rt.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.save(os.path.join("data", "input_" + name), x)
    np.save(os.path.join("data", "output_" + name), np.ascontiguousarray(y))
    print(name, x.shape, "->", y.shape)


# 20 channels: two full blocks of 8 and a tail of 4.
quantized("quantized_dw_conv_wide_k3s1", dw_conv(20, [3, 3], 1, [1, 1], [1, 20, 9, 29]), [1, 20, 9, 29])
quantized("quantized_dw_conv_wide_k3s1_s8", dw_conv(20, [3, 3], 1, [1, 1], [1, 20, 9, 29]), [1, 20, 9, 29],
          act=QuantType.QInt8)
quantized("quantized_dw_conv_wide_k5s2", dw_conv(20, [5, 5], 2, [2, 2], [1, 20, 9, 37]), [1, 20, 9, 37])
# One row, so the work is split inside the row.
quantized("quantized_dw_conv_row_k1x3", dw_conv(16, [1, 3], 1, [0, 1], [1, 16, 1, 67]), [1, 16, 1, 67])
