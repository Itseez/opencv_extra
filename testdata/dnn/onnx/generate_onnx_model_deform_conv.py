import numpy as np
import onnx
from onnx import helper, TensorProto
from onnx.reference import ReferenceEvaluator

# DeformConv cases the conformance tests don't cover. The expected outputs come from the
# ONNX reference implementation.

rng = np.random.default_rng(0)


def out_size(i, k, s, d, p0, p1):
    return (i + p0 + p1 - ((k - 1) * d + 1)) // s + 1


def save(name, nodes, inputs, values, out_shape):
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, out_shape)
    graph = helper.make_graph(nodes, name, inputs, [y])
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 19)], producer_name=name)
    model.ir_version = 9  # the lowest IR version for opset 19, so older runtimes can load it too
    onnx.checker.check_model(model)
    onnx.save(model, "models/" + name + ".onnx")

    feeds = {inp.name: v for inp, v in zip(inputs, values)}
    Y = ReferenceEvaluator(model).run(None, feeds)[0].astype(np.float32)
    assert list(Y.shape) == out_shape

    for i, v in enumerate(values):
        np.save("data/input_" + name + "_%d.npy" % i, v)
    np.save("data/output_" + name + ".npy", Y)


def vi(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


# group 2, offset_group 2, batch 2, non-unit strides and dilations, asymmetric pads, with bias.
# Offsets go up to +-3 pixels, so some samples fall partly or fully outside the image.
name = "deform_conv_groups_stride_dilation"
N, C, H, W, oC, kh, kw = 2, 4, 7, 8, 6, 3, 3
group, offset_group = 2, 2
strides, dilations, pads = [2, 1], [1, 2], [1, 2, 0, 1]
oH = out_size(H, kh, strides[0], dilations[0], pads[0], pads[2])
oW = out_size(W, kw, strides[1], dilations[1], pads[1], pads[3])
X = rng.standard_normal((N, C, H, W)).astype(np.float32)
Wt = rng.standard_normal((oC, C // group, kh, kw)).astype(np.float32)
Off = (rng.standard_normal((N, offset_group * kh * kw * 2, oH, oW)) * 1.5).clip(-3, 3).astype(np.float32)
B = rng.standard_normal((oC,)).astype(np.float32)
node = helper.make_node("DeformConv", ["x", "w", "offset", "b"], ["y"], kernel_shape=[kh, kw],
                        group=group, offset_group=offset_group, strides=strides, dilations=dilations, pads=pads)
save(name, [node],
     [vi("x", list(X.shape)), vi("w", list(Wt.shape)), vi("offset", list(Off.shape)), vi("b", list(B.shape))],
     [X, Wt, Off, B], [N, oC, oH, oW])

# Non-square kernel with a mask and no bias (empty B input).
name = "deform_conv_mask_no_bias"
N, C, H, W, oC, kh, kw = 1, 3, 5, 6, 2, 2, 3
pads = [0, 1, 1, 0]
oH = out_size(H, kh, 1, 1, pads[0], pads[2])
oW = out_size(W, kw, 1, 1, pads[1], pads[3])
X = rng.standard_normal((N, C, H, W)).astype(np.float32)
Wt = rng.standard_normal((oC, C, kh, kw)).astype(np.float32)
Off = (rng.standard_normal((N, kh * kw * 2, oH, oW)) * 1.5).clip(-3, 3).astype(np.float32)
M = rng.uniform(0, 1, (N, kh * kw, oH, oW)).astype(np.float32)
node = helper.make_node("DeformConv", ["x", "w", "offset", "", "mask"], ["y"], kernel_shape=[kh, kw], pads=pads)
save(name, [node],
     [vi("x", list(X.shape)), vi("w", list(Wt.shape)), vi("offset", list(Off.shape)), vi("mask", list(M.shape))],
     [X, Wt, Off, M], [N, oC, oH, oW])
