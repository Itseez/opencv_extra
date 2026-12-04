import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
from onnx.reference import ReferenceEvaluator

# STFT cases the conformance tests don't cover. The expected outputs come from the
# ONNX reference implementation.

rng = np.random.default_rng(0)


def save(name, node, inputs, values, initializers, out_shape, out_type):
    y = helper.make_tensor_value_info("y", out_type, out_shape)
    graph = helper.make_graph([node], name, inputs, [y], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], producer_name=name)
    model.ir_version = 8  # the lowest IR version for opset 17, so older runtimes can load it too
    onnx.checker.check_model(model)
    onnx.save(model, "models/" + name + ".onnx")

    feeds = {inp.name: v for inp, v in zip(inputs, values)}
    Y = ReferenceEvaluator(model).run(None, feeds)[0]
    assert list(Y.shape) == out_shape

    for i, v in enumerate(values):
        np.save("data/input_" + name + "_%d.npy" % i, v)
    np.save("data/output_" + name + ".npy", Y)


# Complex signal, batch 2, window and frame_length both given, full spectrum (onesided=0).
# frame_step and frame_length are constants, so the output shape is known when the net is built.
name = "stft_complex_onesided0"
N, L, step, frame = 2, 50, 6, 12
X = rng.standard_normal((N, L, 2)).astype(np.float32)
Win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / frame)).astype(np.float32)
nframes = (L - frame) // step + 1
node = helper.make_node("STFT", ["signal", "frame_step", "window", "frame_length"], ["y"], onesided=0)
save(name, node,
     [helper.make_tensor_value_info("signal", TensorProto.FLOAT, list(X.shape)),
      helper.make_tensor_value_info("window", TensorProto.FLOAT, list(Win.shape))],
     [X, Win],
     [numpy_helper.from_array(np.array(step, dtype=np.int64), "frame_step"),
      numpy_helper.from_array(np.array(frame, dtype=np.int64), "frame_length")],
     [N, nframes, frame, 2], TensorProto.FLOAT)

# Double signal with an odd-length window and an int32 frame_step that is a graph input,
# so the output shape is only known at forward time. onesided is left at its default (1).
name = "stft_double_odd_window"
N, L, step, frame = 3, 40, 4, 9
X = rng.standard_normal((N, L, 1))
Win = rng.uniform(0.5, 1.0, frame)
nframes = (L - frame) // step + 1
node = helper.make_node("STFT", ["signal", "frame_step", "window"], ["y"])
save(name, node,
     [helper.make_tensor_value_info("signal", TensorProto.DOUBLE, list(X.shape)),
      helper.make_tensor_value_info("frame_step", TensorProto.INT32, []),
      helper.make_tensor_value_info("window", TensorProto.DOUBLE, list(Win.shape))],
     [X, np.array(step, dtype=np.int32), Win],
     [],
     [N, nframes, frame // 2 + 1, 2], TensorProto.DOUBLE)

# Complex signal with onesided left at its default (1). ONNX doesn't allow a one-sided
# transform for a complex signal, so loading or running this model has to fail.
# There is no reference output.
name = "stft_complex_onesided_invalid"
N, L, step, frame = 1, 16, 4, 8
node = helper.make_node("STFT", ["signal", "frame_step", "", "frame_length"], ["y"])
graph = helper.make_graph(
    [node], name,
    [helper.make_tensor_value_info("signal", TensorProto.FLOAT, [N, L, 2])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, [N, (L - frame) // step + 1, frame // 2 + 1, 2])],
    [numpy_helper.from_array(np.array(step, dtype=np.int64), "frame_step"),
     numpy_helper.from_array(np.array(frame, dtype=np.int64), "frame_length")])
model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], producer_name=name)
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, "models/" + name + ".onnx")
