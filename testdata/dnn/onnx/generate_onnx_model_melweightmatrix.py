import numpy as np
import onnx
from onnx import helper, TensorProto
from onnx.reference import ReferenceEvaluator

# MelWeightMatrix cases the conformance test doesn't cover: test_melweightmatrix only produces
# 0/1 weights, so these use settings where the filters have fractional slopes. The expected
# outputs come from the ONNX reference implementation.
#
# Run from testdata/dnn/onnx. The runtime cases take the five scalar inputs as graph inputs
# (stored as 0-d arrays). The const cases give them as Constant nodes, so OpenCV folds the
# layer into a constant when the model is loaded; their graph input X is added to the matrix.

NAMES = ["num_mel_bins", "dft_length", "sample_rate", "lower_edge_hertz", "upper_edge_hertz"]
NP_TO_ONNX = {np.int32: TensorProto.INT32, np.int64: TensorProto.INT64,
              np.float32: TensorProto.FLOAT, np.float64: TensorProto.DOUBLE}


def save(name, values, itype, ftype, output_datatype=None, const=False):
    types = [itype, itype, itype, ftype, ftype]
    feeds = {n: np.array(v, dtype=t) for n, v, t in zip(NAMES, values, types)}
    attrs = {} if output_datatype is None else {"output_datatype": output_datatype}
    out_type = TensorProto.FLOAT if output_datatype is None else output_datatype

    nodes, inputs, run_feeds = [], [], {}
    if const:
        for n in NAMES:
            nodes.append(helper.make_node("Constant", [], [n], value=onnx.numpy_helper.from_array(feeds[n], n)))
    else:
        inputs = [helper.make_tensor_value_info(n, NP_TO_ONNX[t], []) for n, t in zip(NAMES, types)]
        run_feeds = dict(feeds)
    nodes.append(helper.make_node("MelWeightMatrix", NAMES, ["mel"], **attrs))
    last = "mel"
    if out_type in (TensorProto.FLOAT16, TensorProto.BFLOAT16):
        # .npy data in the tests is float32 or float64, so compare 16-bit float outputs after a Cast
        nodes.append(helper.make_node("Cast", [last], ["mel_f32"], to=TensorProto.FLOAT))
        last, out_type = "mel_f32", TensorProto.FLOAT
    if const:
        x = np.full((1,), 0.5, dtype=np.float64 if out_type == TensorProto.DOUBLE else np.float32)
        inputs = [helper.make_tensor_value_info("x", out_type, [1])]
        nodes.append(helper.make_node("Add", [last, "x"], ["y"]))
        run_feeds = {"x": x}
    else:
        nodes.append(helper.make_node("Identity", [last], ["y"]))

    y = helper.make_tensor_value_info("y", out_type, [values[1] // 2 + 1, values[0]])
    graph = helper.make_graph(nodes, name, inputs, [y])
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], producer_name=name)
    model.ir_version = 8  # the lowest IR version for opset 17
    onnx.checker.check_model(model)
    onnx.save(model, "models/" + name + ".onnx")

    Y = ReferenceEvaluator(model).run(None, run_feeds)[0]
    frac = np.count_nonzero((Y % 1) != 0)
    print(f"{name}: {Y.dtype} {Y.shape}, {frac} fractional values")

    ins = [run_feeds[n] for n in NAMES] if not const else [run_feeds["x"]]
    if len(ins) == 1:
        np.save("data/input_" + name + ".npy", ins[0])
    else:
        for i, v in enumerate(ins):
            np.save("data/input_" + name + "_%d.npy" % i, v)
    np.save("data/output_" + name + ".npy", Y)


# runtime inputs
save("melweightmatrix_slopes", [8, 64, 16000, 20.0, 8000.0], np.int32, np.float32)
save("melweightmatrix_narrow_filters", [80, 400, 16000, 0.0, 8000.0], np.int64, np.float32)  # some filters are one bin wide
save("melweightmatrix_double", [64, 1024, 22050, 125.0, 7600.0], np.int32, np.float64, TensorProto.DOUBLE)
save("melweightmatrix_float16", [20, 256, 8000, 300.0, 3400.0], np.int64, np.float32, TensorProto.FLOAT16)
save("melweightmatrix_bfloat16", [20, 256, 8000, 300.0, 3400.0], np.int32, np.float32, TensorProto.BFLOAT16)  # output_datatype = 16
save("melweightmatrix_odd_dft_length", [5, 33, 1000, 0.0, 500.0], np.int32, np.float32)
# upper_edge_hertz above sample_rate / 2 (the spec has no limit), and the last bin equals
# dft_length / 2 + 1, a row that is never written
save("melweightmatrix_upper_above_nyquist", [4, 32, 16000, 0.0, 14200.0], np.int64, np.float32)
# integer output: the reference truncates the weights, so only full weights of 1 remain
# (rounding would also keep the weights >= 0.5)
save("melweightmatrix_int32", [8, 64, 16000, 20.0, 8000.0], np.int64, np.float32, TensorProto.INT32)
# constant inputs, folded at load time
save("melweightmatrix_const", [13, 512, 16000, 0.0, 8000.0], np.int64, np.float32, const=True)
save("melweightmatrix_const_double", [40, 400, 16000, 0.0, 8000.0], np.int64, np.float64, TensorProto.DOUBLE, const=True)
