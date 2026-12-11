#!/usr/bin/env python3
"""Generate the ONNX importer guard models used by opencv#30543.

Requires numpy and onnx. Run from any directory; models are written beside this
script in models/. Intentionally malformed operator configurations skip the ONNX
checker so OpenCV can test its own validation paths.
"""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def generate_opencv_importer_guard_models():
    """Generate the small models used by Test_ONNX_Importer."""
    models = Path(__file__).resolve().parent / "models"
    models.mkdir(parents=True, exist_ok=True)

    def tensor(name, values, dtype):
        return numpy_helper.from_array(np.asarray(values, dtype=dtype), name)

    def value(name, dtype, shape):
        return helper.make_tensor_value_info(name, dtype, shape)

    def save(name, node, inputs, output, initializers, check=True):
        nodes = node if isinstance(node, list) else [node]
        graph = helper.make_graph(nodes, name, inputs, [output], initializers)
        model = helper.make_model(
            graph, producer_name="opencv_extra",
            opset_imports=[helper.make_opsetid("", 13),
                           helper.make_opsetid("com.microsoft", 1)], ir_version=7,
        )
        if check:
            onnx.checker.check_model(model)
        onnx.save_model(model, models / (name + ".onnx"))

    def quantization(prefix):
        return [tensor(prefix + "_scale", [0.5], np.float32),
                tensor(prefix + "_zp", [0], np.int8)]

    def qconv(name="importer_qconv_bias", bias_values=(10, -10),
              bias_dtype=np.int32, check=True, bias_shape=None, fold_shape=None):
        initializers = quantization("x") + quantization("w") + quantization("y")
        initializers.append(tensor("w", np.ones((2, 1, 1, 1)), np.int8))
        bias_array = np.asarray(bias_values, dtype=bias_dtype)
        if bias_shape is not None:
            bias_array = bias_array.reshape(bias_shape)
        nodes = []
        if fold_shape is None:
            initializers.append(tensor("b", bias_array, bias_dtype))
        else:
            # B is produced by a Reshape that the importer folds into a constant.
            initializers += [tensor("b_data", bias_array, bias_dtype),
                             tensor("b_shape", list(fold_shape), np.int64)]
            nodes.append(helper.make_node("Reshape", ["b_data", "b_shape"], ["b"]))
        nodes.append(helper.make_node(
            "QLinearConv", ["x", "x_scale", "x_zp", "w", "w_scale", "w_zp",
                            "y_scale", "y_zp", "b"], ["y"],
            kernel_shape=[1, 1], strides=[1, 1],
        ))
        save(name, nodes, [value("x", TensorProto.INT8, [1, 1, 2, 2])],
             value("y", TensorProto.INT8, [1, 2, 2, 2]), initializers, check)

    def qgemm(bias, output_zero_point=True, name=None, bias_values=(5, -5),
              bias_shape=None, bias_dtype=np.int32, a_shape=(1, 2), check=True,
              fold=None):
        initializers = quantization("a") + quantization("b") + quantization("y")
        initializers.append(tensor("b", [[1, 1], [1, 1]], np.int8))
        inputs = [value("a", TensorProto.INT8, list(a_shape))]
        nodes = []
        if bias == "constant":
            bias_array = np.asarray(bias_values, dtype=bias_dtype)
            if bias_shape is not None:
                bias_array = bias_array.reshape(bias_shape)
            if fold is None:
                initializers.append(tensor("c", bias_array, bias_dtype))
            else:
                # C is produced by a Transpose or Reshape that the importer
                # folds into a constant without the original tensor rank.
                initializers.append(tensor("c_data", bias_array, bias_dtype))
                if fold == "transpose":
                    nodes.append(helper.make_node("Transpose", ["c_data"], ["c"], perm=[1, 0]))
                else:
                    initializers.append(tensor("c_shape", list(fold), np.int64))
                    nodes.append(helper.make_node("Reshape", ["c_data", "c_shape"], ["c"]))
        elif bias == "variable":
            inputs.append(value("c", TensorProto.INT32, [2]))
        node_inputs = ["a", "a_scale", "a_zp", "b", "b_scale", "b_zp",
                       "" if bias == "omitted" else "c", "y_scale"]
        if output_zero_point:
            node_inputs.append("y_zp")
        else:
            initializers = [item for item in initializers if item.name != "y_zp"]
        nodes.append(helper.make_node("QGemm", node_inputs, ["y"], domain="com.microsoft"))
        suffix = "" if output_zero_point else "_no_output_zp"
        model_name = name if name is not None else "importer_qgemm_" + bias + suffix
        save(model_name, nodes, inputs,
             value("y", TensorProto.INT8, [a_shape[0], 2]), initializers, check)

    def lstm(name="importer_lstm_rank3", x_shape=(2, 1, 4), check=True):
        initializers = [tensor("W", np.full((1, 12, 4), 0.1), np.float32),
                        tensor("R", np.full((1, 12, 3), 0.1), np.float32),
                        tensor("B", np.zeros((1, 24)), np.float32)]
        node = helper.make_node("LSTM", ["X", "W", "R", "B"], ["Y"], hidden_size=3)
        save(name, node, [value("X", TensorProto.FLOAT, list(x_shape))],
             value("Y", TensorProto.FLOAT, [2, 1, 1, 3]), initializers, check)

    def deconv(name, output_shape, kernel_shape=(3, 3), input_shape=(1, 1, 2, 2),
               weight_shape=None, check=True, **attributes):
        # kernel_shape=None omits the attribute so that it is inferred from W.
        node = helper.make_node("ConvTranspose", ["X", "W"], ["Y"],
                                kernel_shape=list(kernel_shape) if kernel_shape is not None else None,
                                output_shape=output_shape, **attributes)
        if weight_shape is None:
            weight_shape = [1, 1] + list(kernel_shape)
        spatial_rank = max(len(input_shape) - 2, 2)
        output_spatial = (list(output_shape[-spatial_rank:]) if output_shape is not None
                          else [3] * spatial_rank)
        save("importer_deconv_" + name, node,
             [value("X", TensorProto.FLOAT, list(input_shape))],
             value("Y", TensorProto.FLOAT, [1, 1] + output_spatial),
             [tensor("W", np.full(weight_shape, 0.5), np.float32)], check)

    qconv()
    qconv("importer_qconv_float_bias", (1.0, 2.0), np.float32, False)
    qconv("importer_qconv_short_bias", (10,), np.int32, False)
    qconv("importer_qconv_bias_rank3", bias_shape=(1, 1, 2), check=False)
    qconv("importer_qconv_bias_constfold_rank3", fold_shape=(1, 1, 2), check=False)
    qgemm("constant")
    qgemm("omitted")
    qgemm("omitted", output_zero_point=False)
    qgemm("variable")
    qgemm("constant", name="importer_qgemm_float_bias", bias_values=(1.0, 2.0),
          bias_dtype=np.float32, check=False)

    # QGemm C broadcasts to (M, N) = (2, 2). OpenCV fuses C into a single bias
    # row, so the shapes that vary along M are rejected as unsupported.
    broadcast_models = [
        ("importer_qgemm_bias_scalar", (4,), ()),
        ("importer_qgemm_bias_singleton", (4,), (1,)),
        ("importer_qgemm_bias_unit_matrix", (4,), (1, 1)),
        ("importer_qgemm_bias_vector", (2, 4), (2,)),
        ("importer_qgemm_bias_row", (2, 4), (1, 2)),
        ("importer_qgemm_bias_column", (2, 6), (2, 1)),
        ("importer_qgemm_bias_matrix", (2, 4, 6, 8), (2, 2)),
        ("importer_qgemm_bias_invalid_rows", (2, 4, 6), (3, 1)),
        ("importer_qgemm_bias_invalid_columns", (2, 4, 6), (1, 3)),
        ("importer_qgemm_bias_invalid_rank", (2, 4), (1, 1, 2)),
    ]
    for model_name, bias_values, bias_shape in broadcast_models:
        qgemm("constant", name=model_name, bias_values=bias_values,
              bias_shape=bias_shape, a_shape=(2, 2), check=False)
    # Constant-folded C has no recorded ONNX rank; the importer uses the Mat rank.
    folded_models = [
        ("importer_qgemm_bias_constfold_row", (2, 4), (2,), (1, 2)),
        ("importer_qgemm_bias_constfold_column", (2, 6), (1, 2), "transpose"),
        ("importer_qgemm_bias_constfold_rank3", (4, 4), (2,), (1, 1, 2)),
    ]
    for model_name, bias_values, bias_shape, fold in folded_models:
        qgemm("constant", name=model_name, bias_values=bias_values,
              bias_shape=bias_shape, a_shape=(2, 2), check=False, fold=fold)

    lstm()
    lstm("importer_lstm_rank2", (2, 4), False)
    lstm("importer_lstm_rank1", (4,), False)
    deconv("same", [4, 4], strides=[2, 2], auto_pad="SAME_UPPER")
    deconv("legacy", [1, 1, 4, 4], strides=[2, 2], auto_pad="SAME_UPPER")
    deconv("no_auto_pad", [4, 4], strides=[2, 2])
    deconv("notset", [4, 4], strides=[2, 2], auto_pad="NOTSET")
    deconv("override_pads", [4, 4], strides=[2, 2], pads=[0, 0, 0, 0])
    deconv("default_stride", [2, 2])
    deconv("output_padding", [4, 4], strides=[2, 2], output_padding=[1, 1])
    deconv("unsupported_asymmetric", [3, 3])
    deconv("kernel_stride_mismatch", [4, 4], strides=[2, 2, 2],
           auto_pad="SAME_UPPER", check=False)
    deconv("output_shape_rank3", [1, 4, 4], strides=[2, 2], auto_pad="SAME_UPPER", check=False)
    deconv("zero_stride_same", [4, 4], strides=[0, 0], auto_pad="SAME_UPPER", check=False)
    deconv("zero_stride_notset", [4, 4], strides=[0, 0], check=False)
    deconv("negative_stride", [4, 4], strides=[-1, 2], auto_pad="SAME_UPPER", check=False)
    deconv("zero_output_shape", [0, 4], strides=[2, 2], auto_pad="SAME_UPPER", check=False)
    deconv("negative_output_shape", [-2, 4], strides=[2, 2], auto_pad="SAME_UPPER", check=False)
    deconv("input_rank_mismatch", [4, 4], input_shape=(1, 1, 2), strides=[2, 2], check=False)
    deconv("dynamic_rank_mismatch", [4, 4], input_shape=(1, 1, "H"), strides=[2, 2], check=False)
    deconv("same_rank_mismatch", [4, 4], input_shape=(1, 1, 2), strides=[2, 2],
           auto_pad="SAME_UPPER", check=False)
    deconv("no_output_shape_rank_mismatch", None, input_shape=(1, 1, 2), strides=[2, 2], check=False)
    deconv("valid", [5, 5], strides=[2, 2], auto_pad="VALID")
    deconv("valid_small_output", [2, 2], strides=[2, 2], auto_pad="VALID", check=False)
    deconv("dilation_rank_mismatch", [4, 4], strides=[2, 2], dilations=[1], check=False)
    deconv("output_padding_rank_mismatch", [4, 4], strides=[2, 2], output_padding=[1], check=False)
    deconv("nonunit_dilation", [5, 5], strides=[2, 2], dilations=[2, 2], check=False)
    deconv("negative_output_padding", [4, 4], strides=[2, 2], output_padding=[-1, 0], check=False)
    deconv("large_output_padding", [4, 4], strides=[2, 2], output_padding=[2, 0], check=False)
    deconv("zero_kernel", [4, 4], kernel_shape=(0, 3), strides=[2, 2], check=False)
    deconv("negative_total_padding", [10, 10], strides=[2, 2], check=False)
    deconv("overflow_total_padding", [2, 4], input_shape=(1, 1, 3, 3),
           strides=[2147483647, 2], check=False)
    # Spatial input sizes that are only known at runtime: symbolic and unset dims.
    deconv("dynamic_spatial", [5, 5], input_shape=(1, 1, "H", "W"), strides=[2, 2])
    deconv("unknown_spatial", [5, 5], input_shape=(1, 1, None, None), strides=[2, 2])
    # With a runtime spatial size, output_padding is applied to the runtime output.
    deconv("dynamic_output_padding", [6, 6], input_shape=(1, 1, "H", "W"), strides=[2, 2],
           output_padding=[1, 1])

    # The deconvolution layer supports 2D and 3D kernels, given or inferred from W.
    deconv("1d", [4], kernel_shape=(3,), input_shape=(1, 1, 2), strides=[2])
    deconv("4d_inferred_kernel", None, kernel_shape=None, input_shape=(1, 1, 2, 2, 2, 2),
           weight_shape=(1, 1, 2, 2, 2, 2), check=False)
    # Attribute ranks and values are checked with and without output_shape.
    deconv("3d_output_padding", None, kernel_shape=(3, 3, 3), input_shape=(1, 1, 2, 2, 2),
           strides=[2, 2, 2], pads=[0, 0, 0, 0, 0, 0], output_padding=[1, 1, 1])
    deconv("dynamic_pads_rank_mismatch", [5, 5, 5], kernel_shape=(3, 3, 3),
           input_shape=(1, 1, "D", "H", "W"), strides=[2, 2, 2], pads=[1, 1, 1, 1], check=False)
    deconv("no_output_shape_pads_rank_mismatch", None, kernel_shape=(3, 3, 3),
           input_shape=(1, 1, 2, 2, 2), strides=[2, 2, 2], pads=[1, 1, 1, 1], check=False)
    deconv("negative_pads", None, strides=[2, 2], pads=[-1, 0, 0, 0], check=False)
    deconv("no_output_shape_stride_rank_mismatch", None, kernel_shape=(3, 3, 3),
           input_shape=(1, 1, 2, 2, 2), strides=[2, 2], auto_pad="SAME_UPPER", check=False)
    deconv("no_output_shape_zero_stride", None, strides=[2, 0], check=False)
    deconv("no_output_shape_dilation_rank_mismatch", None, kernel_shape=(3, 3, 3),
           input_shape=(1, 1, 2, 2, 2), strides=[2, 2, 2], dilations=[1, 1], check=False)
    deconv("zero_dilation", None, strides=[2, 2], dilations=[0, 1], check=False)
    deconv("no_output_shape_output_padding_rank_mismatch", None, kernel_shape=(3, 3, 3),
           input_shape=(1, 1, 2, 2, 2), strides=[2, 2, 2], output_padding=[1, 1], check=False)
    deconv("no_output_shape_large_output_padding", None, strides=[2, 2], output_padding=[2, 0],
           check=False)
    deconv("dynamic_large_output_padding", [6, 6], input_shape=(1, 1, "H", "W"), strides=[2, 2],
           output_padding=[2, 0], check=False)

    # A dynamic dimension outside the deconvolution's spatial input dimensions
    # must not prevent a fixed output_shape from being imported.
    def deconv_dynamic_scope(name, x_shape):
        nodes = [helper.make_node("Identity", ["aux"], ["aux_out"]),
                 helper.make_node("ConvTranspose", ["X", "W"], ["Y"],
                                  kernel_shape=[3, 3], output_shape=[4, 4],
                                  strides=[2, 2])]
        save(name, nodes,
             [value("X", TensorProto.FLOAT, x_shape),
              value("aux", TensorProto.FLOAT, [1, "C", 4])],
             value("Y", TensorProto.FLOAT, [1, 1, 4, 4]),
             [tensor("W", np.full((1, 1, 3, 3), 0.5), np.float32)])

    deconv_dynamic_scope("importer_deconv_unrelated_dynamic", [1, 1, 2, 2])
    deconv_dynamic_scope("importer_deconv_dynamic_batch", ["N", 1, 2, 2])


if __name__ == "__main__":
    generate_opencv_importer_guard_models()
