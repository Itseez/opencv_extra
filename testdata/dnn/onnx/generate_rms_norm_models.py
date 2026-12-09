"""Generates RMSNormalization ONNX test and perf models for the OpenCV DNN suite."""

import os
import onnx
from onnx import helper, TensorProto


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")


def save_single_op_model(filename, op_type, domain, x_dims, s_dims, axis, eps=1e-5):
    x_vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, x_dims)
    s_vi = helper.make_tensor_value_info("S", TensorProto.FLOAT, s_dims)
    y_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, x_dims)
    node = helper.make_node(
        op_type, ["X", "S"], ["Y"],
        name="rms0", domain=domain, axis=axis, epsilon=float(eps))
    graph = helper.make_graph([node], os.path.splitext(filename)[0], [x_vi, s_vi], [y_vi])
    opsets = [helper.make_opsetid("", 23)]
    if domain:
        opsets.append(helper.make_opsetid(domain, 1))
    model = helper.make_model(graph, opset_imports=opsets, producer_name="opencv-rmsnorm-gen")
    model.ir_version = 10
    if not domain:
        onnx.checker.check_model(model)
    out_path = os.path.join(MODELS_DIR, filename)
    onnx.save(model, out_path)
    print(f"[ok] {filename} ({os.path.getsize(out_path)} bytes)")


def save_chain_model(filename, depth=16, eps=1e-5):
    x_dims = ["B", "S", "C"]
    s_dims = ["C"]
    x_vi = helper.make_tensor_value_info("X", TensorProto.FLOAT, x_dims)
    s_vi = helper.make_tensor_value_info("S", TensorProto.FLOAT, s_dims)
    y_vi = helper.make_tensor_value_info("Y", TensorProto.FLOAT, x_dims)
    nodes = []
    cur = "X"
    for i in range(depth):
        nxt = "Y" if (i + 1 == depth) else f"h{i}"
        nodes.append(helper.make_node(
            "RMSNormalization", [cur, "S"], [nxt],
            name=f"rms{i}", axis=-1, epsilon=float(eps)))
        cur = nxt
    graph = helper.make_graph(nodes, os.path.splitext(filename)[0], [x_vi, s_vi], [y_vi])
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 23)], producer_name="opencv-rmsnorm-gen")
    model.ir_version = 10
    onnx.checker.check_model(model)
    out_path = os.path.join(MODELS_DIR, filename)
    onnx.save(model, out_path)
    print(f"[ok] {filename} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)
    save_single_op_model("rms_norm_3d_last_axis.onnx", "RMSNormalization", "", ["B", "T", "C"], ["C"], axis=-1)
    save_single_op_model("rms_norm_2d_last_axis.onnx", "RMSNormalization", "", ["M", "C"], ["C"], axis=-1)
    save_single_op_model("rms_norm_3d_axis1.onnx", "RMSNormalization", "", ["B", "H", "W"], ["H", "W"], axis=1)
    save_single_op_model("rms_norm_simplified.onnx", "SimplifiedLayerNormalization", "com.microsoft",
                         ["B", "T", "C"], ["C"], axis=-1)
    save_chain_model("rms_norm_chain_16.onnx", depth=16)
