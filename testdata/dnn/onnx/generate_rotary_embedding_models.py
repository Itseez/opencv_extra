"""Generates RotaryEmbedding ONNX test and perf models for the OpenCV DNN suite."""

import os
import onnx
from onnx import helper, TensorProto


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")


def save_rotary_model(filename, x_dims, c_dims, has_pos, pos_dims, num_heads, interleaved, rotary_dim):
    inputs = [
        helper.make_tensor_value_info("X", TensorProto.FLOAT, x_dims),
        helper.make_tensor_value_info("COS", TensorProto.FLOAT, c_dims),
        helper.make_tensor_value_info("SIN", TensorProto.FLOAT, c_dims),
    ]
    in_names = ["X", "COS", "SIN"]
    if has_pos:
        inputs.append(helper.make_tensor_value_info("POS", TensorProto.INT64, pos_dims))
        in_names.append("POS")
    outputs = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, x_dims)]

    attrs = {}
    if num_heads > 0:
        attrs["num_heads"] = int(num_heads)
    if interleaved != 0:
        attrs["interleaved"] = int(interleaved)
    if rotary_dim > 0:
        attrs["rotary_embedding_dim"] = int(rotary_dim)

    node = helper.make_node("RotaryEmbedding", in_names, ["Y"], name="rope0", **attrs)
    graph = helper.make_graph([node], os.path.splitext(filename)[0], inputs, outputs)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 23)], producer_name="opencv-rotary-gen")
    model.ir_version = 10
    onnx.checker.check_model(model)
    out_path = os.path.join(MODELS_DIR, filename)
    onnx.save(model, out_path)
    print(f"[ok] {filename} ({os.path.getsize(out_path)} bytes)")


def save_rotary_chain_model(filename, depth=16):
    x_dims = ["B", "H", "S", "D"]
    c_dims = ["Smax", "Dhalf"]
    pos_dims = ["B", "S"]
    inputs = [
        helper.make_tensor_value_info("X", TensorProto.FLOAT, x_dims),
        helper.make_tensor_value_info("COS", TensorProto.FLOAT, c_dims),
        helper.make_tensor_value_info("SIN", TensorProto.FLOAT, c_dims),
        helper.make_tensor_value_info("POS", TensorProto.INT64, pos_dims),
    ]
    outputs = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, x_dims)]
    nodes = []
    cur = "X"
    for i in range(depth):
        nxt = "Y" if (i + 1 == depth) else f"h{i}"
        nodes.append(helper.make_node(
            "RotaryEmbedding", [cur, "COS", "SIN", "POS"], [nxt], name=f"rope{i}"))
        cur = nxt
    graph = helper.make_graph(nodes, os.path.splitext(filename)[0], inputs, outputs)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 23)], producer_name="opencv-rotary-gen")
    model.ir_version = 10
    onnx.checker.check_model(model)
    out_path = os.path.join(MODELS_DIR, filename)
    onnx.save(model, out_path)
    print(f"[ok] {filename} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)
    B, H, S, D, Smax = 2, 4, 11, 32, 32
    for is_4d in (False, True):
        for interleaved in (0, 1):
            for has_pos in (False, True):
                rdim = 16 if (has_pos and (is_4d or interleaved)) else 0
                eff_rdim = rdim if rdim > 0 else D
                x_dims = [B, H, S, D] if is_4d else [B, S, H * D]
                c_dims = [Smax, eff_rdim // 2] if has_pos else [B, S, eff_rdim // 2]
                tag = (
                    f"{'4d' if is_4d else '3d'}"
                    f"_{'interleaved' if interleaved else 'half'}"
                    f"_{'pos' if has_pos else 'nopos'}"
                    f"{'_partial' if rdim > 0 else ''}"
                )
                save_rotary_model(
                    f"rotary_embedding_{tag}.onnx",
                    x_dims, c_dims, has_pos, [B, S],
                    0 if is_4d else H, interleaved, rdim)

    # Full-rotary 4D with position_ids for out-of-range error reporting check
    save_rotary_model(
        "rotary_embedding_4d_half_pos.onnx",
        [B, H, S, D], [Smax, D // 2], True, [B, S], 0, 0, 0)

    # 16-layer 4D chain model for perf_layer.cpp
    save_rotary_chain_model("rotary_embedding_chain_16.onnx", depth=16)
