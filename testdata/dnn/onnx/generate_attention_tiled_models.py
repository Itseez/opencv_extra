import numpy as np
import onnx
from onnx import TensorProto, checker, helper, numpy_helper

# Models for the CUDA Attention tests: a decomposed BERT self-attention with 12 heads of 16 channels that the 5.x graph
# engine fuses into one Attention layer. The batch and sequence length are symbolic, so each test picks its own:
# Layer_AttentionTiledCUDA_MultiTile compares CUDA with the CPU at S = 1301 (more than one query tile),
# SubquadraticWorkspace measures device memory at S = 2048, BadMask feeds attention_seq_mask masks of bad shapes, and
# the Layer_AttentionONNX perf test sweeps the sequence length.


def save_attention(path, B, S, H, Dh, w, bias, mask_dims=None):
    C = H * Dh
    nodes = []
    for name, cols, perm in (("Q", slice(0, C), [0, 2, 1, 3]),
                             ("K", slice(C, 2 * C), [0, 2, 3, 1]),
                             ("V", slice(2 * C, 3 * C), [0, 2, 1, 3])):
        nodes += [
            helper.make_node("MatMul", ["X", "W" + name.lower()], [name + "m"]),
            helper.make_node("Add", [name + "m", "B" + name.lower()], [name + "a"]),
            helper.make_node("Reshape", [name + "a", "qkv_shape"], [name + "r"]),
            helper.make_node("Transpose", [name + "r"], [name + "t"], perm=perm),
        ]
    nodes += [
        helper.make_node("MatMul", ["Qt", "Kt"], ["Scores"]),
        helper.make_node("Div", ["Scores", "Scale"], ["Scaled"]),
    ]
    softmax_input = "Scaled"
    inputs = [helper.make_tensor_value_info("X", TensorProto.FLOAT, [B, S, C])]
    if mask_dims == "query+key":
        # a [B, H, S, S] mask summed on the device from per-query and per-key inputs, so a timed forward()
        # does not copy B*H*S*S values to the device. It comes first: the fused Attention layer takes the
        # place of the first node it replaces and must run after its mask is computed.
        inputs += [helper.make_tensor_value_info("Mq", TensorProto.FLOAT, [B, H, S, 1]),
                   helper.make_tensor_value_info("Mk", TensorProto.FLOAT, [B, H, 1, S])]
        nodes.insert(0, helper.make_node("Add", ["Mq", "Mk"], ["M"]))
    elif mask_dims:
        inputs.append(helper.make_tensor_value_info("M", TensorProto.FLOAT, mask_dims))
    if mask_dims:
        nodes.append(helper.make_node("Add", ["Scaled", "M"], ["Masked"]))
        softmax_input = "Masked"
    nodes += [
        helper.make_node("Softmax", [softmax_input], ["Probs"], axis=-1),
        helper.make_node("MatMul", ["Probs", "Vt"], ["Ctx"]),
        helper.make_node("Transpose", ["Ctx"], ["CtxT"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["CtxT", "out_shape"], ["Y"]),
    ]
    initializers = []
    for i, name in enumerate("qkv"):
        initializers.append(numpy_helper.from_array(w[:, i * C:(i + 1) * C].copy(), "W" + name))
        initializers.append(numpy_helper.from_array(bias[i * C:(i + 1) * C].copy(), "B" + name))
    # with symbolic sizes, Reshape copies the batch (0) and infers the sequence length (-1)
    tokens = [0, -1] if isinstance(S, str) else [B, S]
    initializers += [
        numpy_helper.from_array(np.array([np.sqrt(Dh)], dtype=np.float32), "Scale"),
        numpy_helper.from_array(np.array(tokens + [H, Dh], dtype=np.int64), "qkv_shape"),
        numpy_helper.from_array(np.array(tokens + [C], dtype=np.int64), "out_shape"),
    ]
    graph = helper.make_graph(nodes, "attention_tiled", inputs,
                              [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [B, S, C])],
                              initializer=initializers)
    model = helper.make_model(graph, producer_name="attention-tiled-regression",
                              opset_imports=[helper.make_operatorsetid("", 18)])
    model.ir_version = 8
    checker.check_model(model)
    onnx.save(model, path)


rng = np.random.default_rng(0)

# Unmasked, with a mask of any shape, and with a [B, H, S, S] mask summed from per-query and per-key inputs
B, S, H, Dh = "batch", "seq", 12, 16
C = H * Dh
w = rng.uniform(-0.05, 0.05, (C, 3 * C)).astype(np.float32)
bias = rng.uniform(-0.05, 0.05, (3 * C,)).astype(np.float32)
save_attention("models/attention_seq.onnx", B, S, H, Dh, w, bias)
save_attention("models/attention_seq_mask.onnx", B, S, H, Dh, w, bias,
               ["mask_batch", "mask_heads", "mask_query", "mask_key"])
save_attention("models/attention_seq_mask_BxHxSxS.onnx", B, S, H, Dh, w, bias, "query+key")
