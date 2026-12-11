# Models with ONNX sequence ops (SplitToSequence, SequenceAt, SequenceEmpty, SequenceInsert,
# ConcatFromSequence). OpenCV lowers them to tensor ops at import.
# Reference outputs come from onnx.reference; run from testdata/dnn/onnx.
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
from onnx.reference import ReferenceEvaluator

OPSET = 17


def const(name, value):
    return helper.make_node("Constant", [], [name], value=numpy_helper.from_array(np.asarray(value)))


def save(name, nodes, inputs, outputs, feeds, value_info=()):
    graph = helper.make_graph(nodes, name, inputs, outputs, value_info=list(value_info))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, f"models/{name}.onnx")
    out = ReferenceEvaluator(model).run(None, dict(zip([i.name for i in inputs], feeds)))[0]
    for i, x in enumerate(feeds):
        suffix = f"_{i}" if len(feeds) > 1 else ""
        np.save(f"data/input_{name}{suffix}.npy", x)
    np.save(f"data/output_{name}.npy", out)
    print(name, [x.shape for x in feeds], "->", out.shape)


def tensor(name, elem, shape):
    return helper.make_tensor_value_info(name, elem, shape)


rng = np.random.default_rng(0)

# 1. constant split, parts read at constant indices -> one Split2 (as in Dinov3)
save("split_to_sequence_static", [
        const("split", np.array([2, 4], np.int64)),
        helper.make_node("SplitToSequence", ["x", "split"], ["seq"], axis=-2),
        const("i0", np.array(0, np.int64)), const("i1", np.array(-1, np.int64)),
        helper.make_node("SequenceAt", ["seq", "i0"], ["a"]),
        helper.make_node("SequenceAt", ["seq", "i1"], ["b"]),
        const("two", np.array(2, np.float32)),
        helper.make_node("Mul", ["b", "two"], ["b2"]),
        helper.make_node("Concat", ["b2", "a"], ["y"], axis=-2)],
    [tensor("x", T.FLOAT, [2, 6, 4])], [tensor("y", T.FLOAT, [2, 6, 4])],
    [rng.standard_normal((2, 6, 4)).astype(np.float32)])

# 2. split computed at run time, parts read at constant indices -> starts/ends + Slice2
save("split_to_sequence_runtime_split", [
        helper.make_node("Shape", ["x"], ["dim"], start=1, end=2),  # [5]
        const("two", np.array([2], np.int64)),
        helper.make_node("Div", ["dim", "two"], ["head"]),  # [2]
        helper.make_node("Sub", ["dim", "head"], ["tail"]),  # [3]
        helper.make_node("Concat", ["head", "tail"], ["split"], axis=0),
        helper.make_node("SplitToSequence", ["x", "split"], ["seq"], axis=1),
        const("i1", np.array(1, np.int32)),
        helper.make_node("SequenceAt", ["seq", "i1"], ["y"])],
    [tensor("x", T.FLOAT, [2, 5, 4])], [tensor("y", T.FLOAT, [2, 3, 4])],
    [rng.standard_normal((2, 5, 4)).astype(np.float32)])

# 3. no split, keepdims = 0: parts of size 1 with the axis removed
save("split_to_sequence_nokeepdims", [
        helper.make_node("SplitToSequence", ["x"], ["seq"], axis=1, keepdims=0),
        const("i0", np.array(0, np.int64)), const("i1", np.array(-1, np.int64)),
        helper.make_node("SequenceAt", ["seq", "i0"], ["a"]),
        helper.make_node("SequenceAt", ["seq", "i1"], ["b"]),
        helper.make_node("Sub", ["a", "b"], ["y"])],
    [tensor("x", T.FLOAT, [2, 3, 4])], [tensor("y", T.FLOAT, [2, 4])],
    [rng.standard_normal((2, 3, 4)).astype(np.float32)])

# 4. scalar split: parts of 2, the last one shorter
save("split_to_sequence_scalar", [
        const("split", np.array(2, np.int64)),
        helper.make_node("SplitToSequence", ["x", "split"], ["seq"], axis=0),
        const("i", np.array(-1, np.int64)),
        helper.make_node("SequenceAt", ["seq", "i"], ["y"])],
    [tensor("x", T.FLOAT, [5, 3])], [tensor("y", T.FLOAT, [1, 3])],
    [rng.standard_normal((5, 3)).astype(np.float32)])

# 5. a list built in a Loop from a split read at the iteration index (as in the Qwen2-VL vision encoder)
body = helper.make_graph([
        helper.make_node("SequenceAt", ["seq", "iter"], ["row"]),  # [1, 4]
        helper.make_node("Cast", ["iter"], ["iter_f"], to=T.FLOAT),
        helper.make_node("Mul", ["row", "iter_f"], ["scaled"]),
        helper.make_node("Concat", ["scaled", "row"], ["elem"], axis=1),  # [1, 8]
        helper.make_node("SequenceInsert", ["list_in", "elem"], ["list_out"]),
        helper.make_node("Identity", ["cond_in"], ["cond_out"])],
    "body",
    [tensor("iter", T.INT64, []), tensor("cond_in", T.BOOL, []),
     helper.make_tensor_sequence_value_info("list_in", T.FLOAT, [1, 8])],
    [tensor("cond_out", T.BOOL, []), helper.make_tensor_sequence_value_info("list_out", T.FLOAT, [1, 8])])
save("sequence_loop_concat", [
        helper.make_node("Shape", ["x"], ["shape"], end=1),
        helper.make_node("ConstantOfShape", ["shape"], ["split"],
                         value=numpy_helper.from_array(np.array([1], np.int64))),
        helper.make_node("SplitToSequence", ["x", "split"], ["seq"], axis=0),
        helper.make_node("SequenceEmpty", [], ["empty"], dtype=T.FLOAT),
        const("cond", np.array(True)),
        helper.make_node("Loop", ["shape", "cond", "empty"], ["list"], body=body),
        helper.make_node("ConcatFromSequence", ["list"], ["y"], axis=0)],
    [tensor("x", T.FLOAT, [6, 4])], [tensor("y", T.FLOAT, [6, 8])],
    [rng.standard_normal((6, 4)).astype(np.float32)])

# 6. stacking with new_axis = 1: the empty list has a lower rank than the elements
save("sequence_insert_new_axis", [
        helper.make_node("SequenceEmpty", [], ["s0"]),
        helper.make_node("SequenceInsert", ["s0", "x"], ["s1"]),
        const("two", np.array(2, np.float32)),
        helper.make_node("Mul", ["x", "two"], ["x2"]),
        helper.make_node("SequenceInsert", ["s1", "x2"], ["s2"]),
        helper.make_node("ConcatFromSequence", ["s2"], ["y"], axis=-1, new_axis=1)],
    [tensor("x", T.FLOAT, [2, 3])], [tensor("y", T.FLOAT, [2, 3, 2])],
    [rng.standard_normal((2, 3)).astype(np.float32)])

# 7. the two If branches build lists with the same local names, joined on different axes
def branch(name, axis):
    return helper.make_graph([
            helper.make_node("SequenceEmpty", [], ["s0"]),
            helper.make_node("SequenceInsert", ["s0", "x"], ["s1"]),
            helper.make_node("SequenceInsert", ["s1", "x"], ["s2"]),
            helper.make_node("ConcatFromSequence", ["s2"], ["out"], axis=axis)],
        name, [], [tensor("out", T.FLOAT, [None, None])])
save("sequence_if_branches", [
        helper.make_node("ReduceMax", ["x"], ["m"], keepdims=0),
        const("zero", np.array(0, np.float32)),
        helper.make_node("Greater", ["m", "zero"], ["cond"]),
        helper.make_node("If", ["cond"], ["y"], then_branch=branch("then", 0), else_branch=branch("else", 1))],
    [tensor("x", T.FLOAT, [2, 3])], [tensor("y", T.FLOAT, [None, None])],
    [rng.standard_normal((2, 3)).astype(np.float32)])
