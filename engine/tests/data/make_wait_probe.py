"""Writes the wait-head test networks (engine/tests/test_wait_head.cc).

All three compute the same value and policies from the input: the 78 planes
averaged over the board, times a fixed sin/cos weight matrix built inside the
graph (so the files stay small), plus fixed biases. They differ only in the
optional `wait` output of docs/time_strength_runs.md (main repo):

- wait_free.onnx: no `wait` output (a network without the head);
- wait_zero.onnx: `wait` = [0, 0] for every row (a fresh head);
- wait_plus.onnx: `wait` = [3, 3] for every row.

Batch 1, FP32. Run from the fork root: uv run python engine/tests/data/make_wait_probe.py
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

PLANES = 78
POLICY = 4672
WAITS = {"wait_free": None, "wait_zero": [0.0, 0.0], "wait_plus": [3.0, 3.0]}


def build(name: str, wait: list[float] | None) -> onnx.ModelProto:
    obs = helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, PLANES, 8, 8])
    f = lambda value: numpy_helper.from_array(np.array(value, dtype=np.float32))  # noqa: E731
    inits = [
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), "zero"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), "one"),
        numpy_helper.from_array(np.array(float(PLANES * POLICY), dtype=np.float32), "w_count"),
        numpy_helper.from_array(np.array(float(POLICY), dtype=np.float32), "b_count"),
        numpy_helper.from_array(np.array(float(PLANES), dtype=np.float32), "v_count"),
        numpy_helper.from_array(np.array([PLANES, POLICY], dtype=np.int64), "w_shape"),
        numpy_helper.from_array(np.array([PLANES, 1], dtype=np.int64), "v_shape"),
    ]
    for key, value in {"w_freq": 0.618, "b_freq": 1.7, "b2_freq": 2.3, "v_freq": 1.3,
                       "w_scale": 6.0, "b_scale": 1.5}.items():
        tensor = f(value)
        tensor.name = key
        inits.append(tensor)
    nodes = [
        helper.make_node("ReduceMean", ["obs"], ["pooled"], axes=[2, 3], keepdims=0),
        helper.make_node("Range", ["zero", "w_count", "one"], ["w_range"]),
        helper.make_node("Mul", ["w_range", "w_freq"], ["w_arg"]),
        helper.make_node("Sin", ["w_arg"], ["w_flat"]),
        helper.make_node("Reshape", ["w_flat", "w_shape"], ["w"]),
        helper.make_node("MatMul", ["pooled", "w"], ["mixed"]),
        helper.make_node("Mul", ["mixed", "w_scale"], ["mixed_scaled"]),
        helper.make_node("Range", ["zero", "b_count", "one"], ["b_range"]),
        helper.make_node("Mul", ["b_range", "b_freq"], ["b_arg"]),
        helper.make_node("Sin", ["b_arg"], ["b_sin"]),
        helper.make_node("Mul", ["b_sin", "b_scale"], ["bias_a"]),
        helper.make_node("Mul", ["b_range", "b2_freq"], ["b2_arg"]),
        helper.make_node("Cos", ["b2_arg"], ["b2_cos"]),
        helper.make_node("Mul", ["b2_cos", "b_scale"], ["bias_b"]),
        helper.make_node("Add", ["mixed_scaled", "bias_a"], ["pi_a"]),
        helper.make_node("Add", ["mixed_scaled", "bias_b"], ["pi_b"]),
        helper.make_node("Range", ["zero", "v_count", "one"], ["v_range"]),
        helper.make_node("Mul", ["v_range", "v_freq"], ["v_arg"]),
        helper.make_node("Cos", ["v_arg"], ["v_flat"]),
        helper.make_node("Reshape", ["v_flat", "v_shape"], ["v"]),
        helper.make_node("MatMul", ["pooled", "v"], ["v_mixed"]),
        helper.make_node("Tanh", ["v_mixed"], ["value"]),
    ]
    outputs = [
        helper.make_tensor_value_info("value", TensorProto.FLOAT, [1, 1]),
        helper.make_tensor_value_info("pi_a", TensorProto.FLOAT, [1, POLICY]),
        helper.make_tensor_value_info("pi_b", TensorProto.FLOAT, [1, POLICY]),
    ]
    if wait is not None:
        inits.append(numpy_helper.from_array(np.array([wait], dtype=np.float32), "wait_values"))
        nodes.append(helper.make_node("Identity", ["wait_values"], ["wait"]))
        outputs.append(helper.make_tensor_value_info("wait", TensorProto.FLOAT, [1, 2]))
    graph = helper.make_graph(nodes, name, [obs], outputs, inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def main() -> None:
    for name, wait in WAITS.items():
        onnx.save(build(name, wait), Path(__file__).with_name(f"{name}.onnx"))


if __name__ == "__main__":
    main()
