from typing import Any

import numpy as np
import tensorrt as trt
from tensorrt import ITensor as Tensor

from .network import FRAMES, MEL_FRAMES, Network, Op

TIMESTAMP_STATES = "word_timestamp_states"
BOUNDARY_STATES = "word_boundary_states"
TIMESTAMP_LOGITS = "word_timestamp_logits"
BOUNDARY_LOGITS = "word_boundary_logits"


def boundary_conv(g: Network, x: Tensor, key: str, dilation: int = 1) -> Tensor:
    weight = g.weight(key + ".weight")[..., None]
    bias = g.weight(key + ".bias")
    g.arrays.extend((weight, bias))
    layer = g.net.add_convolution_nd(x, weight.shape[0], trt.Dims(list(weight.shape[2:])), trt.Weights(weight), trt.Weights(bias))
    layer.dilation_nd = trt.Dims([dilation, 1])
    layer.padding_nd = trt.Dims([dilation * (weight.shape[2] // 2), 0])
    return layer.get_output(0)


def masked_norm(g: Network, x: Tensor, mask: Tensor, key: str) -> Tensor:
    value = g.net.add_cast(x, trt.float32).get_output(0)
    mask32 = g.net.add_cast(mask, trt.float32).get_output(0)
    axes = (1 << 1) | (1 << 2)
    count = g.net.add_reduce(mask32, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
    mean_sum = g.net.add_reduce(g.mul(value, mask32), trt.ReduceOperation.AVG, axes, True).get_output(0)
    mean = g.net.add_elementwise(mean_sum, count, Op.DIV).get_output(0)
    centered = g.net.add_elementwise(value, mean, Op.SUB).get_output(0)
    square = g.mul(g.mul(centered, centered), mask32)
    var_sum = g.net.add_reduce(square, trt.ReduceOperation.AVG, axes, True).get_output(0)
    var = g.net.add_elementwise(var_sum, count, Op.DIV).get_output(0)
    std = g.net.add_unary(g.add(var, g.const(np.full((1, 1, 1, 1), 1e-5, np.float32))), trt.UnaryOperation.SQRT).get_output(0)
    normalized = g.net.add_elementwise(centered, std, Op.DIV).get_output(0)
    scale = g.const(g.weight(key + ".weight").astype(np.float32)[None, :, None, None])
    bias = g.const(g.weight(key + ".bias").astype(np.float32)[None, :, None, None])
    return g.net.add_cast(g.mul(g.add(g.mul(normalized, scale), bias), mask32), trt.float16).get_output(0)


def word_boundaries(g: Network, x: Tensor, features: Tensor, mask: Tensor, config: dict[str, Any]) -> Tensor:
    key = "aux_ctc.boundary_head."
    width = config["hidden_size"]
    projected = g.linear(x, key + "enc_proj", True)
    expanded = g.add(g.reshape(projected, 0, 0, 1, width), g.const(g.weight(key + "sub")[None, None]))
    upsampled = g.permute(g.reshape(expanded, 0, -1, width, 1), 0, 2, 1, 3)
    mel = boundary_conv(g, g.permute(features, 0, 3, 2, 1), key + "mel_proj")
    hidden = g.add(upsampled, mel)
    for i, dilation in enumerate(config["word_boundary_dilations"]):
        block = key + f"blocks.{i}."
        norm = masked_norm(g, hidden, mask, block + "norm")
        conv = boundary_conv(g, norm, block + "conv", dilation)
        gelu = g.net.add_activation(conv, trt.ActivationType.GELU_ERF).get_output(0)
        hidden = g.add(hidden, boundary_conv(g, gelu, block + "pw"))
    values = g.mul(boundary_conv(g, hidden, key + "out"), mask)
    return g.reshape(g.permute(values, 0, 2, 1, 3), 0, 0, 2)


def alignment_heads(g: Network, config: dict[str, Any]) -> None:
    encoder = config["encoder_config"]
    align = config["alignment_head_config"]
    hidden = (g.batch, FRAMES, encoder["hidden_size"])
    timestamps = g.input(TIMESTAMP_STATES, hidden)
    boundaries = g.input(BOUNDARY_STATES, hidden)
    features = g.input("features", (g.batch, 1, MEL_FRAMES, encoder["num_mel_bins"]))
    mask = g.input("mel_mask", (g.batch, 1, MEL_FRAMES, 1))
    layer = align["word_timestamp_layer"]
    key = f"aux_ctc.heads.{layer}.net.1"
    weight = g.weight(key + ".weight").reshape(-1, encoder["hidden_size"]).astype(np.float32)
    bias = g.const(g.weight(key + ".bias").reshape(1, -1).astype(np.float32))
    states = g.net.add_cast(g.reshape(timestamps, -1, weight.shape[1]), trt.float32).get_output(0)
    logits = g.net.add_matrix_multiply(states, trt.MatrixOperation.NONE, g.const(weight), trt.MatrixOperation.TRANSPOSE).get_output(0)
    shape = g.net.add_shape(timestamps).get_output(0)
    sizes = g.concat([g.slice(shape, 0, 2, 0), g.const(np.array([weight.shape[0]], dtype=np.int64))], 0)
    output = g.net.add_shuffle(g.add(logits, bias))
    output.set_input(1, sizes)
    g.output(output.get_output(0), TIMESTAMP_LOGITS)
    g.output(word_boundaries(g, boundaries, features, mask, align), BOUNDARY_LOGITS)
