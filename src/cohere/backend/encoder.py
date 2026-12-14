from typing import Any

import numpy as np
import tensorrt as trt
from tensorrt import ITensor as Tensor

from .alignment import BOUNDARY_STATES, TIMESTAMP_STATES
from .network import (
    FRAMES,
    HALF_FRAMES,
    MEL_FRAMES,
    QUARTER_FRAMES,
    Network,
)


def convolution(g: Network, x: Tensor, key: str, stride: int, groups: int) -> Tensor:
    weight = g.weight(key + ".weight")
    if weight.ndim == 3:
        weight = weight[..., None]
    w = np.ascontiguousarray(weight)
    b = g.weight(key + ".bias")
    g.arrays.extend([w, b])
    layer = g.net.add_convolution_nd(x, w.shape[0], trt.Dims(list(w.shape[2:])), trt.Weights(w), trt.Weights(b))
    layer.stride_nd = trt.Dims([stride, stride])
    layer.padding_nd = trt.Dims([w.shape[2] // 2, w.shape[3] // 2])
    layer.num_groups = groups
    return layer.get_output(0)


def subsample(g: Network, c: dict[str, Any], mask: Tensor, x: Tensor) -> Tensor:
    bins = c["num_mel_bins"]
    channels = c["subsampling_conv_channels"]
    masks = [
        g.input("half_mask", (g.batch, 1, HALF_FRAMES, 1)),
        g.input("quarter_mask", (g.batch, 1, QUARTER_FRAMES, 1)),
        mask,
    ]
    for i, m in enumerate(masks):
        idx = 0 if i == 0 else 3 * i - 1
        x = convolution(
            g,
            x,
            f"encoder.pre_encode.conv.{idx}",
            c["subsampling_conv_stride"],
            1 if i == 0 else channels,
        )
        x = g.mul(x, m)
        if i:
            x = convolution(g, x, f"encoder.pre_encode.conv.{idx + 1}", 1, 1)
            x = g.mul(x, m)
        x = g.silu(x)
    x = g.reshape(g.permute(x, 0, 2, 1, 3), 0, 0, channels * bins // c["subsampling_factor"])
    return g.linear(x, "encoder.pre_encode.out", True)


def conformer_conv(g: Network, x: Tensor, key: str, mask: Tensor, width: int) -> Tensor:
    pair = g.linear(x, key + ".pointwise_conv1", True)
    a = g.slice(pair, 0, width, 2)
    b = g.slice(pair, width, width, 2)
    gated = g.mul(g.mul(a, g.sigmoid(b)), mask)
    x = g.permute(g.reshape(gated, 0, 0, width, 1), 0, 2, 1, 3)
    x = convolution(g, x, key + ".depthwise_conv", 1, width)
    x = g.reshape(g.permute(x, 0, 2, 1, 3), 0, 0, width)
    bn = key + ".batch_norm."
    scale = g.weight(bn + "weight").astype(np.float32) / np.sqrt(g.weight(bn + "running_var").astype(np.float32) + 1e-5)
    shift = g.weight(bn + "bias") - g.weight(bn + "running_mean") * scale
    x = g.add(
        g.mul(x, g.const(scale[None, None].astype(np.float16))),
        g.const(shift[None, None].astype(np.float16)),
    )
    return g.linear(g.silu(x), key + ".pointwise_conv2", True)


def encode(g: Network, config: dict[str, Any]) -> None:
    c = config["encoder_config"]
    width = c["hidden_size"]
    dim = width // c["num_attention_heads"]
    eps = c["rms_norm_eps"]
    factor = c["feed_forward_residual_scale"]
    mask = g.input("frame_mask", (g.batch, 1, FRAMES, 1))
    bias = g.input("audio_bias", (g.batch, 1, 1, FRAMES), dtype=trt.bool)
    cos = g.input("cos", (1, 1, FRAMES, dim))
    sin = g.input("sin", (1, 1, FRAMES, dim))
    features = g.input("features", (g.batch, 1, MEL_FRAMES, c["num_mel_bins"]))
    align = config["alignment_head_config"]
    x = subsample(g, c, mask, features)
    valid = g.reshape(g.permute(mask, 0, 2, 1, 3), 0, 0, 1)
    for i in range(c["num_hidden_layers"]):
        layer = f"encoder.layers.{i}."
        y = g.norm(x, layer + "norm_feed_forward1", eps)
        x = g.add(x, g.scale(g.mlp(y, layer + "feed_forward1", c["mlp_bias"]), factor))
        y = g.norm(x, layer + "norm_self_att", eps)
        attn = layer + "self_attn."
        q, k, v = [g.heads(t, dim) for t in g.projections(y, tuple(attn + "linear_" + s for s in "qkv"))]
        q = g.rotate(g.norm(q, attn + "q_norm", eps), cos, sin, dim)
        k = g.rotate(g.norm(k, attn + "k_norm", eps), cos, sin, dim)
        y = g.attention(q, k, v, bias, dim)
        y = g.reshape(g.permute(y, 0, 2, 1, 3), 0, 0, width)
        x = g.add(x, g.linear(y, attn + "linear_out", True))
        y = g.norm(x, layer + "norm_conv", eps)
        x = g.add(x, conformer_conv(g, y, layer + "conv", valid, width))
        y = g.norm(x, layer + "norm_feed_forward2", eps)
        x = g.add(x, g.scale(g.mlp(y, layer + "feed_forward2", c["mlp_bias"]), factor))

        if i == align["word_timestamp_layer"]:
            g.output(g.net.add_identity(x).get_output(0), TIMESTAMP_STATES)
        if i == align["word_boundary_layer"]:
            g.output(g.net.add_identity(x).get_output(0), BOUNDARY_STATES)

    x = g.norm(x, "encoder.final_norm", eps)
    decoder = "transf_decoder._decoder."
    x = g.linear(x, decoder + "encoder_bridge")
    d = config["decoder_config"]
    cross = [decoder + f"layers.{i}.cross_attention." for i in range(d["num_hidden_layers"])]
    projections = g.projections(x, tuple(key + name + "_proj" for key in cross for name in "kv"))
    for i, key in enumerate(cross):
        k = g.norm(g.heads(projections[2 * i], d["head_dim"]), key + "k_norm", d["rms_norm_eps"])
        v = g.heads(projections[2 * i + 1], d["head_dim"])
        g.output(k, f"key_{i}")
        g.output(v, f"value_{i}")
