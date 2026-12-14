from typing import Any

import numpy as np
import tensorrt as trt

from .network import (
    CACHE,
    FRAMES,
    TOKENS,
    Network,
)


def decode(g: Network, config: dict[str, Any]) -> None:
    c = config["decoder_config"]
    dim = c["head_dim"]
    heads = c["num_attention_heads"]
    kv = c["num_key_value_heads"]
    width = c["hidden_size"]
    eps = c["rms_norm_eps"]
    root = "transf_decoder._decoder."
    tokens = g.input("tokens", (g.batch, TOKENS), dtype=trt.int32, step_axis=1)
    cos = g.input("cos", (TOKENS[2], dim // 2))
    sin = g.input("sin", (TOKENS[2], dim // 2))
    mask = g.input("audio_bias", (g.batch, 1, 1, FRAMES), dtype=trt.bool)
    position = g.input("position", (g.batch,), dtype=trt.int32)
    positions = g.input("positions", (g.batch, TOKENS), dtype=trt.int32, step_axis=1)
    steps = g.slice(g.net.add_shape(tokens).get_output(0), 1, 1, 0)
    length = g.add(position, g.net.add_cast(steps, trt.int32).get_output(0))
    embeddings = g.const(g.weight(root + "embedding.token_embedding.weight"))
    x = g.net.add_gather(embeddings, tokens, 0).get_output(0)
    for i in range(c["num_hidden_layers"]):
        layer = root + f"layers.{i}."
        y = g.norm(x, layer + "self_norm", eps)
        attn = layer + "self_attention."
        q, k, v = [g.heads(t, dim) for t in g.projections(y, tuple(attn + s + "_proj" for s in "qkv"))]
        q = rotary(g, g.norm(q, attn + "q_norm", eps), cos, sin, positions)
        k = rotary(g, g.norm(k, attn + "k_norm", eps), cos, sin, positions)
        k = update_cache(g, k, position, kv, dim, f"k_{i}")
        v = update_cache(g, v, position, kv, dim, f"v_{i}")
        attention = g.net.add_attention_v2(g.scale(q, dim**-0.5), k, v, trt.AttentionNormalizationOp.SOFTMAX, trt.CausalMaskKind.LOWER_RIGHT)
        attention.key_value_lengths = length
        y = g.reshape(g.permute(attention.get_output(0), 0, 2, 1, 3), 0, 0, width)
        x = g.add(x, g.linear(y, attn + "o_proj"))

        attn = layer + "cross_attention."
        y = g.norm(x, layer + "cross_norm", eps)
        q = g.norm(g.heads(g.linear(y, attn + "q_proj"), dim), attn + "q_norm", eps)
        k = g.input(f"key_{i}", (g.batch, heads, FRAMES, dim))
        v = g.input(f"value_{i}", (g.batch, heads, FRAMES, dim))
        y = g.reshape(g.permute(g.attention(q, k, v, mask, dim), 0, 2, 1, 3), 0, 0, width)
        x = g.add(x, g.linear(y, attn + "o_proj"))
        y = g.norm(x, layer + "ffn_norm", eps)
        x = g.add(x, g.mlp(y, layer + "ffn", c["mlp_bias"]))
    x = g.norm(g.gather(x, np.array([-1]), 1), root + "final_norm", eps)
    g.output(g.linear(x, root + "embedding.token_embedding"), "logits")


def update_cache(g: Network, update: trt.ITensor, position: trt.ITensor, heads: int, dim: int, name: str) -> trt.ITensor:
    cache = g.input(f"past_{name}", (g.batch, heads, CACHE[2], dim))
    result = g.net.add_kv_cache_update(cache, update, position, trt.KVCacheMode.LINEAR).get_output(0)
    g.output(result, f"present_{name}")
    return result


def rotary(g: Network, x: trt.ITensor, cos: trt.ITensor, sin: trt.ITensor, positions: trt.ITensor) -> trt.ITensor:
    layer = g.net.add_rotary_embedding(x, cos, sin, False, 0)
    layer.set_input(3, positions)
    return layer.get_output(0)
