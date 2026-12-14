from typing import Any

import tensorrt as trt

from .network import (
    CACHE,
    FRAMES,
    KEYS,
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
    tokens = g.input("tokens", (g.batch, 1), dtype=trt.int32)
    cos = g.input("cos", (1, 1, 1, dim))
    sin = g.input("sin", (1, 1, 1, dim))
    mask = g.input("audio_bias", (g.batch, 1, 1, FRAMES))
    causal = g.input("causal", (1, 1, 1, KEYS))
    embeddings = g.const(g.weight(root + "embedding.token_embedding.weight"))
    x = g.net.add_gather(embeddings, tokens, 0).get_output(0)
    updates = []
    for i in range(c["num_hidden_layers"]):
        layer = root + f"layers.{i}."
        y = g.norm(x, layer + "self_norm", eps)
        attn = layer + "self_attention."
        q, k, v = [g.heads(t, dim) for t in g.projections(y, tuple(attn + s + "_proj" for s in "qkv"))]
        q = g.rotate(g.norm(q, attn + "q_norm", eps), cos, sin, dim)
        k = g.rotate(g.norm(k, attn + "k_norm", eps), cos, sin, dim)
        updates.extend(g.reshape(t, 1, -1, kv, 1, dim) for t in [k, v])
        k = g.concat([g.input(f"past_k_{i}", (g.batch, kv, CACHE, dim)), k], 2)
        v = g.concat([g.input(f"past_v_{i}", (g.batch, kv, CACHE, dim)), v], 2)
        q = g.reshape(q, 0, kv, heads // kv, dim)
        y = g.reshape(g.attention(q, k, v, causal, dim), 0, 1, width)
        x = g.add(x, g.linear(y, attn + "o_proj"))

        attn = layer + "cross_attention."
        y = g.norm(x, layer + "cross_norm", eps)
        q = g.norm(g.heads(g.linear(y, attn + "q_proj"), dim), attn + "q_norm", eps)
        k = g.input(f"key_{i}", (g.batch, heads, FRAMES, dim))
        v = g.input(f"value_{i}", (g.batch, heads, FRAMES, dim))
        y = g.reshape(g.attention(q, k, v, mask, dim), 0, 1, width)
        x = g.add(x, g.linear(y, attn + "o_proj"))
        y = g.norm(x, layer + "ffn_norm", eps)
        x = g.add(x, g.mlp(y, layer + "ffn", c["mlp_bias"]))
    g.output(g.concat(updates, 0), "updates")
    x = g.norm(x, root + "final_norm", eps)
    g.output(g.linear(x, root + "embedding.token_embedding"), "logits")
