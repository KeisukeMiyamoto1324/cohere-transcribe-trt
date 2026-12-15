from typing import Any

import numpy as np
import tensorrt as trt
from tensorrt import ITensor as Tensor

Op = trt.ElementWiseOperation
Mat = trt.MatrixOperation


DEFAULT_BATCH_SIZE = 16
MEL_FRAMES = (1, 1600, 3520)
HALF_FRAMES = (1, 800, 1760)
QUARTER_FRAMES = (1, 400, 880)
FRAMES = (1, 200, 440)
CACHE = (64, 64, 512)
TOKENS = (1, 1, 512)


class Network:
    def __init__(self, builder: trt.Builder, weights: Any, max_batch_size: int, decode_steps: bool = False) -> None:
        self.batch = (1, min(max_batch_size, 64), max_batch_size)
        self.net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        self.profile = builder.create_optimization_profile()
        self.step_profile = builder.create_optimization_profile() if decode_steps else None
        self.weights = weights
        self.arrays: list[np.ndarray] = []
        self.dimensions = {
            self.batch: "batch",
            MEL_FRAMES: "mel_frames",
            HALF_FRAMES: "half_frames",
            QUARTER_FRAMES: "quarter_frames",
            FRAMES: "audio_frames",
            CACHE: "cache_frames",
            TOKENS: "query_tokens",
        }

    def input(
        self,
        name: str,
        dims: tuple[int | tuple[int, int, int], ...],
        *,
        dtype: trt.DataType = trt.float16,
        step_axis: int | None = None,
    ) -> Tensor:
        shape = trt.Dims([s if isinstance(s, int) else -1 for s in dims])
        tensor = self.net.add_input(name, dtype, shape)
        for axis, size in enumerate(dims):
            if size in self.dimensions:
                tensor.set_dimension_name(axis, self.dimensions[size])
        sizes = [(d, d, d) if isinstance(d, int) else d for d in dims]
        self.profile.set_shape(name, *(trt.Dims(list(size)) for size in zip(*sizes, strict=True)))
        if self.step_profile is not None:
            step_sizes = [(size[1],) * 3 if size == self.batch or axis == step_axis else size for axis, size in enumerate(sizes)]
            self.step_profile.set_shape(name, *(trt.Dims(list(size)) for size in zip(*step_sizes, strict=True)))
        return tensor

    def output(self, x: Tensor, name: str) -> None:
        x.name = name
        self.net.mark_output(x)

    def weight(self, key: str) -> np.ndarray:
        return self.weights.get_tensor(key).half().numpy()

    def const(self, data: np.ndarray) -> Tensor:
        data = np.ascontiguousarray(data)
        self.arrays.append(data)
        return self.net.add_constant(trt.Dims(list(data.shape)), trt.Weights(data)).get_output(0)

    def reshape(self, x: Tensor, *dims: int) -> Tensor:
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = trt.Dims(list(dims))
        return layer.get_output(0)

    def permute(self, x: Tensor, *order: int) -> Tensor:
        layer = self.net.add_shuffle(x)
        layer.first_transpose = trt.Permutation(list(order))
        return layer.get_output(0)

    def gather(self, x: Tensor, indices: np.ndarray, axis: int) -> Tensor:
        return self.net.add_gather(x, self.const(indices.astype(np.int32)), axis).get_output(0)

    def slice(self, x: Tensor, start: int, size: int, axis: int) -> Tensor:
        layer = self.net.add_slice(x, (start,), (size,), (1,))
        layer.axes = (axis,)
        return layer.get_output(0)

    def concat(self, values: list[Tensor], axis: int) -> Tensor:
        layer = self.net.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def add(self, x: Tensor, y: Tensor) -> Tensor:
        return self.net.add_elementwise(x, y, Op.SUM).get_output(0)

    def mul(self, x: Tensor, y: Tensor) -> Tensor:
        return self.net.add_elementwise(x, y, Op.PROD).get_output(0)

    def scale(self, x: Tensor, value: float) -> Tensor:
        return self.mul(x, self.const(np.full((1,) * len(x.shape), value, np.float16)))

    def sigmoid(self, x: Tensor) -> Tensor:
        return self.net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)

    def silu(self, x: Tensor) -> Tensor:
        return self.mul(x, self.sigmoid(x))

    def linear(self, x: Tensor, key: str, bias: bool = False) -> Tensor:
        return self.project(x, (key,), bias)[0]

    def projection_weights(self, keys: tuple[str, ...]) -> tuple[Tensor, tuple[int, ...]]:
        weights = [self.weight(key + ".weight") for key in keys]
        widths = tuple(weight.shape[0] for weight in weights)
        joined = weights[0] if len(weights) == 1 else np.concatenate(weights)
        return self.const(joined.reshape(sum(widths), -1)), widths

    def projection_input(self, rows: Tensor, key: str) -> Tensor:
        return rows

    def project(self, x: Tensor, keys: tuple[str, ...], bias: bool) -> tuple[Tensor, tuple[int, ...]]:
        weight, widths = self.projection_weights(keys)
        rows = self.projection_input(self.reshape(x, -1, weight.shape[1]), keys[0])
        out = self.net.add_matrix_multiply(rows, Mat.NONE, weight, Mat.TRANSPOSE).get_output(0)
        if bias:
            offsets = [self.weight(key + ".bias") for key in keys]
            offset = offsets[0] if len(offsets) == 1 else np.concatenate(offsets)
            out = self.add(out, self.const(offset[None]))
        shape = self.net.add_shape(x).get_output(0)
        prefix = self.slice(shape, 0, 2, 0)
        sizes = self.concat([prefix, self.const(np.array([weight.shape[0]], dtype=np.int64))], 0)
        reshape = self.net.add_shuffle(out)
        reshape.set_input(1, sizes)
        return reshape.get_output(0), widths

    def projections(self, x: Tensor, keys: tuple[str, ...], bias: bool = False) -> list[Tensor]:
        joined, widths = self.project(x, keys, bias)
        outputs = []
        start = 0
        for width in widths:
            outputs.append(self.slice(joined, start, width, 2))
            start += width
        return outputs

    def norm(self, x: Tensor, key: str, eps: float) -> Tensor:
        rank = len(x.shape)
        value = self.net.add_cast(x, trt.float32).get_output(0)
        avg = self.net.add_reduce(self.mul(value, value), trt.ReduceOperation.AVG, 1 << (rank - 1), True).get_output(0)
        var = self.add(avg, self.const(np.full((1,) * rank, eps, np.float32)))
        inv = self.net.add_unary(var, trt.UnaryOperation.RECIP).get_output(0)
        inv_std = self.net.add_unary(inv, trt.UnaryOperation.SQRT).get_output(0)
        norm = self.net.add_cast(self.mul(value, inv_std), trt.float16).get_output(0)
        return self.mul(
            norm,
            self.const(self.weight(key + ".weight").reshape((1,) * (rank - 1) + (-1,))),
        )

    def mlp(self, x: Tensor, key: str, bias: bool) -> Tensor:
        gate, up = self.projections(x, (key + ".gate_proj", key + ".up_proj"), bias)
        return self.linear(self.mul(self.silu(gate), up), key + ".down_proj", bias)

    def heads(self, x: Tensor, dim: int) -> Tensor:
        return self.permute(self.reshape(x, 0, 0, -1, dim), 0, 2, 1, 3)

    def rotate(self, x: Tensor, cos: Tensor, sin: Tensor, dim: int) -> Tensor:
        swapped = self.gather(x, np.roll(np.arange(dim), dim // 2), 3)
        return self.add(self.mul(x, cos), self.mul(swapped, sin))

    def attention(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor, dim: int) -> Tensor:
        attention = self.net.add_attention_v2(self.scale(q, dim**-0.5), k, v, trt.AttentionNormalizationOp.SOFTMAX, trt.CausalMaskKind.NONE)
        attention.mask = mask
        return attention.get_output(0)
