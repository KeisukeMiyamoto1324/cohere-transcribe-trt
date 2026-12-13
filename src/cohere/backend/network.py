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
CACHE = (1, 128, 512)
KEYS = (2, 129, 513)


class Network:
    def __init__(self, builder: trt.Builder, weights: Any, max_batch_size: int) -> None:
        self.batch = (1, min(max_batch_size, 64), max_batch_size)
        self.net = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        self.profile = builder.create_optimization_profile()
        self.weights = weights
        self.arrays: list[np.ndarray] = []

    def input(
        self,
        name: str,
        dims: tuple[int | tuple[int, int, int], ...],
        *,
        dtype: trt.DataType = trt.float16,
    ) -> Tensor:
        shape = trt.Dims([s if isinstance(s, int) else -1 for s in dims])
        tensor = self.net.add_input(name, dtype, shape)
        sizes = [(d, d, d) if isinstance(d, int) else d for d in dims]
        self.profile.set_shape(
            name, *(trt.Dims(list(size)) for size in zip(*sizes, strict=True))
        )
        return tensor

    def output(self, x: Tensor, name: str) -> None:
        x.name = name
        self.net.mark_output(x)

    def weight(self, key: str) -> np.ndarray:
        return self.weights.get_tensor(key).half().numpy()

    def const(self, data: np.ndarray) -> Tensor:
        data = np.ascontiguousarray(data)
        self.arrays.append(data)
        return self.net.add_constant(
            trt.Dims(list(data.shape)), trt.Weights(data)
        ).get_output(0)

    def reshape(self, x: Tensor, *dims: int) -> Tensor:
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = trt.Dims(list(dims))
        return layer.get_output(0)

    def permute(self, x: Tensor, *order: int) -> Tensor:
        layer = self.net.add_shuffle(x)
        layer.first_transpose = trt.Permutation(list(order))
        return layer.get_output(0)

    def gather(self, x: Tensor, indices: np.ndarray, axis: int) -> Tensor:
        return self.net.add_gather(
            x, self.const(indices.astype(np.int32)), axis
        ).get_output(0)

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
        w = self.weight(key + ".weight")
        w = w.reshape(1, w.shape[0], -1)
        out = self.net.add_matrix_multiply(
            x, Mat.NONE, self.const(w), Mat.TRANSPOSE
        ).get_output(0)
        if bias:
            out = self.add(out, self.const(self.weight(key + ".bias")[None, None]))
        return out

    def norm(self, x: Tensor, key: str, eps: float) -> Tensor:
        rank = len(x.shape)
        value = self.net.add_cast(x, trt.float32).get_output(0)
        avg = self.net.add_reduce(
            self.mul(value, value), trt.ReduceOperation.AVG, 1 << (rank - 1), True
        ).get_output(0)
        var = self.add(avg, self.const(np.full((1,) * rank, eps, np.float32)))
        inv = self.net.add_unary(var, trt.UnaryOperation.RECIP).get_output(0)
        inv_std = self.net.add_unary(inv, trt.UnaryOperation.SQRT).get_output(0)
        norm = self.net.add_cast(self.mul(value, inv_std), trt.float16).get_output(0)
        return self.mul(
            norm,
            self.const(self.weight(key + ".weight").reshape((1,) * (rank - 1) + (-1,))),
        )

    def mlp(self, x: Tensor, key: str, bias: bool) -> Tensor:
        gate = self.silu(self.linear(x, key + ".gate_proj", bias))
        up = self.linear(x, key + ".up_proj", bias)
        return self.linear(self.mul(gate, up), key + ".down_proj", bias)

    def heads(self, x: Tensor, dim: int) -> Tensor:
        return self.permute(self.reshape(x, 0, 0, -1, dim), 0, 2, 1, 3)

    def rotate(self, x: Tensor, cos: Tensor, sin: Tensor, dim: int) -> Tensor:
        swapped = self.gather(x, np.roll(np.arange(dim), dim // 2), 3)
        return self.add(self.mul(x, cos), self.mul(swapped, sin))

    def attention(
        self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor, dim: int
    ) -> Tensor:
        scores = self.net.add_matrix_multiply(
            self.scale(q, dim**-0.5), Mat.NONE, k, Mat.TRANSPOSE
        ).get_output(0)
        softmax = self.net.add_softmax(self.add(scores, mask))
        softmax.axes = 1 << 3
        return self.net.add_matrix_multiply(
            softmax.get_output(0), Mat.NONE, v, Mat.NONE
        ).get_output(0)
