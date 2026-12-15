import numpy as np
import tensorrt as trt
from tensorrt import ITensor as Tensor

from .network import Network

CHECKPOINT_FORMAT = "cohere-transcribe-trt-nvfp4-v1"
BLOCK_SIZE = 16
FP4_MAX = 6
FP8_MAX = 448


class NVFP4Network(Network):
    def packed_constant(self, data: np.ndarray, shape: tuple[int, int], dtype: trt.DataType) -> Tensor:
        array = np.ascontiguousarray(data)
        self.arrays.append(array)
        weights = trt.Weights(dtype, array.ctypes.data, shape[0] * shape[1])
        return self.net.add_constant(shape, weights).get_output(0)

    def dequantize(self, data: Tensor, scales: Tensor, global_scale: Tensor) -> Tensor:
        blocks = self.net.add_dequantize(scales, global_scale, trt.float16).get_output(0)
        return self.net.add_dequantize(data, blocks, trt.float16).get_output(0)

    def projection_weights(self, keys: tuple[str, ...]) -> tuple[Tensor, tuple[int, ...]]:
        prefix = f"nvfp4.{keys[0]}."
        packed = self.weights.get_tensor(prefix + "packed").numpy()
        scales = self.weights.get_tensor(prefix + "scales").numpy()
        widths = tuple(self.weights.get_tensor(prefix + "widths").tolist())
        rows, blocks = scales.shape
        columns = blocks * BLOCK_SIZE
        if len(widths) != len(keys) or sum(widths) != rows or packed.shape != (rows, columns // 2):
            raise ValueError(f"Invalid NVFP4 projection: {keys[0]}")
        data = self.packed_constant(packed, (rows, columns), trt.fp4)
        local = self.packed_constant(scales, (rows, blocks), trt.fp8)
        global_scale = self.const(self.weight(prefix + "weight_scale"))
        return self.dequantize(data, local, global_scale), widths

    def projection_input(self, rows: Tensor, key: str) -> Tensor:
        scale = self.const(self.weight(f"nvfp4.{key}.activation_scale"))
        quant = self.net.add_dynamic_quantize(rows, 1, BLOCK_SIZE, trt.fp4, trt.fp8)
        quant.set_input(1, scale)
        return self.dequantize(quant.get_output(0), quant.get_output(1), scale)
