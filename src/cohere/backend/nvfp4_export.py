import argparse
import json
from fnmatch import fnmatch
from pathlib import Path
from shutil import copyfile
from typing import Any

import numpy as np
import tensorrt as trt
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tensorrt import ITensor as TrtTensor
from torch import Tensor

from .alignment import alignment_heads
from .decoder import decode
from .encoder import encode
from .models import MODEL_FILES
from .network import DEFAULT_BATCH_SIZE, Network
from .nvfp4 import BLOCK_SIZE, CHECKPOINT_FORMAT, FP4_MAX, FP8_MAX


def pack_weights(weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    blocks = weight.reshape(weight.shape[0], -1, BLOCK_SIZE).float()
    maxima = blocks.abs().amax(dim=-1)
    weight_scale = (maxima.amax().reshape(1) / (FP4_MAX * FP8_MAX)).clamp_min(2**-24).half()
    scales = (maxima / (weight_scale.float() * FP4_MAX)).clamp(max=FP8_MAX).to(torch.float8_e4m3fn)
    scale = (scales.float() * weight_scale.float()).half().float()
    scaled = blocks / scale.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1)
    boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], device=weight.device, dtype=torch.float32)
    absolute = scaled.abs()
    codes = torch.bucketize(absolute, boundaries, out_int32=True)
    ties = (codes % 2 == 1) & (absolute == boundaries[codes.clamp(max=6)])
    signed = (codes.to(torch.uint8) + ties.to(torch.uint8)) | ((scaled < 0).to(torch.uint8) << 3)
    nibbles = signed.reshape(weight.shape)
    packed = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
    return packed.cpu(), scales.view(torch.uint8).cpu(), weight_scale.cpu()


class ExportNetwork(Network):
    def __init__(
        self,
        builder: trt.Builder,
        weights: Any,
        kind: str,
        calibration: dict[str, float],
        tensors: dict[str, Tensor],
    ) -> None:
        super().__init__(builder, weights, DEFAULT_BATCH_SIZE, decode_steps=kind == "decoder")
        self.kind = kind
        self.calibration = calibration
        self.tensors = tensors
        self.index = 0

    def weight(self, key: str) -> np.ndarray:
        if key not in self.tensors:
            self.tensors[key] = self.weights.get_tensor(key)
        return self.tensors[key].half().numpy()

    def projection_weights(self, keys: tuple[str, ...]) -> tuple[TrtTensor, tuple[int, ...]]:
        if self.kind == "alignment":
            return super().projection_weights(keys)
        weights = [self.weights.get_tensor(key + ".weight").half() for key in keys]
        widths = tuple(weight.shape[0] for weight in weights)
        joined = weights[0] if len(weights) == 1 else torch.cat(weights)
        matrix = joined.reshape(sum(widths), -1)
        packed, scales, scale = pack_weights(matrix.to("cuda"))
        maximum = self.calibration.pop(f"{self.kind}_{self.index}")
        self.index += 1
        prefix = f"nvfp4.{keys[0]}."
        self.tensors.update(
            {
                prefix + "packed": packed,
                prefix + "scales": scales,
                prefix + "weight_scale": scale,
                prefix + "activation_scale": torch.tensor([max(maximum, 0.01) / (FP4_MAX * FP8_MAX)], dtype=torch.float16),
                prefix + "widths": torch.tensor(widths, dtype=torch.int32),
            }
        )
        return self.const(matrix.numpy()), widths


@torch.inference_mode()
def export(source: Path, destination: Path, activation_maxima: dict[str, float]) -> None:
    config = json.loads((source / "config.json").read_text())
    calibration = activation_maxima.copy()
    tensors: dict[str, Tensor] = {}
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    with safe_open(source / "model.safetensors", framework="pt", device="cpu") as weights:
        for kind, populate in (("encoder", encode), ("decoder", decode), ("alignment", alignment_heads)):
            graph = ExportNetwork(builder, weights, kind, calibration, tensors)
            populate(graph, config)
            del graph
        if calibration:
            raise ValueError(f"Unused NVFP4 activation maxima: {sorted(calibration)}")
        destination.mkdir(parents=True, exist_ok=True)
        save_file(tensors, destination / "model.safetensors", metadata={"format": "pt", "cohere_trt_format": CHECKPOINT_FORMAT})
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if path.is_file() and relative.as_posix() != "model.safetensors" and any(fnmatch(relative.as_posix(), pattern) for pattern in MODEL_FILES):
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(path, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("activation_maxima", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    export(args.source, args.destination, json.loads(args.activation_maxima.read_text()))


if __name__ == "__main__":
    main()
