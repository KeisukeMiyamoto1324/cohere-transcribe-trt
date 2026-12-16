import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import tensorrt as trt
import torch
from filelock import FileLock
from safetensors import safe_open

from .alignment import alignment_heads
from .decoder import decode
from .encoder import encode
from .network import DEFAULT_BATCH_SIZE, Network
from .nvfp4 import CHECKPOINT_FORMAT, NVFP4Network

LOGGER = trt.Logger(trt.Logger.WARNING)


def build(path: Path, kind: str, max_batch_size: int) -> trt.IHostMemory:
    config = json.loads((path / "config.json").read_text())
    builder = trt.Builder(LOGGER)
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as weights:
        checkpoint_format = (weights.metadata() or {}).get("cohere_trt_format")
        if checkpoint_format is not None and checkpoint_format != CHECKPOINT_FORMAT:
            raise ValueError(f"Unsupported checkpoint format: {checkpoint_format}")
        quantized = checkpoint_format == CHECKPOINT_FORMAT and kind != "alignment"
        if quantized and torch.cuda.get_device_capability()[0] < 10:
            raise RuntimeError("NVFP4 requires an NVIDIA Blackwell or newer GPU")
        graph_type = NVFP4Network if quantized else Network
        graph = graph_type(builder, weights, max_batch_size, decode_steps=kind == "decoder")
        {"encoder": encode, "decoder": decode, "alignment": alignment_heads}[kind](graph, config)
        settings = builder.create_builder_config()
        settings.add_optimization_profile(graph.profile)
        if graph.step_profile is not None:
            settings.add_optimization_profile(graph.step_profile)
        workspace_gib = 2 if max_batch_size <= DEFAULT_BATCH_SIZE else 8
        settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gib << 30)
        settings.builder_optimization_level = 5
        plan = builder.build_serialized_network(graph.net, settings)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build {kind}")
    return plan


def cached_plan(path: Path, kind: str, max_batch_size: int = DEFAULT_BATCH_SIZE) -> Path:
    properties = torch.cuda.get_device_properties()
    gpu = properties.name.replace(" ", "_")
    directory = Path(os.environ.get("COHERE_TRT_CACHE", Path.home() / ".cache" / "cohere-transcribe-trt"))
    directory = directory / path.name / f"{gpu}-{properties.uuid}-{trt.__version__}-v1"
    if max_batch_size != DEFAULT_BATCH_SIZE:
        directory /= f"batch-{max_batch_size}"
    directory.mkdir(parents=True, exist_ok=True)
    plan_name = {"encoder": "encoder-v6", "decoder": "decoder-v7", "alignment": "alignment-v4"}[kind]
    target = directory / f"{plan_name}.plan"
    with FileLock(str(target) + ".lock"):
        if not target.exists():
            plan = build(path, kind, max_batch_size)
            with NamedTemporaryFile(dir=directory, delete=False) as temp:
                temp.write(memoryview(plan))
            os.replace(temp.name, target)
    return target


class Engine:
    def __init__(self, path: Path, kind: str, max_batch_size: int) -> None:
        self.device = torch.device("cuda", torch.cuda.current_device())
        plan = cached_plan(path, kind, max_batch_size)
        self.runtime = trt.Runtime(LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(plan.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Invalid TensorRT plan: {plan}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Cannot allocate TensorRT context: {plan}")
        output_names = [name for name in self.engine if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT]
        self.aliases = {name: source for name in output_names if (source := self.engine.get_aliased_input_tensor(name))}
        self.outputs = [name for name in output_names if name not in self.aliases]
        dtypes = {trt.float16: torch.float16, trt.float32: torch.float32}
        self.output_dtypes = {name: dtypes[self.engine.get_tensor_dtype(name)] for name in self.outputs}
        self.contexts = {0: self.context}

    def bind(self, inputs: dict[str, torch.Tensor], *, profile: int = 0, stream: int = 0) -> dict[str, torch.Tensor]:
        if profile not in self.contexts:
            context = self.engine.create_execution_context(trt.ExecutionContextAllocationStrategy.ON_PROFILE_CHANGE)
            if context is None or not context.set_optimization_profile_async(profile, stream):
                raise RuntimeError(f"Cannot initialize TensorRT profile {profile}")
            self.contexts[profile] = context
        context = self.context = self.contexts[profile]
        for name, t in inputs.items():
            if not t.is_contiguous() or t.device != self.device:
                raise ValueError(f"{name} must be contiguous on {self.device}")
            if not context.set_input_shape(name, tuple(t.shape)):
                raise ValueError(f"Unsupported {name} dimensions: {t.shape}")
            context.set_tensor_address(name, t.data_ptr())
        for name, source in self.aliases.items():
            context.set_tensor_address(name, inputs[source].data_ptr())
        outputs = {}
        for name in self.outputs:
            dims = context.get_tensor_shape(name)
            shape = tuple(dims[i] for i in range(len(dims)))
            out = torch.empty(shape, device=self.device, dtype=self.output_dtypes[name])
            context.set_tensor_address(name, out.data_ptr())
            outputs[name] = out
        return outputs

    def execute(self, stream: int) -> None:
        if not self.context.execute_async_v3(stream):
            raise RuntimeError("TensorRT execution failed")
