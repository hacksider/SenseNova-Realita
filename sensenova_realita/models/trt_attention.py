"""Optional TensorRT attention for the single-GPU Realita transformer."""

import logging
import math

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)


def optional_attention(fallback):
    """Share the engine across layers, disabling it after any backend failure."""
    try:
        engine = TensorRTAttention()
    except Exception as error:
        LOGGER.warning("Using PyTorch attention. TensorRT unavailable (%s)", error)
        return fallback
    LOGGER.info(
        "TensorRT attention ready for sequences up to %d tokens", engine.max_length
    )

    def attention(q, k, v):
        nonlocal engine
        if engine is not None and max(q.shape[1], k.shape[1]) <= engine.max_length:
            try:
                return engine(q, k, v)
            except Exception as error:
                LOGGER.warning("Switching to PyTorch attention (%s)", error)
                engine = None
        return fallback(q, k, v)

    return attention


class TensorRTAttention:
    """Reuse one dynamic engine for all blocks on the inference stream."""

    def __init__(self, heads=56, dim=128):
        import tensorrt as trt

        self.logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(self.logger)
        network = builder.create_network()
        config = builder.create_builder_config()
        config.builder_optimization_level = 3
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024 << 20)
        profile = builder.create_optimization_profile()
        self.max_length = 4096
        self.shape = (heads, dim)
        inputs = []
        for name in ("q", "k", "v"):
            tensor = network.add_input(name, trt.bfloat16, (1, -1, heads, dim))
            tensor.set_dimension_name(1, "query" if name == "q" else "context")
            profile.set_shape(
                name, *((1, n, heads, dim) for n in (1, 1024, self.max_length))
            )
            transpose = network.add_shuffle(tensor)
            transpose.first_transpose = (0, 2, 1, 3)
            inputs.append(transpose.get_output(0))
        config.add_optimization_profile(profile)
        # TensorRT's attention layer expects an already scaled query.
        scale = network.add_constant(
            (1, 1, 1, 1), np.array([1 / math.sqrt(dim)], dtype=np.float32)
        )
        factor = network.add_cast(scale.get_output(0), trt.bfloat16)
        inputs[0] = network.add_elementwise(
            inputs[0], factor.get_output(0), trt.ElementWiseOperation.PROD
        ).get_output(0)
        attention = network.add_attention_v2(
            *inputs, trt.AttentionNormalizationOp.SOFTMAX, trt.CausalMaskKind.NONE
        )
        output = network.add_shuffle(attention.get_output(0))
        output.first_transpose = (0, 2, 1, 3)
        output.get_output(0).name = "out"
        network.mark_output(output.get_output(0))
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT could not build the attention engine")
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        self.context = self.engine.create_execution_context()

    def __call__(self, q, k, v):
        if (
            any(
                t.ndim != 4
                or t.shape[0] != 1
                or t.shape[2:] != self.shape
                or not t.is_cuda
                or t.dtype != torch.bfloat16
                or not 1 <= t.shape[1] <= self.max_length
                for t in (q, k, v)
            )
            or k.shape != v.shape
        ):
            raise ValueError("input outside the TensorRT attention profile")
        q = q.contiguous()
        k, v = k.contiguous(), v.contiguous()
        out = torch.empty_like(q)
        for name, tensor in (("q", q), ("k", k), ("v", v), ("out", out)):
            if name != "out" and not self.context.set_input_shape(
                name, tuple(tensor.shape)
            ):
                raise RuntimeError(f"invalid TensorRT shape for {name}")
            if not self.context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError(f"could not bind TensorRT tensor {name}")
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT attention failed")
        return out
