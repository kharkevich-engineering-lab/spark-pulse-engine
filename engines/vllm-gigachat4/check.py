#!/usr/bin/env python3
"""Fail the build unless the patched vLLM registers GigaChat4 everywhere it must."""
from vllm.model_executor.models.registry import ModelRegistry

assert "GigaChat4ForCausalLM" in ModelRegistry.get_supported_archs()

import vllm.model_executor.models.gigachat4  # noqa: E402,F401
import vllm.model_executor.models.gigachat4_mtp  # noqa: E402,F401
import vllm.parser.engine.registered_adapters  # noqa: E402,F401
import vllm.parser.gigachat4  # noqa: E402,F401
import vllm.transformers_utils.configs.gigachat4  # noqa: E402,F401
from vllm.renderers.registry import _VLLM_RENDERERS  # noqa: E402
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
from vllm.transformers_utils.configs import GigaChat4Config  # noqa: E402,F401

assert "gigachat4" in _VLLM_RENDERERS
assert "gigachat4" in _CONFIG_REGISTRY
print("gigachat4 registered")
