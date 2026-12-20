#!/usr/bin/env python3
"""Fail the build unless the patched vLLM carries Muse Glimmer 1.5 and what it calls."""
import inspect

from vllm.model_executor.models.registry import ModelRegistry

assert "MuseGlimmerForCausalLM" in ModelRegistry.get_supported_archs()

import vllm.model_executor.models.muse_glimmer as model  # noqa: E402
import vllm.reasoning.muse_glimmer_reasoning_parser  # noqa: E402,F401
import vllm.tool_parsers.muse_glimmer_tool_parser  # noqa: E402,F401
from vllm.multimodal.processing.context import BaseProcessingInfo  # noqa: E402

# 1.5's vision tower is what the pull request adds; 1.0 has no such switch.
assert "use_ij_pos_encoding" in inspect.getsource(model)
assert hasattr(BaseProcessingInfo, "_get_effective_mm_processor_kwargs")
print("muse glimmer 1.5 present")
