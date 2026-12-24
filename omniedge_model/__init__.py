"""OmniEdge-Hybrid model package combining Gemma 4 E4B & Qwen 3.5 innovations."""

from .configuration_omniedge import OmniEdgeConfig
from .modeling_omniedge import OmniEdgeModel, OmniEdgeForCausalLM

__all__ = ["OmniEdgeConfig", "OmniEdgeModel", "OmniEdgeForCausalLM"]
