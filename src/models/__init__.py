"""
Models package - GNN, LLM, and Hybrid models
"""

from .gnn_model import HybridGAT

try:
    from .llm_wrapper import LightLLMWrapper
    from .hybrid_model import LightHybridModel
    HAS_LLM = True
except ImportError:
    HAS_LLM = False

if HAS_LLM:
    __all__ = [
        'HybridGAT',
        'LightLLMWrapper',
        'LightHybridModel',
    ]
else:
    __all__ = [
        'HybridGAT',
    ]
