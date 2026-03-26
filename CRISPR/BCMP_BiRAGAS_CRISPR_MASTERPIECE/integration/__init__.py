"""
BiRAGAS × CRISPR Unified Integration System
===============================================
Ayass Bioscience LLC | Version 1.0.0

Bridges THREE systems into ONE autonomous pipeline:

System A: CRISPR Agentic Engine v2.0 (11 files, 10 agents)
    → 177K knockouts, 7-method ensemble, 6 synergy models, 15-stream ACE

System B: CRISPR MultiKnockout Engine v1.0 (5 files)
    → 5-method ensemble, 12-stream ACE, Brunello integrator

System C: BiRAGAS Causality Framework (39 files, 7 phases, 23 modules)
    → Causal DAG construction, MR validation, drug target ranking

Integration Architecture:
    UnifiedCRISPRPipeline (master)
    ├── BiRAGASBridge — connects Phase 1-7 modules to CRISPR engines
    ├── EngineSelector — picks v1.0, v2.0, or Mega based on scale
    ├── ResultMerger — combines outputs from all systems
    └── IntegrationValidator — verifies cross-system compatibility
"""

__version__ = "1.0.0"

from .unified_pipeline import UnifiedCRISPRPipeline
from .biragas_bridge import BiRAGASBridge
from .engine_selector import EngineSelector
from .result_merger import ResultMerger

__all__ = [
    "UnifiedCRISPRPipeline",
    "BiRAGASBridge",
    "EngineSelector",
    "ResultMerger",
]
