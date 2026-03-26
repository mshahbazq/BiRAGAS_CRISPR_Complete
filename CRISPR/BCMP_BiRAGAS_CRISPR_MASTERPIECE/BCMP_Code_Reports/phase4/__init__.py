"""
BiRAGAS CRISPR Phase 4 Integration
=====================================
In-Silico Perturbation × CRISPR Agentic Engine Integration

Phase 4 is where CRISPR has the MOST direct impact:
- CounterfactualSimulator uses ACE for do-calculus baseline
- ResistanceMechanismIdentifier detects drug resistance on CRISPR-informed DAG
- CompensationPathwayAnalyzer recommends co-targets

The CRISPR Agentic Engine REPLACES Phase 4 basic modules with:
- 7-method ensemble (vs 1 method)
- 177K-scale sparse matrix O(1) (vs O(V+E) per knockout)
- Monte Carlo uncertainty (vs no CI)
- Vectorized combinations (vs sequential graph surgery)

This integration bridges them:
1. AttributeHarmonizer — fixes confidence_score vs confidence incompatibility
2. Phase4EngineAdapter — wraps CRISPR engines as Phase 4 drop-in replacements
3. ResistanceEnhancer — combines Phase 4 detailed resistance with agentic inline
4. CompensationBridge — feeds Phase 4 co-targets to combination agent
"""

__version__ = "1.0.0"

from .attribute_harmonizer import AttributeHarmonizer
from .phase4_engine_adapter import Phase4EngineAdapter
from .resistance_enhancer import ResistanceEnhancer
from .compensation_bridge import CompensationBridge

__all__ = [
    "AttributeHarmonizer",
    "Phase4EngineAdapter",
    "ResistanceEnhancer",
    "CompensationBridge",
]
