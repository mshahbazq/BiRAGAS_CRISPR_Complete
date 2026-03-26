"""
BiRAGAS CRISPR Phase 1 Integration
=====================================
Mechanistic integration between Phase 1 (Causality Foundation)
and CRISPR screening/Perturb-seq data.

Fixes 8 identified gaps:
1. MAGeCK → CausalDrivers_Ranked.csv converter
2. Essentiality classification from screening data
3. Drug-gene table generation
4. Column name harmonization
5. ACE score calibration from MAGeCK
6. MR + CRISPR corroboration logic
7. BAGEL2 essentiality integration
8. CRISPRcleanr bias correction flag

Modules:
    ScreeningToPhase1 — Converts MAGeCK outputs to Phase 1 input files
    Phase1CRISPREnricher — Enriches DAG with CRISPR during Phase 1
    MRCRISPRCorroborator — Cross-validates MR and CRISPR evidence
    Phase1QualityGate — Pre-flight validation before Phase 1
"""

__version__ = "1.0.0"

from .screening_converter import ScreeningToPhase1
from .phase1_enricher import Phase1CRISPREnricher
from .mr_crispr_corroborator import MRCRISPRCorroborator
from .quality_gate import Phase1QualityGate

__all__ = [
    "ScreeningToPhase1",
    "Phase1CRISPREnricher",
    "MRCRISPRCorroborator",
    "Phase1QualityGate",
]
