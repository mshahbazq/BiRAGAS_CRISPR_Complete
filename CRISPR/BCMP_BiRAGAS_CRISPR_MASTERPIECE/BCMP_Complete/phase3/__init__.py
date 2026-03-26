"""
BiRAGAS CRISPR Phase 3 Integration
=====================================
Causal Calculus × CRISPR Integration

Phase 3 validates causality, tests edge direction, and detects confounding.
CRISPR data affects Phase 3 in 2 of 3 modules:
- CausalityTester: CRISPR evidence weight 0.85 boosts composite scores
- DirectionalityTester: ACE asymmetry (weight 0.15) orients edges
- ConfoundingChecker: NO CRISPR usage (pure topology)

CRITICAL GAP: Knockout agent does NOT read Phase 3 outputs
(hallucination_flags, causal_test_score, direction_confidence, confounding_score)

This integration fixes 5 gaps:
1. CRISPRHallucinationShield — prevents false positives using CRISPR evidence
2. ACEDirectionValidator — validates edge directions via ACE asymmetry
3. CRISPRConfoundingDetector — adds CRISPR-aware confounding detection
4. Phase3KnockoutIntegrator — feeds Phase 3 QA results to knockout agent
5. CausalQualityReport — generates CRISPR-aware QA report
"""

__version__ = "1.0.0"

from .crispr_hallucination_shield import CRISPRHallucinationShield
from .ace_direction_validator import ACEDirectionValidator
from .crispr_confounding_detector import CRISPRConfoundingDetector
from .phase3_knockout_integrator import Phase3KnockoutIntegrator

__all__ = [
    "CRISPRHallucinationShield",
    "ACEDirectionValidator",
    "CRISPRConfoundingDetector",
    "Phase3KnockoutIntegrator",
]
