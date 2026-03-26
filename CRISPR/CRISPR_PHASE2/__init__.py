"""
BiRAGAS CRISPR Phase 2 Integration
=====================================
Network Causal Importance × CRISPR Integration

Phase 2 computes centrality metrics and classifies genes into 3 tiers.
CRISPR data from Phase 1 flows through and influences:
- Tier 1 gating (requires causal_tier == 'Validated Driver' from CRISPR ACE)
- Causal evidence scoring (+0.15 bonus for ACE ≤ -0.1)
- Safety profiling (Core Essential penalty -0.3)
- Therapeutic potential (+0.5 for CRISPR alignment)

This integration enhances Phase 2 by:
1. CRISPRCentralityEnhancer — boosts centrality with CRISPR evidence
2. ACETierPromoter — promotes CRISPR-validated drivers to Tier 1
3. CRISPRTargetScorer — enhanced 7-dimension scoring (was 5)
4. Phase2KnockoutBridge — feeds Phase 2 metrics to CRISPR knockout agents
"""

__version__ = "1.0.0"

from .crispr_centrality_enhancer import CRISPRCentralityEnhancer
from .ace_tier_promoter import ACETierPromoter
from .crispr_target_scorer import CRISPRTargetScorer
from .phase2_knockout_bridge import Phase2KnockoutBridge

__all__ = [
    "CRISPRCentralityEnhancer",
    "ACETierPromoter",
    "CRISPRTargetScorer",
    "Phase2KnockoutBridge",
]
