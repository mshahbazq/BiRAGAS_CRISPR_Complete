"""
BiRAGAS CRISPR Phase 7 Integration
=====================================
Inspection & LLM Arbitration × CRISPR Integration

Phase 7 is the terminal QA layer. CRISPR has MASSIVE impact here:
- EvidenceInspector: CRISPR weight 0.85 in Bayesian quality → quality jumps 0.35→0.85
- GapAnalyzer: missing CRISPR = validation gap + insufficient evidence
- LLMArbitrator: CRISPR = strong evidence → saves edges from removal
- ResponseFormatter: perturbation_ace appears in target dossiers

This integration adds 4 modules:
1. CRISPRQualityBooster — quantifies CRISPR impact on quality scores
2. CRISPRGapPrioritizer — prioritizes gaps where CRISPR validation is needed
3. CRISPRArbitrationEnhancer — feeds CRISPR knockout results into arbitration
4. CRISPRReportGenerator — adds CRISPR-specific sections to final clinical report
"""

__version__ = "1.0.0"

from .crispr_quality_booster import CRISPRQualityBooster
from .crispr_gap_prioritizer import CRISPRGapPrioritizer
from .crispr_arbitration_enhancer import CRISPRArbitrationEnhancer
from .crispr_report_generator import CRISPRReportGenerator

__all__ = [
    "CRISPRQualityBooster",
    "CRISPRGapPrioritizer",
    "CRISPRArbitrationEnhancer",
    "CRISPRReportGenerator",
]
