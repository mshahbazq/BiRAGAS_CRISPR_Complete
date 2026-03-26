"""
BiRAGAS CRISPR Phase 6 Integration
=====================================
Comparative Evolution × CRISPR Integration

Phase 6 stratifies patients and identifies conserved causal motifs.
CRISPR data is currently used ONLY INDIRECTLY (through DAG topology).
All 3 modules treat CRISPR-validated and computational edges equally.

This integration adds CRISPR-awareness to all 3 modules:
1. CRISPRWeightedStratifier — Jaccard weighted by ACE/confidence instead of binary
2. CRISPRDriverComparator — annotates unique drivers with CRISPR essentiality flags
3. CRISPRMotifValidator — scores motifs by CRISPR validation fraction
4. SubtypeKnockoutMapper — maps patient subtypes to subtype-specific knockout targets
"""

__version__ = "1.0.0"

from .crispr_weighted_stratifier import CRISPRWeightedStratifier
from .crispr_driver_comparator import CRISPRDriverComparator
from .crispr_motif_validator import CRISPRMotifValidator
from .subtype_knockout_mapper import SubtypeKnockoutMapper

__all__ = [
    "CRISPRWeightedStratifier",
    "CRISPRDriverComparator",
    "CRISPRMotifValidator",
    "SubtypeKnockoutMapper",
]
