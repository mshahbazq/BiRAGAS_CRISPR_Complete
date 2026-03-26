"""
BiRAGAS CRISPR Phase 5 Integration
=====================================
Pharma Intervention × CRISPR Integration

Phase 5 is the DRUG DISCOVERY layer — where causal biology becomes pharmacology.
All 5 modules consume CRISPR data:
- TargetRanker: ACE boosts causal evidence, essentiality drives safety, resistance inverted
- DruggabilityScorer: essentiality_tag → genetic_tractability (Tumor-Selective = 0.9)
- EfficacyPredictor: counterfactual/ACE → causal_effect (0.30 weight), ACE → dose_response
- SafetyAssessor: essentiality → 0.25 weight, systemic_toxicity → 0.20, ACE → therapeutic_window
- CombinationAnalyzer: CRISPR-enriched DAG topology drives synergy + resistance blocking

This integration adds 4 modules:
1. CRISPRDrugTargetRanker — unified 9-dimension ranking (5 BiRAGAS + 2 CRISPR + 2 knockout)
2. KnockoutEfficacyInjector — feeds CRISPR KO predictions directly into EfficacyPredictor
3. CRISPRSafetyEnhancer — adds CRISPR-specific safety signals (guide efficiency, off-target)
4. CombinationSynergyUpgrader — upgrades basic synergy with 6-model CRISPR CombinationAgent
"""

__version__ = "1.0.0"

from .crispr_drug_target_ranker import CRISPRDrugTargetRanker
from .knockout_efficacy_injector import KnockoutEfficacyInjector
from .crispr_safety_enhancer import CRISPRSafetyEnhancer
from .combination_synergy_upgrader import CombinationSynergyUpgrader

__all__ = [
    "CRISPRDrugTargetRanker",
    "KnockoutEfficacyInjector",
    "CRISPRSafetyEnhancer",
    "CombinationSynergyUpgrader",
]
