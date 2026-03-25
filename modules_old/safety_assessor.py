"""
Phase 5: PHARMA INTERVENTION — Module 4
SafetyAssessor (INTENT I_03 Module 4)
=======================================
Predicts safety profile of targeting a gene.

Assesses:
  1. Off-target effects (from counterfactual simulation)
  2. Essential gene risk (cell viability)
  3. Tissue expression breadth (systemic toxicity risk)
  4. Known adverse event associations
  5. Pathway safety analysis (critical pathway disruption)

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase5.SafetyAssessor")


@dataclass
class SafetySignal:
    """A single safety signal/concern."""
    signal_type: str  # off_target | essential_gene | broad_expression | adverse_event | pathway_safety
    severity: str     # low | moderate | high | critical
    description: str
    affected_system: str = ""
    mitigation: str = ""


@dataclass
class SafetyAssessment:
    """Complete safety assessment for one target."""
    gene: str
    # Component scores (0=unsafe, 1=safe)
    off_target_safety: float = 0.5
    essentiality_safety: float = 0.5
    expression_safety: float = 0.5
    adverse_event_safety: float = 0.5
    pathway_safety: float = 0.5
    # Composite
    composite_safety: float = 0.5
    # Signals
    safety_signals: list[SafetySignal] = field(default_factory=list)
    # Decision
    safety_tier: str = "unknown"  # safe | acceptable | concerning | unsafe
    proceed_recommendation: bool = True


@dataclass
class SafetyConfig:
    """Configuration for safety assessment."""
    max_off_target_genes: int = 20
    essential_gene_penalty: float = 0.4
    broad_expression_tissues: int = 10
    critical_pathways: set = field(default_factory=lambda: {
        "cell_cycle", "dna_repair", "apoptosis", "cardiac_conduction",
        "hematopoiesis", "neural_signaling", "hepatic_metabolism",
    })
    safe_threshold: float = 0.70
    acceptable_threshold: float = 0.45
    concerning_threshold: float = 0.25


class SafetyAssessor:
    """
    Assesses drug target safety across multiple dimensions.
    """

    def __init__(self, config: Optional[SafetyConfig] = None):
        self.config = config or SafetyConfig()

    def assess_off_target_effects(
        self,
        gene: str,
        off_target_effects: dict[str, float],
        critical_genes: Optional[set[str]] = None,
    ) -> tuple[float, list[SafetySignal]]:
        """Assess safety risk from off-target molecular effects."""
        critical_genes = critical_genes or set()
        signals = []

        n_off_target = len(off_target_effects)
        n_strong = sum(1 for fc in off_target_effects.values() if abs(fc - 1.0) > 0.5)
        critical_affected = set(off_target_effects.keys()) & critical_genes

        score = 1.0

        if n_off_target > self.config.max_off_target_genes:
            score -= 0.3
            signals.append(SafetySignal(
                signal_type="off_target",
                severity="moderate",
                description=f"{n_off_target} genes affected off-target",
                mitigation="Consider more selective compound or lower dose",
            ))

        if n_strong > 5:
            score -= 0.3
            signals.append(SafetySignal(
                signal_type="off_target",
                severity="high",
                description=f"{n_strong} genes with strong off-target effects (>50% FC)",
                mitigation="Review affected pathways for toxicity risk",
            ))

        if critical_affected:
            score -= 0.4
            signals.append(SafetySignal(
                signal_type="off_target",
                severity="critical",
                description=f"Critical genes affected: {', '.join(list(critical_affected)[:5])}",
                affected_system="critical_biology",
                mitigation="Reconsider target — critical gene involvement",
            ))

        return max(score, 0.0), signals

    def assess_essentiality(
        self,
        gene: str,
        essential_genes: set[str],
        cell_viability_scores: Optional[dict[str, float]] = None,
    ) -> tuple[float, list[SafetySignal]]:
        """Assess risk from targeting essential genes."""
        signals = []
        score = 1.0

        if gene in essential_genes:
            score -= self.config.essential_gene_penalty
            signals.append(SafetySignal(
                signal_type="essential_gene",
                severity="high",
                description=f"{gene} is classified as an essential gene",
                affected_system="cell_viability",
                mitigation="Partial inhibition strategy or tissue-specific delivery",
            ))

        if cell_viability_scores:
            viability = cell_viability_scores.get(gene, 1.0)
            if viability < 0.5:
                score -= 0.3
                signals.append(SafetySignal(
                    signal_type="essential_gene",
                    severity="critical",
                    description=f"Low cell viability ({viability:.0%}) upon {gene} knockdown",
                    affected_system="cell_viability",
                    mitigation="Target may not be viable — consider alternative",
                ))

        return max(score, 0.0), signals

    def assess_expression_breadth(
        self,
        gene: str,
        tissue_expression: Optional[dict[str, float]] = None,
    ) -> tuple[float, list[SafetySignal]]:
        """Assess risk from broad tissue expression."""
        signals = []

        if tissue_expression is None:
            return 0.5, signals

        n_expressed = sum(1 for v in tissue_expression.values() if v > 1.0)

        if n_expressed <= 3:
            score = 0.95  # Tissue-restricted = safer
        elif n_expressed <= self.config.broad_expression_tissues:
            score = 0.70
        else:
            score = 0.35
            signals.append(SafetySignal(
                signal_type="broad_expression",
                severity="moderate",
                description=f"{gene} expressed in {n_expressed} tissues — systemic effects likely",
                mitigation="Consider tissue-targeted delivery (ADC, lipid nanoparticle)",
            ))

        # Check critical tissues
        critical_tissues = {"heart", "brain", "liver", "kidney"}
        critical_expressed = {t for t in critical_tissues if tissue_expression.get(t, 0) > 1.0}
        if critical_expressed:
            score -= 0.2
            signals.append(SafetySignal(
                signal_type="broad_expression",
                severity="high",
                description=f"{gene} expressed in critical tissues: {', '.join(critical_expressed)}",
                affected_system=", ".join(critical_expressed),
                mitigation="Monitor organ function during treatment",
            ))

        return max(score, 0.0), signals

    def assess_pathway_safety(
        self,
        gene: str,
        gene_pathways: Optional[dict[str, list[str]]] = None,
    ) -> tuple[float, list[SafetySignal]]:
        """Assess risk from disrupting critical pathways."""
        signals = []

        if gene_pathways is None:
            return 0.5, signals

        pathways = set(gene_pathways.get(gene, []))
        critical_overlap = pathways & self.config.critical_pathways

        if not critical_overlap:
            return 0.90, signals

        penalty = len(critical_overlap) * 0.15
        score = max(1.0 - penalty, 0.0)

        signals.append(SafetySignal(
            signal_type="pathway_safety",
            severity="high" if len(critical_overlap) > 1 else "moderate",
            description=f"{gene} involved in critical pathways: {', '.join(critical_overlap)}",
            affected_system=", ".join(critical_overlap),
            mitigation="Careful dose titration and safety monitoring",
        ))

        return score, signals

    def assess(
        self,
        gene: str,
        off_target_effects: Optional[dict[str, float]] = None,
        essential_genes: Optional[set[str]] = None,
        tissue_expression: Optional[dict[str, float]] = None,
        gene_pathways: Optional[dict[str, list[str]]] = None,
        critical_genes: Optional[set[str]] = None,
        cell_viability_scores: Optional[dict[str, float]] = None,
    ) -> SafetyAssessment:
        """
        Run full safety assessment for a gene target.
        """
        result = SafetyAssessment(gene=gene)
        all_signals = []

        # Off-target
        s1, sig1 = self.assess_off_target_effects(
            gene, off_target_effects or {}, critical_genes
        )
        result.off_target_safety = s1
        all_signals.extend(sig1)

        # Essentiality
        s2, sig2 = self.assess_essentiality(
            gene, essential_genes or set(), cell_viability_scores
        )
        result.essentiality_safety = s2
        all_signals.extend(sig2)

        # Expression breadth
        s3, sig3 = self.assess_expression_breadth(gene, tissue_expression)
        result.expression_safety = s3
        all_signals.extend(sig3)

        # Pathway safety
        s4, sig4 = self.assess_pathway_safety(gene, gene_pathways)
        result.pathway_safety = s4
        all_signals.extend(sig4)

        result.safety_signals = all_signals

        # Composite
        result.composite_safety = (
            0.30 * s1 + 0.25 * s2 + 0.20 * s3 + 0.25 * s4
        )

        # Tier
        cfg = self.config
        if result.composite_safety >= cfg.safe_threshold:
            result.safety_tier = "safe"
            result.proceed_recommendation = True
        elif result.composite_safety >= cfg.acceptable_threshold:
            result.safety_tier = "acceptable"
            result.proceed_recommendation = True
        elif result.composite_safety >= cfg.concerning_threshold:
            result.safety_tier = "concerning"
            result.proceed_recommendation = False
        else:
            result.safety_tier = "unsafe"
            result.proceed_recommendation = False

        logger.info(
            f"Safety assessment {gene}: {result.safety_tier} "
            f"(score={result.composite_safety:.2f}, "
            f"{len(all_signals)} signals)"
        )
        return result
