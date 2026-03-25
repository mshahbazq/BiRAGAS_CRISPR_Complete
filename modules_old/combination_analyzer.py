"""
Phase 5: PHARMA INTERVENTION — Module 5
CombinationAnalyzer (INTENT I_03 Module 5)
============================================
Analyzes drug combination strategies using the causal DAG.

Evaluates whether combining two or more drug targets produces
synergistic, additive, or antagonistic effects.

Features:
  1. Synergy prediction (Bliss independence model)
  2. Mechanistic complementarity (do targets address different paths?)
  3. Resistance coverage (does the combo block escape routes?)
  4. Safety interaction assessment
  5. Optimal combination selection

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase5.CombinationAnalyzer")


@dataclass
class CombinationPair:
    """Analysis of a two-drug combination."""
    target_a: str
    target_b: str
    # Efficacy
    efficacy_a_alone: float = 0.0
    efficacy_b_alone: float = 0.0
    efficacy_combined: float = 0.0
    expected_additive: float = 0.0  # Bliss independence expectation
    synergy_score: float = 0.0     # >0 synergistic, <0 antagonistic
    interaction_type: str = "additive"  # synergistic | additive | antagonistic
    # Mechanistic
    mechanistic_complementarity: float = 0.0  # 0-1: different pathways?
    shared_downstream: int = 0
    unique_downstream_a: int = 0
    unique_downstream_b: int = 0
    # Resistance
    resistance_coverage: float = 0.0  # Fraction of escape routes blocked
    # Safety
    combined_safety: float = 0.0
    # Overall
    combination_score: float = 0.0
    recommendation: str = "neutral"  # recommended | neutral | avoid


@dataclass
class CombinationResult:
    """Complete combination analysis result."""
    combinations: list[CombinationPair] = field(default_factory=list)
    best_combination: Optional[CombinationPair] = None
    n_synergistic: int = 0
    n_antagonistic: int = 0


@dataclass
class CombinationConfig:
    """Configuration for combination analysis."""
    synergy_threshold: float = 0.1
    antagonism_threshold: float = -0.1
    min_complementarity: float = 0.3
    max_combinations: int = 50
    safety_weight: float = 0.3


class CombinationAnalyzer:
    """
    Analyzes drug combination strategies.

    Uses Bliss independence model for synergy assessment:
      Expected_additive = Ea + Eb - Ea*Eb
      Synergy = Observed - Expected > 0

    Mechanistic complementarity from causal DAG:
      High complementarity = targets address different
      causal pathways = better combination rationale.
    """

    def __init__(self, config: Optional[CombinationConfig] = None):
        self.config = config or CombinationConfig()

    def compute_bliss_synergy(
        self,
        efficacy_a: float,
        efficacy_b: float,
        efficacy_combined: float,
    ) -> tuple[float, str]:
        """
        Compute synergy using Bliss independence model.

        Expected_additive = Ea + Eb - Ea * Eb
        Synergy = Combined - Expected
        """
        expected = efficacy_a + efficacy_b - (efficacy_a * efficacy_b)
        synergy = efficacy_combined - expected

        if synergy > self.config.synergy_threshold:
            interaction = "synergistic"
        elif synergy < self.config.antagonism_threshold:
            interaction = "antagonistic"
        else:
            interaction = "additive"

        return synergy, interaction

    def compute_mechanistic_complementarity(
        self,
        downstream_a: set[str],
        downstream_b: set[str],
    ) -> tuple[float, int, int, int]:
        """
        Compute mechanistic complementarity between two targets.

        High complementarity = targets affect different gene sets.
        """
        shared = len(downstream_a & downstream_b)
        unique_a = len(downstream_a - downstream_b)
        unique_b = len(downstream_b - downstream_a)
        total = len(downstream_a | downstream_b)

        if total == 0:
            return 0.0, 0, 0, 0

        complementarity = 1.0 - (shared / total)
        return complementarity, shared, unique_a, unique_b

    def compute_resistance_coverage(
        self,
        target_a: str,
        target_b: str,
        resistance_mechanisms_a: list[dict],
        resistance_mechanisms_b: list[dict],
    ) -> float:
        """
        Compute how well the combination covers resistance mechanisms.

        If target B blocks escape routes from target A, the
        combination has high resistance coverage.
        """
        if not resistance_mechanisms_a:
            return 1.0

        blocked = 0
        for mech in resistance_mechanisms_a:
            alt_path = mech.get("alternative_path", [])
            if target_b in alt_path:
                blocked += 1

        coverage = blocked / len(resistance_mechanisms_a)
        return coverage

    def analyze_pair(
        self,
        target_a: str,
        target_b: str,
        efficacy_a: float,
        efficacy_b: float,
        downstream_a: set[str],
        downstream_b: set[str],
        safety_a: float = 0.5,
        safety_b: float = 0.5,
        resistance_mechanisms_a: Optional[list[dict]] = None,
        efficacy_combined: Optional[float] = None,
    ) -> CombinationPair:
        """
        Analyze a single drug combination pair.
        """
        result = CombinationPair(target_a=target_a, target_b=target_b)
        result.efficacy_a_alone = efficacy_a
        result.efficacy_b_alone = efficacy_b

        # Estimate combined efficacy if not provided
        if efficacy_combined is None:
            # Use Bliss independence as default estimate
            efficacy_combined = efficacy_a + efficacy_b - (efficacy_a * efficacy_b)
            # Add small synergy if mechanistically complementary
            comp, shared, ua, ub = self.compute_mechanistic_complementarity(
                downstream_a, downstream_b
            )
            efficacy_combined += comp * 0.1  # Bonus for complementarity
            efficacy_combined = min(efficacy_combined, 1.0)
        else:
            comp, shared, ua, ub = self.compute_mechanistic_complementarity(
                downstream_a, downstream_b
            )

        result.efficacy_combined = efficacy_combined
        result.expected_additive = efficacy_a + efficacy_b - (efficacy_a * efficacy_b)

        # Synergy
        result.synergy_score, result.interaction_type = self.compute_bliss_synergy(
            efficacy_a, efficacy_b, efficacy_combined
        )

        # Complementarity
        result.mechanistic_complementarity = comp
        result.shared_downstream = shared
        result.unique_downstream_a = ua
        result.unique_downstream_b = ub

        # Resistance coverage
        result.resistance_coverage = self.compute_resistance_coverage(
            target_a, target_b,
            resistance_mechanisms_a or [], []
        )

        # Safety
        result.combined_safety = min(safety_a, safety_b)

        # Composite combination score
        result.combination_score = (
            0.35 * result.efficacy_combined
            + 0.20 * max(result.synergy_score, 0)
            + 0.15 * result.mechanistic_complementarity
            + 0.10 * result.resistance_coverage
            + self.config.safety_weight * result.combined_safety
        )

        # Recommendation
        if result.interaction_type == "antagonistic":
            result.recommendation = "avoid"
        elif result.combination_score >= 0.6:
            result.recommendation = "recommended"
        else:
            result.recommendation = "neutral"

        return result

    def analyze_all_pairs(
        self,
        targets: list[str],
        efficacies: dict[str, float],
        downstream_genes: dict[str, set[str]],
        safeties: Optional[dict[str, float]] = None,
    ) -> CombinationResult:
        """
        Analyze all pairwise combinations from a target list.
        """
        safeties = safeties or {}
        result = CombinationResult()
        pairs = []

        for i, t1 in enumerate(targets):
            for j, t2 in enumerate(targets):
                if i >= j:
                    continue

                pair = self.analyze_pair(
                    target_a=t1,
                    target_b=t2,
                    efficacy_a=efficacies.get(t1, 0.0),
                    efficacy_b=efficacies.get(t2, 0.0),
                    downstream_a=downstream_genes.get(t1, set()),
                    downstream_b=downstream_genes.get(t2, set()),
                    safety_a=safeties.get(t1, 0.5),
                    safety_b=safeties.get(t2, 0.5),
                )
                pairs.append(pair)

                if len(pairs) >= self.config.max_combinations:
                    break
            if len(pairs) >= self.config.max_combinations:
                break

        # Sort by combination score
        pairs.sort(key=lambda p: p.combination_score, reverse=True)

        result.combinations = pairs
        result.best_combination = pairs[0] if pairs else None
        result.n_synergistic = sum(1 for p in pairs if p.interaction_type == "synergistic")
        result.n_antagonistic = sum(1 for p in pairs if p.interaction_type == "antagonistic")

        logger.info(
            f"Combination analysis: {len(pairs)} pairs, "
            f"{result.n_synergistic} synergistic, "
            f"{result.n_antagonistic} antagonistic"
        )
        return result
