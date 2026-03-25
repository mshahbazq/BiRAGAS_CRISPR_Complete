"""
Phase 5: PHARMA INTERVENTION — Module 1
TargetRanker (INTENT I_03 Module 1)
=====================================
Ranks drug targets using integrated causal + pharmacological criteria.

Combines outputs from all upstream phases:
  - Causal centrality (Phase 2)
  - Causal validation confidence (Phase 3)
  - Counterfactual therapeutic index (Phase 4)
  - Resistance risk (Phase 4)

Produces the final ranked target list for drug development decisions.

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase5.TargetRanker")


@dataclass
class RankedTarget:
    """A single ranked drug target with all evidence."""
    rank: int
    gene: str
    # Component scores (0-1)
    causal_score: float = 0.0
    validation_confidence: float = 0.0
    therapeutic_index: float = 0.0
    resistance_risk: float = 0.0  # 0=low, 1=high
    druggability: float = 0.0
    novelty: float = 0.0
    safety_score: float = 0.0
    # Composite
    composite_score: float = 0.0
    # Decision
    recommendation: str = "investigate"  # prioritize | investigate | deprioritize | reject
    evidence_summary: str = ""


@dataclass
class TargetRankingResult:
    """Complete target ranking result."""
    targets: list[RankedTarget] = field(default_factory=list)
    n_prioritized: int = 0
    n_investigated: int = 0
    n_deprioritized: int = 0
    n_rejected: int = 0


@dataclass
class TargetRankerConfig:
    """Configuration for target ranking."""
    # Composite weights
    w_causal: float = 0.25
    w_validation: float = 0.20
    w_therapeutic_index: float = 0.20
    w_resistance: float = 0.10
    w_druggability: float = 0.10
    w_novelty: float = 0.05
    w_safety: float = 0.10

    # Decision thresholds
    prioritize_threshold: float = 0.70
    investigate_threshold: float = 0.45
    deprioritize_threshold: float = 0.25


class TargetRanker:
    """
    Produces the final ranked target list for drug development.

    Integrates evidence from all upstream phases to make
    go/no-go recommendations for each target.
    """

    def __init__(self, config: Optional[TargetRankerConfig] = None):
        self.config = config or TargetRankerConfig()

    def compute_composite(
        self,
        causal: float,
        validation: float,
        ti: float,
        resistance: float,
        druggability: float,
        novelty: float,
        safety: float,
    ) -> float:
        """Compute weighted composite score."""
        cfg = self.config
        # Normalize therapeutic index to 0-1 (cap at 10)
        ti_norm = min(ti / 10.0, 1.0) if ti > 0 else 0.0
        # Invert resistance risk (low risk = high score)
        resistance_score = 1.0 - resistance

        score = (
            cfg.w_causal * causal
            + cfg.w_validation * validation
            + cfg.w_therapeutic_index * ti_norm
            + cfg.w_resistance * resistance_score
            + cfg.w_druggability * druggability
            + cfg.w_novelty * novelty
            + cfg.w_safety * safety
        )
        return max(min(score, 1.0), 0.0)

    def rank_targets(
        self,
        target_data: pd.DataFrame,
    ) -> TargetRankingResult:
        """
        Rank targets from integrated evidence DataFrame.

        Expected columns:
          gene, causal_score, validation_confidence, therapeutic_index,
          resistance_risk, druggability, novelty, safety_score
        """
        result = TargetRankingResult()
        targets = []

        for _, row in target_data.iterrows():
            gene = row["gene"]
            causal = row.get("causal_score", 0.0)
            validation = row.get("validation_confidence", 0.0)
            ti = row.get("therapeutic_index", 0.0)
            resistance = row.get("resistance_risk", 0.5)
            drug = row.get("druggability", 0.0)
            novelty = row.get("novelty", 0.0)
            safety = row.get("safety_score", 0.5)

            composite = self.compute_composite(
                causal, validation, ti, resistance, drug, novelty, safety
            )

            # Decision
            if composite >= self.config.prioritize_threshold:
                rec = "prioritize"
            elif composite >= self.config.investigate_threshold:
                rec = "investigate"
            elif composite >= self.config.deprioritize_threshold:
                rec = "deprioritize"
            else:
                rec = "reject"

            evidence = (
                f"Causal={causal:.2f}, Validation={validation:.2f}, "
                f"TI={ti:.2f}, Resistance={resistance:.2f}, "
                f"Druggability={drug:.2f}"
            )

            targets.append(RankedTarget(
                rank=0,
                gene=gene,
                causal_score=causal,
                validation_confidence=validation,
                therapeutic_index=ti,
                resistance_risk=resistance,
                druggability=drug,
                novelty=novelty,
                safety_score=safety,
                composite_score=composite,
                recommendation=rec,
                evidence_summary=evidence,
            ))

        # Sort and assign ranks
        targets.sort(key=lambda t: t.composite_score, reverse=True)
        for i, t in enumerate(targets):
            t.rank = i + 1

        result.targets = targets
        result.n_prioritized = sum(1 for t in targets if t.recommendation == "prioritize")
        result.n_investigated = sum(1 for t in targets if t.recommendation == "investigate")
        result.n_deprioritized = sum(1 for t in targets if t.recommendation == "deprioritize")
        result.n_rejected = sum(1 for t in targets if t.recommendation == "reject")

        logger.info(
            f"Target ranking: {result.n_prioritized} prioritized, "
            f"{result.n_investigated} investigate, "
            f"{result.n_deprioritized} deprioritize, "
            f"{result.n_rejected} reject"
        )
        return result

    def to_dataframe(self, result: TargetRankingResult) -> pd.DataFrame:
        """Convert ranking result to DataFrame."""
        records = []
        for t in result.targets:
            records.append({
                "rank": t.rank,
                "gene": t.gene,
                "composite_score": t.composite_score,
                "recommendation": t.recommendation,
                "causal_score": t.causal_score,
                "validation_confidence": t.validation_confidence,
                "therapeutic_index": t.therapeutic_index,
                "resistance_risk": t.resistance_risk,
                "druggability": t.druggability,
                "novelty": t.novelty,
                "safety_score": t.safety_score,
            })
        return pd.DataFrame(records)
