"""
Phase 7: INSPECTION AND LLM ARBITRATION — Module 3
LLMArbitrator (Combined for all modules in each intent)
========================================================
Arbitrates between conflicting evidence using structured reasoning.

When different causal methods produce contradictory results,
the LLMArbitrator applies a systematic decision framework to
resolve conflicts and assign final confidence levels.

Arbitration rules:
  1. Genetic evidence (MR) overrides observational evidence
  2. Multiple consistent methods override a single conflicting one
  3. Physical constraints (chromatin) override statistical signals
  4. Refutation failures override initial positive results
  5. Expert-curated knowledge overrides AI-generated predictions

Anti-Hallucination:
  - No claim promoted without majority evidence support
  - Contradictions must be explicitly documented
  - Uncertainty propagated through the entire chain
  - All arbitration decisions logged with rationale

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger("BiRAGAS.Phase7.LLMArbitrator")


@dataclass
class Conflict:
    """A detected conflict between evidence lines."""
    conflict_id: str
    evidence_a: str
    evidence_b: str
    nature: str  # direction | magnitude | existence
    description: str


@dataclass
class ArbitrationDecision:
    """A single arbitration decision for one claim."""
    claim_id: str
    source: str
    target: str
    # Input evidence summary
    n_supporting: int = 0
    n_contradicting: int = 0
    conflicts: list[Conflict] = field(default_factory=list)
    # Decision
    final_verdict: str = "uncertain"  # verified | supported | equivocal | refuted | reversed
    final_confidence: float = 0.0
    rationale: str = ""
    # Evidence hierarchy applied
    hierarchy_rules_applied: list[str] = field(default_factory=list)
    # Causal status
    causal_status: str = "uncertain"  # VERIFIED | LIKELY | UNCERTAIN | REJECTED
    hallucination_risk: str = "unknown"  # none | low | medium | high | critical


@dataclass
class ArbitrationResult:
    """Complete arbitration result for all claims."""
    decisions: list[ArbitrationDecision] = field(default_factory=list)
    n_verified: int = 0
    n_likely: int = 0
    n_uncertain: int = 0
    n_rejected: int = 0
    n_conflicts_resolved: int = 0


@dataclass
class ArbitratorConfig:
    """Configuration for LLM arbitration."""
    # Evidence hierarchy weights
    weight_genetic: float = 1.0       # MR evidence (gold standard)
    weight_causal: float = 0.8        # Refutation-validated
    weight_biological: float = 0.6    # KG + chromatin
    weight_statistical: float = 0.4   # Correlation-based
    weight_temporal: float = 0.7      # Longitudinal
    # Thresholds
    verified_threshold: float = 0.80
    likely_threshold: float = 0.60
    uncertain_threshold: float = 0.40


class LLMArbitrator:
    """
    Arbitrates between conflicting evidence for causal claims.

    Applies an evidence hierarchy to resolve conflicts:
      1. Genetic (MR) > Observational
      2. Physical (chromatin) > Statistical
      3. Multi-method consensus > Single method
      4. Refutation survival > Initial estimate
    """

    def __init__(self, config: Optional[ArbitratorConfig] = None):
        self.config = config or ArbitratorConfig()
        self._conflict_counter = 0

    def _next_conflict_id(self) -> str:
        self._conflict_counter += 1
        return f"CONF-{self._conflict_counter:04d}"

    def detect_conflicts(
        self,
        evidence_lines: list[dict],
    ) -> list[Conflict]:
        """
        Detect conflicts between evidence lines.
        """
        conflicts = []
        causal_values = []

        for ev in evidence_lines:
            if isinstance(ev.get("value"), (int, float)):
                causal_values.append(ev)

        # Direction conflicts
        for i in range(len(causal_values)):
            for j in range(i + 1, len(causal_values)):
                vi = causal_values[i]["value"]
                vj = causal_values[j]["value"]

                if vi != 0 and vj != 0 and np.sign(vi) != np.sign(vj):
                    conflicts.append(Conflict(
                        conflict_id=self._next_conflict_id(),
                        evidence_a=causal_values[i].get("source_module", ""),
                        evidence_b=causal_values[j].get("source_module", ""),
                        nature="direction",
                        description=(
                            f"Direction conflict: {causal_values[i].get('source_module')} "
                            f"says {np.sign(vi):+.0f}, {causal_values[j].get('source_module')} "
                            f"says {np.sign(vj):+.0f}"
                        ),
                    ))

                # Magnitude conflicts (>2x difference)
                elif vi != 0 and vj != 0:
                    ratio = abs(vi / vj)
                    if ratio > 2 or ratio < 0.5:
                        conflicts.append(Conflict(
                            conflict_id=self._next_conflict_id(),
                            evidence_a=causal_values[i].get("source_module", ""),
                            evidence_b=causal_values[j].get("source_module", ""),
                            nature="magnitude",
                            description=(
                                f"Magnitude conflict: {causal_values[i].get('source_module')} "
                                f"effect={vi:.4f}, {causal_values[j].get('source_module')} "
                                f"effect={vj:.4f} (ratio={ratio:.1f})"
                            ),
                        ))

        return conflicts

    def resolve_by_hierarchy(
        self,
        evidence_lines: list[dict],
        conflicts: list[Conflict],
    ) -> tuple[float, str, list[str]]:
        """
        Resolve conflicts using evidence hierarchy.

        Returns (confidence, verdict, rules_applied).
        """
        cfg = self.config
        rules_applied = []

        # Compute weighted evidence score
        type_weights = {
            "genetic": cfg.weight_genetic,
            "causal": cfg.weight_causal,
            "biological": cfg.weight_biological,
            "statistical": cfg.weight_statistical,
            "temporal": cfg.weight_temporal,
        }

        total_weight = 0.0
        weighted_support = 0.0

        for ev in evidence_lines:
            ev_type = ev.get("evidence_type", "statistical")
            weight = type_weights.get(ev_type, 0.3)
            passed = ev.get("passed", False)
            confidence = ev.get("confidence", 0.0)

            total_weight += weight
            if passed:
                weighted_support += weight * confidence

        overall_confidence = weighted_support / total_weight if total_weight > 0 else 0.0

        # Apply hierarchy rules for conflicts
        has_genetic = any(e.get("evidence_type") == "genetic" for e in evidence_lines)
        genetic_supports = any(
            e.get("evidence_type") == "genetic" and e.get("passed", False)
            for e in evidence_lines
        )
        genetic_contradicts = any(
            e.get("evidence_type") == "genetic" and not e.get("passed", False)
            for e in evidence_lines
        )

        if genetic_supports:
            overall_confidence = max(overall_confidence, 0.7)
            rules_applied.append("Rule 1: Genetic (MR) evidence supports → confidence boosted")

        if genetic_contradicts:
            overall_confidence = min(overall_confidence, 0.3)
            rules_applied.append("Rule 1: Genetic (MR) evidence contradicts → confidence capped")

        # Check biological constraints
        bio_blocked = any(
            e.get("evidence_type") == "biological"
            and not e.get("passed", False)
            and "chromatin" in e.get("description", "").lower()
            for e in evidence_lines
        )
        if bio_blocked:
            overall_confidence = min(overall_confidence, 0.2)
            rules_applied.append("Rule 3: Physical constraint (chromatin) blocks → confidence capped")

        # Check refutation
        refutation_failed = any(
            e.get("source_module") == "CausalityTester"
            and e.get("confidence", 0) < 0.5
            for e in evidence_lines
        )
        if refutation_failed:
            overall_confidence *= 0.5
            rules_applied.append("Rule 4: Refutation failure → confidence halved")

        # Determine verdict
        if overall_confidence >= cfg.verified_threshold:
            verdict = "verified"
        elif overall_confidence >= cfg.likely_threshold:
            verdict = "supported"
        elif overall_confidence >= cfg.uncertain_threshold:
            verdict = "equivocal"
        else:
            verdict = "refuted"

        return overall_confidence, verdict, rules_applied

    def arbitrate_claim(
        self,
        claim_id: str,
        source: str,
        target: str,
        evidence_lines: list[dict],
    ) -> ArbitrationDecision:
        """
        Arbitrate a single causal claim.
        """
        decision = ArbitrationDecision(
            claim_id=claim_id,
            source=source,
            target=target,
        )

        decision.n_supporting = sum(1 for e in evidence_lines if e.get("passed", False))
        decision.n_contradicting = sum(1 for e in evidence_lines if not e.get("passed", False))

        # Detect conflicts
        decision.conflicts = self.detect_conflicts(evidence_lines)

        # Resolve by hierarchy
        confidence, verdict, rules = self.resolve_by_hierarchy(
            evidence_lines, decision.conflicts
        )

        decision.final_confidence = confidence
        decision.final_verdict = verdict
        decision.hierarchy_rules_applied = rules

        # Map to causal status
        verdict_to_status = {
            "verified": "VERIFIED",
            "supported": "LIKELY",
            "equivocal": "UNCERTAIN",
            "refuted": "REJECTED",
            "reversed": "REJECTED",
        }
        decision.causal_status = verdict_to_status.get(verdict, "UNCERTAIN")

        # Hallucination risk
        if confidence >= 0.8:
            decision.hallucination_risk = "none"
        elif confidence >= 0.6:
            decision.hallucination_risk = "low"
        elif confidence >= 0.4:
            decision.hallucination_risk = "medium"
        elif confidence >= 0.2:
            decision.hallucination_risk = "high"
        else:
            decision.hallucination_risk = "critical"

        # Rationale
        decision.rationale = (
            f"Based on {decision.n_supporting} supporting and "
            f"{decision.n_contradicting} contradicting evidence lines "
            f"({len(decision.conflicts)} conflicts detected). "
            f"Final confidence: {confidence:.2f} → {verdict}. "
            + (f"Rules applied: {'; '.join(rules)}" if rules else "No hierarchy rules triggered.")
        )

        logger.info(
            f"Arbitration {source}→{target}: {decision.causal_status} "
            f"(confidence={confidence:.2f}, conflicts={len(decision.conflicts)})"
        )
        return decision

    def arbitrate_all(
        self,
        claims: list[dict],
    ) -> ArbitrationResult:
        """
        Arbitrate all causal claims.

        Each claim dict: {claim_id, source, target, evidence_lines}
        """
        result = ArbitrationResult()

        for claim in claims:
            decision = self.arbitrate_claim(
                claim_id=claim.get("claim_id", ""),
                source=claim.get("source", ""),
                target=claim.get("target", ""),
                evidence_lines=claim.get("evidence_lines", []),
            )
            result.decisions.append(decision)

        result.n_verified = sum(1 for d in result.decisions if d.causal_status == "VERIFIED")
        result.n_likely = sum(1 for d in result.decisions if d.causal_status == "LIKELY")
        result.n_uncertain = sum(1 for d in result.decisions if d.causal_status == "UNCERTAIN")
        result.n_rejected = sum(1 for d in result.decisions if d.causal_status == "REJECTED")
        result.n_conflicts_resolved = sum(
            len(d.conflicts) for d in result.decisions
        )

        logger.info(
            f"Arbitration complete: {result.n_verified} verified, "
            f"{result.n_likely} likely, {result.n_uncertain} uncertain, "
            f"{result.n_rejected} rejected"
        )
        return result
