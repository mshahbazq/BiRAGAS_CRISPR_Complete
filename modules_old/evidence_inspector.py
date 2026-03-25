"""
Phase 7: INSPECTION AND LLM ARBITRATION — Module 1
EvidenceInspector (INTENT I_01 Module 1)
==========================================
Inspects and audits all evidence supporting causal claims.

Performs a comprehensive quality check on each causal claim by:
  1. Tracing evidence provenance (which data, method, layer)
  2. Checking evidence consistency across methods
  3. Detecting contradictory evidence
  4. Computing evidence strength scores
  5. Generating traceability tables for regulatory submission

This module ensures every causal claim in the output has
a complete, auditable evidence chain — critical for FDA
biomarker qualification submissions.

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase7.EvidenceInspector")


@dataclass
class EvidenceLine:
    """A single line of evidence supporting a causal claim."""
    evidence_id: str
    evidence_type: str  # statistical | causal | biological | genetic | temporal
    source_module: str  # Which pipeline module produced this evidence
    source_layer: str   # Layer 1, 2, or 3
    description: str
    value: Any = None
    threshold: Any = None
    passed: bool = False
    confidence: float = 0.0
    provenance: dict = field(default_factory=dict)


@dataclass
class ClaimInspection:
    """Complete inspection of a single causal claim."""
    claim_id: str
    source_gene: str
    target_gene: str
    claim_text: str
    # Evidence
    evidence_lines: list[EvidenceLine] = field(default_factory=list)
    n_supporting: int = 0
    n_contradicting: int = 0
    n_neutral: int = 0
    # Quality
    evidence_strength: float = 0.0
    consistency_score: float = 0.0
    completeness_score: float = 0.0
    # Assessment
    overall_quality: str = "insufficient"  # insufficient | weak | moderate | strong | regulatory
    is_audit_ready: bool = False
    gaps: list[str] = field(default_factory=list)


@dataclass
class InspectionResult:
    """Complete inspection result for all claims."""
    inspections: list[ClaimInspection] = field(default_factory=list)
    n_claims: int = 0
    n_regulatory_quality: int = 0
    n_strong: int = 0
    n_weak: int = 0
    n_insufficient: int = 0
    overall_portfolio_quality: float = 0.0


@dataclass
class InspectorConfig:
    """Configuration for evidence inspection."""
    min_evidence_lines: int = 3
    min_consistency: float = 0.7
    regulatory_min_evidence: int = 4
    regulatory_min_consistency: float = 0.9
    required_evidence_types: list[str] = field(
        default_factory=lambda: ["statistical", "causal", "biological"]
    )


class EvidenceInspector:
    """
    Inspects and audits evidence for all causal claims.

    Ensures every claim has:
      - Multiple independent evidence lines
      - Consistent direction across methods
      - Complete provenance chain
      - Regulatory-grade traceability
    """

    def __init__(self, config: Optional[InspectorConfig] = None):
        self.config = config or InspectorConfig()
        self._evidence_counter = 0

    def _next_evidence_id(self) -> str:
        self._evidence_counter += 1
        return f"EV-{self._evidence_counter:05d}"

    def collect_evidence(
        self,
        source: str,
        target: str,
        dag_result: Optional[dict] = None,
        causality_result: Optional[dict] = None,
        mr_result: Optional[dict] = None,
        confounding_result: Optional[dict] = None,
        directionality_result: Optional[dict] = None,
        kg_evidence: Optional[dict] = None,
    ) -> list[EvidenceLine]:
        """
        Collect all evidence lines for a causal edge from upstream modules.
        """
        evidence = []

        # DAG construction evidence
        if dag_result:
            evidence.append(EvidenceLine(
                evidence_id=self._next_evidence_id(),
                evidence_type="statistical",
                source_module="DAGBuilder",
                source_layer="Layer1",
                description=f"Edge present in learned DAG (confidence={dag_result.get('confidence', 0):.3f})",
                value=dag_result.get("confidence", 0),
                threshold=0.5,
                passed=dag_result.get("confidence", 0) >= 0.5,
                confidence=dag_result.get("confidence", 0),
                provenance={"algorithm": dag_result.get("algorithm", "unknown")},
            ))

        # Causal testing evidence
        if causality_result:
            evidence.append(EvidenceLine(
                evidence_id=self._next_evidence_id(),
                evidence_type="causal",
                source_module="CausalityTester",
                source_layer="Layer3",
                description=f"SEM β={causality_result.get('sem_beta', 0):.4f}, refutation={causality_result.get('refutation_score', 0)}/4",
                value=causality_result.get("sem_beta", 0),
                threshold=0.15,
                passed=abs(causality_result.get("sem_beta", 0)) >= 0.15,
                confidence=causality_result.get("refutation_score", 0) / 4,
                provenance={"method": "SEM_with_refutation"},
            ))

        # Mendelian Randomization evidence
        if mr_result:
            evidence.append(EvidenceLine(
                evidence_id=self._next_evidence_id(),
                evidence_type="genetic",
                source_module="MRValidator",
                source_layer="Layer3",
                description=f"MR IVW β={mr_result.get('ivw_beta', 0):.4f} (p={mr_result.get('ivw_pvalue', 1):.2e})",
                value=mr_result.get("ivw_beta", 0),
                threshold=0.05,
                passed=mr_result.get("ivw_pvalue", 1) < 0.05,
                confidence=1 - mr_result.get("ivw_pvalue", 1),
                provenance={"n_instruments": mr_result.get("n_instruments", 0)},
            ))

        # Confounding check evidence
        if confounding_result:
            evidence.append(EvidenceLine(
                evidence_id=self._next_evidence_id(),
                evidence_type="causal",
                source_module="ConfoundingChecker",
                source_layer="Layer3",
                description=f"E-value={confounding_result.get('e_value', 1):.2f}, confounding_risk={confounding_result.get('confounding_risk', 'unknown')}",
                value=confounding_result.get("e_value", 1),
                threshold=2.0,
                passed=confounding_result.get("e_value", 1) >= 2.0,
                confidence=min(confounding_result.get("e_value", 1) / 5.0, 1.0),
                provenance={"backdoor_satisfied": confounding_result.get("backdoor_satisfied", False)},
            ))

        # Directionality evidence
        if directionality_result:
            evidence.append(EvidenceLine(
                evidence_id=self._next_evidence_id(),
                evidence_type="causal",
                source_module="DirectionalityTester",
                source_layer="Layer3",
                description=f"Direction: {directionality_result.get('predicted_direction', 'uncertain')} (consensus={directionality_result.get('consensus_direction', 0.5):.3f})",
                value=directionality_result.get("consensus_direction", 0.5),
                threshold=0.6,
                passed=directionality_result.get("predicted_direction") == "a_to_b",
                confidence=directionality_result.get("confidence", 0),
                provenance={"n_methods_agree": directionality_result.get("n_methods_agree", 0)},
            ))

        # Knowledge graph evidence
        if kg_evidence:
            n_dbs = kg_evidence.get("n_databases", 0)
            evidence.append(EvidenceLine(
                evidence_id=self._next_evidence_id(),
                evidence_type="biological",
                source_module="KnowledgeGraph",
                source_layer="Layer2",
                description=f"KG support: {n_dbs} databases ({', '.join(kg_evidence.get('databases', []))})",
                value=n_dbs,
                threshold=2,
                passed=n_dbs >= 2,
                confidence=min(n_dbs / 3.0, 1.0),
                provenance={"databases": kg_evidence.get("databases", [])},
            ))

        return evidence

    def inspect_claim(
        self,
        claim_id: str,
        source: str,
        target: str,
        evidence: list[EvidenceLine],
        claim_text: str = "",
    ) -> ClaimInspection:
        """
        Inspect a single causal claim with its collected evidence.
        """
        inspection = ClaimInspection(
            claim_id=claim_id,
            source_gene=source,
            target_gene=target,
            claim_text=claim_text or f"{source} → {target}",
            evidence_lines=evidence,
        )

        # Count supporting/contradicting
        for ev in evidence:
            if ev.passed:
                inspection.n_supporting += 1
            else:
                inspection.n_contradicting += 1

        # Evidence strength (weighted average of confidences)
        if evidence:
            inspection.evidence_strength = float(np.mean([e.confidence for e in evidence]))

        # Consistency: do all evidence lines agree on direction?
        causal_values = [e.value for e in evidence if e.evidence_type == "causal" and isinstance(e.value, (int, float))]
        if len(causal_values) >= 2:
            signs = [np.sign(v) for v in causal_values if v != 0]
            if signs:
                most_common = max(set(signs), key=signs.count)
                inspection.consistency_score = signs.count(most_common) / len(signs)
        else:
            inspection.consistency_score = 1.0 if inspection.n_supporting > 0 else 0.0

        # Completeness: are all required evidence types present?
        present_types = set(e.evidence_type for e in evidence)
        required = set(self.config.required_evidence_types)
        inspection.completeness_score = len(present_types & required) / len(required) if required else 0.0

        # Identify gaps
        missing = required - present_types
        for m in missing:
            inspection.gaps.append(f"Missing {m} evidence")
        if inspection.n_supporting < self.config.min_evidence_lines:
            inspection.gaps.append(
                f"Insufficient evidence ({inspection.n_supporting} < {self.config.min_evidence_lines})"
            )

        # Overall quality
        if (inspection.n_supporting >= self.config.regulatory_min_evidence
                and inspection.consistency_score >= self.config.regulatory_min_consistency
                and inspection.completeness_score >= 0.9):
            inspection.overall_quality = "regulatory"
            inspection.is_audit_ready = True
        elif inspection.n_supporting >= self.config.min_evidence_lines and inspection.consistency_score >= self.config.min_consistency:
            inspection.overall_quality = "strong"
            inspection.is_audit_ready = True
        elif inspection.n_supporting >= 2:
            inspection.overall_quality = "moderate"
        elif inspection.n_supporting >= 1:
            inspection.overall_quality = "weak"
        else:
            inspection.overall_quality = "insufficient"

        return inspection

    def inspect_all(
        self,
        claims: list[dict],
    ) -> InspectionResult:
        """
        Inspect all causal claims.

        Each claim dict should have: claim_id, source, target, evidence
        """
        result = InspectionResult()

        for claim in claims:
            inspection = self.inspect_claim(
                claim_id=claim.get("claim_id", ""),
                source=claim.get("source", ""),
                target=claim.get("target", ""),
                evidence=claim.get("evidence", []),
                claim_text=claim.get("claim_text", ""),
            )
            result.inspections.append(inspection)

        result.n_claims = len(result.inspections)
        result.n_regulatory_quality = sum(1 for i in result.inspections if i.overall_quality == "regulatory")
        result.n_strong = sum(1 for i in result.inspections if i.overall_quality == "strong")
        result.n_weak = sum(1 for i in result.inspections if i.overall_quality == "weak")
        result.n_insufficient = sum(1 for i in result.inspections if i.overall_quality == "insufficient")

        if result.n_claims > 0:
            result.overall_portfolio_quality = (
                result.n_regulatory_quality + result.n_strong
            ) / result.n_claims

        logger.info(
            f"Evidence inspection: {result.n_claims} claims, "
            f"{result.n_regulatory_quality} regulatory-grade, "
            f"{result.n_strong} strong"
        )
        return result

    def generate_traceability_table(
        self, inspection: ClaimInspection
    ) -> pd.DataFrame:
        """Generate regulatory traceability table for a claim."""
        records = []
        for ev in inspection.evidence_lines:
            records.append({
                "evidence_id": ev.evidence_id,
                "type": ev.evidence_type,
                "source_module": ev.source_module,
                "layer": ev.source_layer,
                "description": ev.description,
                "value": str(ev.value),
                "threshold": str(ev.threshold),
                "passed": ev.passed,
                "confidence": ev.confidence,
            })
        return pd.DataFrame(records)
