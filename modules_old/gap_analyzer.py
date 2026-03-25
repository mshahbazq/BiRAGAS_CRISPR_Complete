"""
Phase 7: INSPECTION AND LLM ARBITRATION — Module 2
GapAnalyzer (INTENT I_06 Module 2)
=====================================
Identifies gaps in the causal evidence chain.

Analyzes what evidence is missing, what additional experiments
would strengthen claims, and what questions remain unanswered.

Gap categories:
  1. Data gaps (missing omics layers, insufficient samples)
  2. Method gaps (untested causal methods, missing MR)
  3. Validation gaps (no holdout, no external replication)
  4. Biological gaps (missing pathway coverage, unknown mechanisms)
  5. Clinical gaps (no patient-level validation, no outcomes data)

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase7.GapAnalyzer")


@dataclass
class EvidenceGap:
    """A single identified gap in the evidence chain."""
    gap_id: str
    gap_category: str  # data | method | validation | biological | clinical
    severity: str      # minor | moderate | major | critical
    description: str
    impact: str        # How this gap affects the claim
    recommendation: str  # What to do about it
    estimated_effort: str = ""  # low | medium | high
    fillable_computationally: bool = False


@dataclass
class GapAnalysisResult:
    """Complete gap analysis for a set of claims."""
    gaps: list[EvidenceGap] = field(default_factory=list)
    n_critical: int = 0
    n_major: int = 0
    n_moderate: int = 0
    n_minor: int = 0
    overall_completeness: float = 0.0
    priority_actions: list[str] = field(default_factory=list)


@dataclass
class GapAnalyzerConfig:
    """Configuration for gap analysis."""
    required_data_layers: list[str] = field(
        default_factory=lambda: ["transcriptomic", "chromatin", "knowledge_graph"]
    )
    required_methods: list[str] = field(
        default_factory=lambda: ["structure_learning", "refutation", "sensitivity_analysis"]
    )
    required_validations: list[str] = field(
        default_factory=lambda: ["holdout_replication", "bootstrap_stability", "cross_validation"]
    )


class GapAnalyzer:
    """
    Identifies and prioritizes gaps in causal evidence.

    Produces actionable recommendations for filling each gap,
    enabling systematic evidence strengthening.
    """

    def __init__(self, config: Optional[GapAnalyzerConfig] = None):
        self.config = config or GapAnalyzerConfig()
        self._gap_counter = 0

    def _next_id(self) -> str:
        self._gap_counter += 1
        return f"GAP-{self._gap_counter:04d}"

    def check_data_gaps(
        self,
        available_data_layers: list[str],
        sample_sizes: Optional[dict[str, int]] = None,
    ) -> list[EvidenceGap]:
        """Check for missing data layers and insufficient samples."""
        gaps = []
        available = set(available_data_layers)
        required = set(self.config.required_data_layers)

        missing = required - available
        for layer in missing:
            gaps.append(EvidenceGap(
                gap_id=self._next_id(),
                gap_category="data",
                severity="major" if layer == "chromatin" else "moderate",
                description=f"Missing {layer} data layer",
                impact=f"Cannot validate causal edges using {layer} evidence",
                recommendation=f"Acquire {layer} data for the patient cohort",
                estimated_effort="high",
                fillable_computationally=False,
            ))

        if sample_sizes:
            for group, n in sample_sizes.items():
                if n < 15:
                    gaps.append(EvidenceGap(
                        gap_id=self._next_id(),
                        gap_category="data",
                        severity="critical",
                        description=f"Insufficient samples in {group} (n={n}, min=15)",
                        impact="Statistical power too low for reliable causal inference",
                        recommendation=f"Acquire {15 - n} additional samples for {group}",
                        estimated_effort="high",
                        fillable_computationally=False,
                    ))

        return gaps

    def check_method_gaps(
        self,
        methods_applied: list[str],
        claim_results: Optional[dict] = None,
    ) -> list[EvidenceGap]:
        """Check for missing causal inference methods."""
        gaps = []
        applied = set(methods_applied)
        required = set(self.config.required_methods)

        missing = required - applied
        for method in missing:
            gaps.append(EvidenceGap(
                gap_id=self._next_id(),
                gap_category="method",
                severity="moderate",
                description=f"Method not applied: {method}",
                impact=f"Causal claims lack {method} validation",
                recommendation=f"Run {method} on all candidate edges",
                estimated_effort="medium",
                fillable_computationally=True,
            ))

        # Check if MR was possible but not done
        if "mendelian_randomization" not in applied:
            gaps.append(EvidenceGap(
                gap_id=self._next_id(),
                gap_category="method",
                severity="major",
                description="Mendelian Randomization not performed",
                impact="Strongest observational causal evidence is missing",
                recommendation="Obtain eQTL data and run MR validation",
                estimated_effort="medium",
                fillable_computationally=True,
            ))

        return gaps

    def check_validation_gaps(
        self,
        validations_performed: list[str],
        has_external_cohort: bool = False,
    ) -> list[EvidenceGap]:
        """Check for missing validation steps."""
        gaps = []
        performed = set(validations_performed)
        required = set(self.config.required_validations)

        missing = required - performed
        for validation in missing:
            gaps.append(EvidenceGap(
                gap_id=self._next_id(),
                gap_category="validation",
                severity="moderate",
                description=f"Validation not performed: {validation}",
                impact="Reproducibility of causal claims not verified",
                recommendation=f"Perform {validation} on all verified claims",
                estimated_effort="low",
                fillable_computationally=True,
            ))

        if not has_external_cohort:
            gaps.append(EvidenceGap(
                gap_id=self._next_id(),
                gap_category="validation",
                severity="major",
                description="No external cohort replication",
                impact="Claims not validated in independent patient population",
                recommendation="Replicate key findings in an independent cohort",
                estimated_effort="high",
                fillable_computationally=False,
            ))

        return gaps

    def check_biological_gaps(
        self,
        n_edges_with_kg: int,
        n_total_edges: int,
        n_novel_mechanisms: int = 0,
    ) -> list[EvidenceGap]:
        """Check for biological knowledge gaps."""
        gaps = []

        kg_coverage = n_edges_with_kg / n_total_edges if n_total_edges > 0 else 0
        if kg_coverage < 0.5:
            gaps.append(EvidenceGap(
                gap_id=self._next_id(),
                gap_category="biological",
                severity="moderate",
                description=f"Low knowledge graph coverage ({kg_coverage:.0%})",
                impact="Many edges lack curated biological support",
                recommendation="Query additional databases (BioGRID, Reactome, WikiPathways)",
                estimated_effort="medium",
                fillable_computationally=True,
            ))

        if n_novel_mechanisms > 0:
            gaps.append(EvidenceGap(
                gap_id=self._next_id(),
                gap_category="biological",
                severity="moderate",
                description=f"{n_novel_mechanisms} novel mechanisms without literature support",
                impact="Novel claims may be AI hallucinations",
                recommendation="Conduct literature review and experimental validation",
                estimated_effort="high",
                fillable_computationally=False,
            ))

        return gaps

    def analyze(
        self,
        available_data_layers: list[str],
        methods_applied: list[str],
        validations_performed: list[str],
        sample_sizes: Optional[dict[str, int]] = None,
        has_external_cohort: bool = False,
        n_edges_with_kg: int = 0,
        n_total_edges: int = 0,
        n_novel_mechanisms: int = 0,
    ) -> GapAnalysisResult:
        """
        Run complete gap analysis.
        """
        result = GapAnalysisResult()

        # Collect all gaps
        all_gaps = []
        all_gaps.extend(self.check_data_gaps(available_data_layers, sample_sizes))
        all_gaps.extend(self.check_method_gaps(methods_applied))
        all_gaps.extend(self.check_validation_gaps(validations_performed, has_external_cohort))
        all_gaps.extend(self.check_biological_gaps(n_edges_with_kg, n_total_edges, n_novel_mechanisms))

        result.gaps = all_gaps
        result.n_critical = sum(1 for g in all_gaps if g.severity == "critical")
        result.n_major = sum(1 for g in all_gaps if g.severity == "major")
        result.n_moderate = sum(1 for g in all_gaps if g.severity == "moderate")
        result.n_minor = sum(1 for g in all_gaps if g.severity == "minor")

        # Completeness score
        total_possible = (
            len(self.config.required_data_layers)
            + len(self.config.required_methods)
            + len(self.config.required_validations)
            + 2  # External cohort + KG coverage
        )
        n_gaps = len(all_gaps)
        result.overall_completeness = max(1.0 - (n_gaps / total_possible), 0.0)

        # Priority actions (critical and major gaps first)
        for gap in sorted(all_gaps, key=lambda g: {"critical": 0, "major": 1, "moderate": 2, "minor": 3}.get(g.severity, 4)):
            if gap.severity in ("critical", "major"):
                result.priority_actions.append(
                    f"[{gap.severity.upper()}] {gap.recommendation}"
                )

        logger.info(
            f"Gap analysis: {len(all_gaps)} gaps found "
            f"({result.n_critical} critical, {result.n_major} major), "
            f"completeness={result.overall_completeness:.0%}"
        )
        return result
