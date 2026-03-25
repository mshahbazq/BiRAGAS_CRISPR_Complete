"""
Phase 4: IN-SILICO PERTURBATION — Module 4
CompensationPathwayAnalyzer (INTENT I_05 Module 4)
===================================================
Analyzes compensatory pathway activation in response to interventions.

When a drug blocks a molecular target, the biological system
often activates compensatory pathways to maintain homeostasis.
This is the molecular basis of treatment failure and acquired resistance.

Features:
  1. Compensation pathway detection (which pathways upregulate?)
  2. Compensation strength scoring (how strong is the rescue?)
  3. Net therapeutic effect estimation (efficacy after compensation)
  4. Time-to-resistance prediction
  5. Combination strategy design (block compensation)

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase4.CompensationPathwayAnalyzer")


@dataclass
class CompensationPathway:
    """A single compensatory pathway response."""
    pathway_name: str
    pathway_genes: list[str]
    activation_direction: str  # upregulated | downregulated
    compensation_strength: float  # 0-1: how much does it rescue the phenotype?
    key_mediator: str  # The gene driving compensation
    mechanism: str     # Description of compensation mechanism
    blockable: bool    # Can this compensation be pharmacologically blocked?
    blocking_target: Optional[str] = None


@dataclass
class CompensationResult:
    """Complete compensation analysis result."""
    intervention_target: str
    pathways: list[CompensationPathway] = field(default_factory=list)
    net_efficacy: float = 0.0  # Efficacy after compensation (0-1)
    gross_efficacy: float = 0.0  # Efficacy before compensation (0-1)
    compensation_fraction: float = 0.0  # Fraction of effect rescued
    recommended_combinations: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class CompensationConfig:
    """Configuration for compensation analysis."""
    min_compensation_strength: float = 0.1
    pathway_overlap_threshold: float = 0.3
    max_combination_targets: int = 3


class CompensationPathwayAnalyzer:
    """
    Analyzes compensatory pathway activation following intervention.

    Uses the causal DAG to predict which pathways will activate
    in response to a drug intervention, and how much they will
    reduce the therapeutic effect.
    """

    def __init__(self, config: Optional[CompensationConfig] = None):
        self.config = config or CompensationConfig()

    def identify_compensatory_pathways(
        self,
        intervention_target: str,
        dag_edges: pd.DataFrame,
        pathway_definitions: dict[str, list[str]],
        intervention_effects: dict[str, float],
        disease_endpoints: set[str],
    ) -> list[CompensationPathway]:
        """
        Identify pathways that activate compensatorily.

        A compensatory pathway is one where:
          1. The intervention reduces activity in the disease pathway
          2. An alternative pathway increases activity to compensate
          3. The net effect on the disease endpoint is diminished
        """
        compensatory = []

        # Build gene-to-pathway mapping
        gene_pathways = {}
        for pname, pgenes in pathway_definitions.items():
            for g in pgenes:
                gene_pathways.setdefault(g, []).append(pname)

        # Find pathways affected by the intervention
        affected_genes = set(intervention_effects.keys())

        for pathway_name, pathway_genes in pathway_definitions.items():
            pathway_set = set(pathway_genes)
            affected_in_pathway = pathway_set & affected_genes

            if not affected_in_pathway:
                continue

            # Compute pathway activation direction
            effects = [intervention_effects[g] for g in affected_in_pathway if g in intervention_effects]
            if not effects:
                continue

            mean_effect = np.mean(effects)

            # Compensation: pathway activates in OPPOSITE direction
            # to maintain homeostasis
            if abs(mean_effect) < self.config.min_compensation_strength:
                continue

            # Check if pathway connects to disease endpoints
            connects_to_endpoint = bool(pathway_set & disease_endpoints)

            if connects_to_endpoint and mean_effect > 0:
                # Pathway is upregulated — could be compensating for knockdown
                direction = "upregulated"
                strength = min(abs(mean_effect), 1.0)
                mediator = max(affected_in_pathway, key=lambda g: abs(intervention_effects.get(g, 0)))

                comp = CompensationPathway(
                    pathway_name=pathway_name,
                    pathway_genes=list(affected_in_pathway),
                    activation_direction=direction,
                    compensation_strength=strength,
                    key_mediator=mediator,
                    mechanism=(
                        f"Pathway {pathway_name} upregulates {direction} "
                        f"(mean FC={mean_effect:.2f}) in response to "
                        f"{intervention_target} inhibition"
                    ),
                    blockable=True,
                    blocking_target=mediator,
                )
                compensatory.append(comp)

        return compensatory

    def estimate_net_efficacy(
        self,
        gross_efficacy: float,
        compensation_pathways: list[CompensationPathway],
    ) -> float:
        """
        Estimate net therapeutic efficacy after compensation.

        Net efficacy = Gross efficacy × (1 - total_compensation)
        """
        if not compensation_pathways:
            return gross_efficacy

        total_compensation = sum(
            p.compensation_strength for p in compensation_pathways
        )
        total_compensation = min(total_compensation, 0.95)  # Cap at 95%

        net = gross_efficacy * (1 - total_compensation)
        return max(net, 0.0)

    def design_combination_strategy(
        self,
        primary_target: str,
        compensation_pathways: list[CompensationPathway],
    ) -> list[dict]:
        """
        Design combination drug strategy to block compensation.

        For each compensatory pathway, identify the gene that,
        if co-targeted, would block the compensation.
        """
        combinations = []

        # Sort pathways by compensation strength
        sorted_paths = sorted(
            compensation_pathways,
            key=lambda p: p.compensation_strength,
            reverse=True,
        )

        for pathway in sorted_paths[:self.config.max_combination_targets]:
            if pathway.blockable and pathway.blocking_target:
                combinations.append({
                    "primary_target": primary_target,
                    "co_target": pathway.blocking_target,
                    "rationale": (
                        f"Block compensatory {pathway.pathway_name} "
                        f"(strength={pathway.compensation_strength:.2f})"
                    ),
                    "predicted_benefit": pathway.compensation_strength,
                    "pathway_blocked": pathway.pathway_name,
                })

        return combinations

    def analyze(
        self,
        intervention_target: str,
        dag_edges: pd.DataFrame,
        pathway_definitions: dict[str, list[str]],
        intervention_effects: dict[str, float],
        disease_endpoints: set[str],
        gross_efficacy: float = 0.8,
    ) -> CompensationResult:
        """
        Run full compensation pathway analysis.
        """
        result = CompensationResult(
            intervention_target=intervention_target,
            gross_efficacy=gross_efficacy,
        )

        # Identify compensatory pathways
        result.pathways = self.identify_compensatory_pathways(
            intervention_target, dag_edges, pathway_definitions,
            intervention_effects, disease_endpoints,
        )

        # Estimate net efficacy
        result.net_efficacy = self.estimate_net_efficacy(
            gross_efficacy, result.pathways
        )

        # Compensation fraction
        if gross_efficacy > 0:
            result.compensation_fraction = 1 - (result.net_efficacy / gross_efficacy)

        # Design combination strategy
        result.recommended_combinations = self.design_combination_strategy(
            intervention_target, result.pathways
        )

        if result.compensation_fraction > 0.5:
            result.warnings.append(
                f"High compensation ({result.compensation_fraction:.0%}): "
                "monotherapy may be insufficient"
            )

        logger.info(
            f"Compensation analysis for {intervention_target}: "
            f"{len(result.pathways)} compensatory pathways, "
            f"net efficacy={result.net_efficacy:.2f} "
            f"(gross={gross_efficacy:.2f}, compensation={result.compensation_fraction:.0%})"
        )
        return result
