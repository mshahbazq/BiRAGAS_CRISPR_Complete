"""
Phase 4: IN-SILICO PERTURBATION — Module 2
DAGPropagationEngine (INTENT I_05 Module 2)
=============================================
Propagates intervention effects through the causal DAG.

Computes cascading molecular changes: given an intervention
at node X, what happens to every downstream node at each
level of the causal cascade?

Features:
  1. Level-by-level propagation (first-order, second-order, etc.)
  2. Signal attenuation modeling (effects decay with distance)
  3. Non-linear saturation effects
  4. Feedback loop detection and handling
  5. Biomarker response prediction

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("BiRAGAS.Phase4.DAGPropagationEngine")


@dataclass
class PropagationLevel:
    """Effects at a single propagation level (distance from intervention)."""
    level: int
    affected_genes: dict[str, float] = field(default_factory=dict)  # gene → fold-change
    cumulative_attenuation: float = 1.0


@dataclass
class PropagationResult:
    """Complete propagation analysis result."""
    intervention_gene: str
    intervention_magnitude: float
    levels: list[PropagationLevel] = field(default_factory=list)
    total_affected: int = 0
    max_propagation_depth: int = 0
    # Biomarker predictions
    predicted_biomarkers: list[dict] = field(default_factory=list)
    # Network effect summary
    direct_effects: dict[str, float] = field(default_factory=dict)
    cascading_effects: dict[str, float] = field(default_factory=dict)
    all_effects: dict[str, float] = field(default_factory=dict)


@dataclass
class PropagationConfig:
    """Configuration for propagation engine."""
    max_depth: int = 10
    attenuation_factor: float = 0.7  # Effect decays by 30% per level
    min_propagated_effect: float = 0.01
    saturation_threshold: float = 5.0  # Max fold-change cap
    biomarker_effect_threshold: float = 0.2  # Minimum FC for biomarker


class DAGPropagationEngine:
    """
    Propagates causal effects through the DAG network.

    Models how a perturbation at one node cascades through
    the entire causal network, with realistic signal attenuation
    and saturation effects.
    """

    def __init__(self, config: Optional[PropagationConfig] = None):
        self.config = config or PropagationConfig()

    def _build_adjacency_with_weights(
        self, dag_edges: pd.DataFrame
    ) -> tuple[dict[str, list[tuple[str, float]]], set[str]]:
        """Build directed adjacency list with edge weights."""
        children = {}
        all_nodes = set()

        for _, edge in dag_edges.iterrows():
            src = edge["source"]
            tgt = edge["target"]
            w = edge.get("weight", edge.get("confidence", 1.0))

            all_nodes.add(src)
            all_nodes.add(tgt)

            if src not in children:
                children[src] = []
            children[src].append((tgt, float(abs(w))))

        return children, all_nodes

    def _apply_saturation(self, effect: float) -> float:
        """Apply biological saturation: effects can't grow unbounded."""
        cap = self.config.saturation_threshold
        if effect > cap:
            return cap
        elif effect < -cap:
            return -cap
        return effect

    def propagate(
        self,
        intervention_gene: str,
        intervention_magnitude: float,
        dag_edges: pd.DataFrame,
        expression_means: Optional[dict[str, float]] = None,
    ) -> PropagationResult:
        """
        Propagate intervention effects level-by-level through the DAG.

        Level 0: Intervention node (directly modified)
        Level 1: Direct children (first-order effects)
        Level 2: Children of children (second-order cascading)
        ... and so on until effects attenuate below threshold.
        """
        children, all_nodes = self._build_adjacency_with_weights(dag_edges)

        result = PropagationResult(
            intervention_gene=intervention_gene,
            intervention_magnitude=intervention_magnitude,
        )

        # Track effects at each node
        node_effects = {}
        node_effects[intervention_gene] = intervention_magnitude

        # BFS level-by-level propagation
        current_level = {intervention_gene}
        visited = {intervention_gene}

        for depth in range(1, self.config.max_depth + 1):
            next_level_genes = {}
            attenuation = self.config.attenuation_factor ** depth

            for node in current_level:
                parent_effect = node_effects.get(node, 0.0)

                for child, weight in children.get(node, []):
                    if child in visited:
                        continue

                    # Propagated effect = parent_effect × weight × attenuation
                    propagated = parent_effect * weight * attenuation
                    propagated = self._apply_saturation(propagated)

                    if abs(propagated) >= self.config.min_propagated_effect:
                        if child in next_level_genes:
                            # Multiple parents: sum effects
                            next_level_genes[child] += propagated
                        else:
                            next_level_genes[child] = propagated

            if not next_level_genes:
                break

            # Record this level
            level = PropagationLevel(
                level=depth,
                affected_genes=dict(next_level_genes),
                cumulative_attenuation=attenuation,
            )
            result.levels.append(level)

            # Update tracking
            for gene, effect in next_level_genes.items():
                node_effects[gene] = effect
                visited.add(gene)

                if depth == 1:
                    result.direct_effects[gene] = effect
                else:
                    result.cascading_effects[gene] = effect

            current_level = set(next_level_genes.keys())

        # All effects
        result.all_effects = {
            gene: effect for gene, effect in node_effects.items()
            if gene != intervention_gene
        }
        result.total_affected = len(result.all_effects)
        result.max_propagation_depth = len(result.levels)

        # Biomarker predictions
        for gene, effect in result.all_effects.items():
            if abs(effect) >= self.config.biomarker_effect_threshold:
                baseline = expression_means.get(gene, 1.0) if expression_means else 1.0
                result.predicted_biomarkers.append({
                    "gene": gene,
                    "predicted_fold_change": 1.0 + effect,
                    "baseline_expression": baseline,
                    "predicted_expression": baseline * (1.0 + effect),
                    "propagation_depth": next(
                        (lv.level for lv in result.levels if gene in lv.affected_genes),
                        0,
                    ),
                    "measurable": abs(effect) > 0.3,
                })

        logger.info(
            f"Propagation from {intervention_gene}: "
            f"{result.total_affected} genes affected across "
            f"{result.max_propagation_depth} levels"
        )
        return result

    def compare_propagations(
        self,
        result_a: PropagationResult,
        result_b: PropagationResult,
    ) -> dict:
        """
        Compare propagation profiles of two different interventions.

        Useful for selecting between drug candidates targeting
        different genes.
        """
        genes_a = set(result_a.all_effects.keys())
        genes_b = set(result_b.all_effects.keys())

        shared = genes_a & genes_b
        unique_a = genes_a - genes_b
        unique_b = genes_b - genes_a

        return {
            "intervention_a": result_a.intervention_gene,
            "intervention_b": result_b.intervention_gene,
            "shared_affected": len(shared),
            "unique_to_a": len(unique_a),
            "unique_to_b": len(unique_b),
            "total_a": len(genes_a),
            "total_b": len(genes_b),
            "overlap_coefficient": len(shared) / min(len(genes_a), len(genes_b)) if min(len(genes_a), len(genes_b)) > 0 else 0,
            "shared_genes": list(shared),
        }
