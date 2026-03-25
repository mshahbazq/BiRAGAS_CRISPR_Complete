"""
Phase 6: COMPARATIVE EVOLUTION — Module 2
DAGComparator (INTENT I_04 Module 2)
======================================
Compares causal DAG architectures between patient subgroups.

Performs systematic edge-by-edge comparison to identify:
  1. Shared edges (common disease mechanism)
  2. Subgroup-specific edges (precision medicine targets)
  3. Differential edge strengths (same edge, different magnitude)
  4. Structural divergence metrics

This is the molecular foundation of companion diagnostic
(CDx) development — the edges that differ between subgroups
define the biomarker panel.

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase6.DAGComparator")


@dataclass
class EdgeComparison:
    """Comparison of a single edge across subgroups."""
    source: str
    target: str
    present_in_a: bool = False
    present_in_b: bool = False
    weight_a: float = 0.0
    weight_b: float = 0.0
    weight_difference: float = 0.0
    classification: str = "absent"  # shared | a_specific | b_specific | differential | absent


@dataclass
class DAGComparisonResult:
    """Complete DAG comparison result."""
    subgroup_a: str
    subgroup_b: str
    edge_comparisons: list[EdgeComparison] = field(default_factory=list)
    # Summary counts
    n_shared: int = 0
    n_a_specific: int = 0
    n_b_specific: int = 0
    n_differential: int = 0
    # Metrics
    jaccard_similarity: float = 0.0
    structural_divergence: float = 0.0
    # CDx candidates
    cdx_candidates: list[str] = field(default_factory=list)
    # Precision medicine targets
    subgroup_specific_targets: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class ComparatorConfig:
    """Configuration for DAG comparison."""
    weight_difference_threshold: float = 0.3  # >30% difference = differential
    min_edge_weight: float = 0.1
    cdx_min_specificity: float = 0.8


class DAGComparator:
    """
    Compares causal DAG architectures between patient subgroups.

    Identifies which causal edges are shared vs. subgroup-specific,
    enabling precision medicine target selection and CDx development.
    """

    def __init__(self, config: Optional[ComparatorConfig] = None):
        self.config = config or ComparatorConfig()

    def _edges_to_dict(self, edges: pd.DataFrame) -> dict[tuple[str, str], float]:
        """Convert edge DataFrame to (source, target) → weight dict."""
        edge_dict = {}
        for _, row in edges.iterrows():
            key = (row["source"], row["target"])
            weight = abs(row.get("weight", row.get("confidence", 1.0)))
            edge_dict[key] = weight
        return edge_dict

    def compare_dags(
        self,
        edges_a: pd.DataFrame,
        edges_b: pd.DataFrame,
        subgroup_a_name: str = "subgroup_A",
        subgroup_b_name: str = "subgroup_B",
    ) -> DAGComparisonResult:
        """
        Compare two DAGs edge-by-edge.
        """
        result = DAGComparisonResult(
            subgroup_a=subgroup_a_name,
            subgroup_b=subgroup_b_name,
        )

        dict_a = self._edges_to_dict(edges_a)
        dict_b = self._edges_to_dict(edges_b)

        all_edges = set(dict_a.keys()) | set(dict_b.keys())

        comparisons = []
        for edge in all_edges:
            src, tgt = edge
            in_a = edge in dict_a and dict_a[edge] >= self.config.min_edge_weight
            in_b = edge in dict_b and dict_b[edge] >= self.config.min_edge_weight
            w_a = dict_a.get(edge, 0.0)
            w_b = dict_b.get(edge, 0.0)

            # Classification
            if in_a and in_b:
                diff = abs(w_a - w_b) / max(w_a, w_b, 1e-10)
                if diff > self.config.weight_difference_threshold:
                    classification = "differential"
                else:
                    classification = "shared"
            elif in_a and not in_b:
                classification = "a_specific"
                diff = 1.0
            elif not in_a and in_b:
                classification = "b_specific"
                diff = 1.0
            else:
                classification = "absent"
                diff = 0.0

            comp = EdgeComparison(
                source=src,
                target=tgt,
                present_in_a=in_a,
                present_in_b=in_b,
                weight_a=w_a,
                weight_b=w_b,
                weight_difference=diff,
                classification=classification,
            )
            comparisons.append(comp)

        result.edge_comparisons = comparisons
        result.n_shared = sum(1 for c in comparisons if c.classification == "shared")
        result.n_a_specific = sum(1 for c in comparisons if c.classification == "a_specific")
        result.n_b_specific = sum(1 for c in comparisons if c.classification == "b_specific")
        result.n_differential = sum(1 for c in comparisons if c.classification == "differential")

        # Jaccard similarity
        edges_a_set = {e for e in dict_a if dict_a[e] >= self.config.min_edge_weight}
        edges_b_set = {e for e in dict_b if dict_b[e] >= self.config.min_edge_weight}
        union = len(edges_a_set | edges_b_set)
        intersection = len(edges_a_set & edges_b_set)
        result.jaccard_similarity = intersection / union if union > 0 else 0.0
        result.structural_divergence = 1.0 - result.jaccard_similarity

        # CDx candidates: genes that are targets of subgroup-specific edges
        cdx_genes = set()
        a_targets = set()
        b_targets = set()

        for comp in comparisons:
            if comp.classification == "a_specific":
                cdx_genes.add(comp.source)
                cdx_genes.add(comp.target)
                a_targets.add(comp.target)
            elif comp.classification == "b_specific":
                cdx_genes.add(comp.source)
                cdx_genes.add(comp.target)
                b_targets.add(comp.target)

        result.cdx_candidates = sorted(cdx_genes)
        result.subgroup_specific_targets = {
            subgroup_a_name: sorted(a_targets),
            subgroup_b_name: sorted(b_targets),
        }

        logger.info(
            f"DAG comparison {subgroup_a_name} vs {subgroup_b_name}: "
            f"{result.n_shared} shared, {result.n_a_specific} A-specific, "
            f"{result.n_b_specific} B-specific, {result.n_differential} differential, "
            f"Jaccard={result.jaccard_similarity:.3f}"
        )
        return result

    def to_dataframe(self, result: DAGComparisonResult) -> pd.DataFrame:
        """Convert comparison to DataFrame."""
        records = []
        for comp in result.edge_comparisons:
            records.append({
                "source": comp.source,
                "target": comp.target,
                "present_in_A": comp.present_in_a,
                "present_in_B": comp.present_in_b,
                "weight_A": comp.weight_a,
                "weight_B": comp.weight_b,
                "weight_difference": comp.weight_difference,
                "classification": comp.classification,
            })
        return pd.DataFrame(records)
