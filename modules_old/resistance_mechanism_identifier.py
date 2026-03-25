"""
Phase 4: IN-SILICO PERTURBATION — Module 3
ResistanceMechanismIdentifier (INTENT I_05 Module 3)
=====================================================
Identifies potential drug resistance mechanisms from the causal DAG.

When a gene is pharmacologically inhibited, the disease system may
route around the blocked node through alternative causal paths.
This module identifies those "escape routes" — the molecular basis
of acquired drug resistance.

Features:
  1. Alternative path detection (bypass routes around intervention)
  2. Feedback loop identification (homeostatic resistance)
  3. Redundant pathway scoring
  4. Resistance probability estimation
  5. Combination target suggestion (block escape routes)

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase4.ResistanceMechanismIdentifier")


@dataclass
class ResistanceMechanism:
    """A single identified resistance mechanism."""
    mechanism_id: str
    mechanism_type: str  # bypass | feedback | redundancy | upregulation
    description: str
    alternative_path: list[str]  # Gene chain of escape route
    bypass_target: str           # The gene being bypassed
    endpoint: str                # The disease-relevant endpoint being maintained
    resistance_probability: float = 0.0
    suggested_co_target: str = ""  # Gene to co-target to block escape
    confidence: float = 0.0


@dataclass
class ResistanceAnalysisResult:
    """Complete resistance analysis for an intervention."""
    intervention_target: str
    mechanisms: list[ResistanceMechanism] = field(default_factory=list)
    n_bypass_routes: int = 0
    n_feedback_loops: int = 0
    n_redundant_pathways: int = 0
    overall_resistance_risk: str = "unknown"  # low | moderate | high
    suggested_combinations: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class ResistanceConfig:
    """Configuration for resistance mechanism identification."""
    max_path_length: int = 6
    min_path_weight: float = 0.1
    redundancy_threshold: float = 0.5  # Similarity threshold for redundant paths


class ResistanceMechanismIdentifier:
    """
    Identifies drug resistance mechanisms from the causal DAG.

    Scans for:
      1. Bypass paths: Alternative routes from upstream to
         downstream of the intervention target
      2. Feedback loops: Homeostatic mechanisms that counteract
         the intervention
      3. Redundant pathways: Parallel paths that maintain
         the disease phenotype even when one is blocked
    """

    def __init__(self, config: Optional[ResistanceConfig] = None):
        self.config = config or ResistanceConfig()
        self._mech_counter = 0

    def _next_id(self) -> str:
        self._mech_counter += 1
        return f"RES-{self._mech_counter:04d}"

    def _build_graph(self, dag_edges: pd.DataFrame) -> tuple[dict, dict, set]:
        """Build adjacency lists from edge DataFrame."""
        children = {}
        parents = {}
        all_nodes = set()

        for _, edge in dag_edges.iterrows():
            src = edge["source"]
            tgt = edge["target"]
            w = abs(edge.get("weight", edge.get("confidence", 1.0)))

            all_nodes.add(src)
            all_nodes.add(tgt)

            children.setdefault(src, []).append((tgt, w))
            parents.setdefault(tgt, []).append((src, w))

        return children, parents, all_nodes

    def _find_all_paths(
        self,
        children: dict,
        start: str,
        end: str,
        max_length: int,
        exclude_nodes: Optional[set[str]] = None,
    ) -> list[list[str]]:
        """Find all paths from start to end, optionally excluding nodes."""
        exclude = exclude_nodes or set()
        paths = []

        def dfs(current, path, visited):
            if len(path) > max_length:
                return
            if current == end:
                paths.append(list(path))
                return
            for child, _ in children.get(current, []):
                if child not in visited and child not in exclude:
                    visited.add(child)
                    path.append(child)
                    dfs(child, path, visited)
                    path.pop()
                    visited.discard(child)

        dfs(start, [start], {start})
        return paths

    def find_bypass_routes(
        self,
        target_gene: str,
        dag_edges: pd.DataFrame,
        disease_endpoints: set[str],
    ) -> list[ResistanceMechanism]:
        """
        Find bypass routes around the intervention target.

        A bypass route is a path from upstream of the target to
        downstream disease endpoints that does NOT pass through
        the target gene.
        """
        children, parents, _ = self._build_graph(dag_edges)
        mechanisms = []

        # Find upstream nodes (parents/ancestors of target)
        upstream = set()
        queue = list(parents.get(target_gene, []))
        while queue:
            node, _ = queue.pop(0)
            if node not in upstream:
                upstream.add(node)
                queue.extend(parents.get(node, []))

        # For each disease endpoint, find paths that bypass the target
        for endpoint in disease_endpoints:
            for upstream_node in upstream:
                bypass_paths = self._find_all_paths(
                    children, upstream_node, endpoint,
                    self.config.max_path_length,
                    exclude_nodes={target_gene},
                )

                for path in bypass_paths:
                    # Score path by minimum edge weight
                    path_weight = 1.0
                    for i in range(len(path) - 1):
                        for child, w in children.get(path[i], []):
                            if child == path[i + 1]:
                                path_weight = min(path_weight, w)
                                break

                    if path_weight >= self.config.min_path_weight:
                        mech = ResistanceMechanism(
                            mechanism_id=self._next_id(),
                            mechanism_type="bypass",
                            description=(
                                f"Bypass route from {upstream_node} to {endpoint} "
                                f"avoiding {target_gene} via {' → '.join(path)}"
                            ),
                            alternative_path=path,
                            bypass_target=target_gene,
                            endpoint=endpoint,
                            resistance_probability=path_weight,
                            suggested_co_target=path[len(path) // 2],  # Middle of bypass
                            confidence=path_weight,
                        )
                        mechanisms.append(mech)

        return mechanisms

    def find_feedback_loops(
        self,
        target_gene: str,
        dag_edges: pd.DataFrame,
    ) -> list[ResistanceMechanism]:
        """
        Find feedback loops involving the target gene.

        Feedback loops create homeostatic resistance:
        when A is inhibited, the feedback upregulates A (or its function).
        """
        children, parents, _ = self._build_graph(dag_edges)
        mechanisms = []

        # Find downstream nodes of target
        downstream = set()
        queue = [c for c, _ in children.get(target_gene, [])]
        while queue:
            node = queue.pop(0)
            if node not in downstream:
                downstream.add(node)
                queue.extend([c for c, _ in children.get(node, [])])

        # Check if any downstream node feeds back to target's parents
        target_parents = set(p for p, _ in parents.get(target_gene, []))

        for ds_node in downstream:
            ds_children = set(c for c, _ in children.get(ds_node, []))
            feedback_targets = ds_children & target_parents

            for fb_target in feedback_targets:
                path = self._find_all_paths(
                    children, target_gene, fb_target,
                    self.config.max_path_length
                )
                if path:
                    mech = ResistanceMechanism(
                        mechanism_id=self._next_id(),
                        mechanism_type="feedback",
                        description=(
                            f"Feedback loop: {target_gene} → ... → {ds_node} → "
                            f"{fb_target} → {target_gene} (homeostatic resistance)"
                        ),
                        alternative_path=path[0] if path else [],
                        bypass_target=target_gene,
                        endpoint=target_gene,
                        resistance_probability=0.6,
                        suggested_co_target=ds_node,
                        confidence=0.5,
                    )
                    mechanisms.append(mech)

        return mechanisms

    def find_redundant_pathways(
        self,
        target_gene: str,
        dag_edges: pd.DataFrame,
        disease_endpoints: set[str],
    ) -> list[ResistanceMechanism]:
        """
        Find redundant pathways that can substitute for the target.

        Redundancy = multiple independent paths to the same endpoint
        that serve the same biological function.
        """
        children, parents, _ = self._build_graph(dag_edges)
        mechanisms = []

        # Find all paths from target to each endpoint
        for endpoint in disease_endpoints:
            target_paths = self._find_all_paths(
                children, target_gene, endpoint, self.config.max_path_length
            )

            if len(target_paths) <= 1:
                continue

            # Multiple paths = redundancy
            for i, path in enumerate(target_paths[1:], 1):
                # Check if paths share fewer than 50% nodes
                shared = set(target_paths[0]) & set(path)
                similarity = len(shared) / max(len(target_paths[0]), len(path))

                if similarity < self.config.redundancy_threshold:
                    mech = ResistanceMechanism(
                        mechanism_id=self._next_id(),
                        mechanism_type="redundancy",
                        description=(
                            f"Redundant pathway to {endpoint}: "
                            f"primary={' → '.join(target_paths[0])}, "
                            f"alternate={' → '.join(path)}"
                        ),
                        alternative_path=path,
                        bypass_target=target_gene,
                        endpoint=endpoint,
                        resistance_probability=1 - similarity,
                        suggested_co_target=path[1] if len(path) > 1 else path[0],
                        confidence=0.7,
                    )
                    mechanisms.append(mech)

        return mechanisms

    def analyze(
        self,
        target_gene: str,
        dag_edges: pd.DataFrame,
        disease_endpoints: set[str],
    ) -> ResistanceAnalysisResult:
        """
        Run full resistance mechanism analysis for an intervention target.
        """
        result = ResistanceAnalysisResult(intervention_target=target_gene)

        # Find all mechanism types
        bypass = self.find_bypass_routes(target_gene, dag_edges, disease_endpoints)
        feedback = self.find_feedback_loops(target_gene, dag_edges)
        redundancy = self.find_redundant_pathways(target_gene, dag_edges, disease_endpoints)

        result.mechanisms = bypass + feedback + redundancy
        result.n_bypass_routes = len(bypass)
        result.n_feedback_loops = len(feedback)
        result.n_redundant_pathways = len(redundancy)

        # Overall risk
        total = len(result.mechanisms)
        if total == 0:
            result.overall_resistance_risk = "low"
        elif total <= 3:
            result.overall_resistance_risk = "moderate"
        else:
            result.overall_resistance_risk = "high"

        # Suggest combinations
        co_targets = set()
        for mech in result.mechanisms:
            if mech.suggested_co_target:
                co_targets.add(mech.suggested_co_target)

        result.suggested_combinations = [
            (target_gene, ct) for ct in co_targets
        ]

        logger.info(
            f"Resistance analysis for {target_gene}: "
            f"{total} mechanisms ({result.n_bypass_routes} bypass, "
            f"{result.n_feedback_loops} feedback, "
            f"{result.n_redundant_pathways} redundancy), "
            f"risk={result.overall_resistance_risk}"
        )
        return result
