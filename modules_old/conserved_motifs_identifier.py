"""
Phase 6: COMPARATIVE EVOLUTION — Module 3
ConservedMotifsIdentifier (INTENT I_04 Module 3)
==================================================
Identifies conserved causal motifs across patient subgroups.

Conserved motifs are subgraph patterns that appear consistently
across multiple patient subgroups or cohorts — indicating
fundamental disease mechanisms that are NOT subgroup-specific.

Types of conserved motifs:
  1. Causal chains (A → B → C consistently present)
  2. Fan-out hubs (one gene driving multiple downstream targets)
  3. Convergence points (multiple causes converging on one target)
  4. Feed-forward loops (A → B, A → C, B → C)

Conserved motifs are high-confidence therapeutic targets because
they are disease-universal rather than subgroup-specific.

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase6.ConservedMotifsIdentifier")


@dataclass
class CausalMotif:
    """A conserved causal motif."""
    motif_id: str
    motif_type: str  # chain | fan_out | convergence | feed_forward
    nodes: list[str]
    edges: list[tuple[str, str]]
    n_subgroups_present: int = 0
    total_subgroups: int = 0
    conservation_score: float = 0.0  # Fraction of subgroups with motif
    mean_weight: float = 0.0
    description: str = ""


@dataclass
class ConservedMotifsResult:
    """Complete conserved motifs analysis."""
    motifs: list[CausalMotif] = field(default_factory=list)
    n_chains: int = 0
    n_fan_outs: int = 0
    n_convergences: int = 0
    n_feed_forwards: int = 0
    universal_targets: list[str] = field(default_factory=list)


@dataclass
class MotifsConfig:
    """Configuration for motif identification."""
    min_conservation: float = 0.7  # Present in ≥70% of subgroups
    min_chain_length: int = 3
    max_chain_length: int = 6
    min_fan_out: int = 3
    min_convergence: int = 3
    min_edge_weight: float = 0.1


class ConservedMotifsIdentifier:
    """
    Identifies conserved causal motifs across patient subgroups.
    """

    def __init__(self, config: Optional[MotifsConfig] = None):
        self.config = config or MotifsConfig()
        self._motif_counter = 0

    def _next_id(self, motif_type: str) -> str:
        self._motif_counter += 1
        return f"MOTIF-{motif_type[:3].upper()}-{self._motif_counter:04d}"

    def _edges_to_graph(self, edges: pd.DataFrame) -> dict[str, list[str]]:
        """Convert edge DataFrame to adjacency list."""
        graph = {}
        for _, row in edges.iterrows():
            src = row["source"]
            tgt = row["target"]
            w = abs(row.get("weight", row.get("confidence", 1.0)))
            if w >= self.config.min_edge_weight:
                graph.setdefault(src, []).append(tgt)
        return graph

    def find_chains(
        self, graph: dict[str, list[str]]
    ) -> list[list[str]]:
        """Find linear causal chains A → B → C → ..."""
        chains = []
        visited = set()

        def dfs(node, path):
            if len(path) >= self.config.min_chain_length:
                chains.append(list(path))
            if len(path) >= self.config.max_chain_length:
                return
            for child in graph.get(node, []):
                if child not in visited:
                    visited.add(child)
                    path.append(child)
                    dfs(child, path)
                    path.pop()
                    visited.discard(child)

        for start_node in graph:
            visited.add(start_node)
            dfs(start_node, [start_node])
            visited.discard(start_node)

        return chains

    def find_fan_outs(
        self, graph: dict[str, list[str]]
    ) -> list[tuple[str, list[str]]]:
        """Find fan-out hubs: one gene driving multiple targets."""
        fan_outs = []
        for node, children in graph.items():
            if len(children) >= self.config.min_fan_out:
                fan_outs.append((node, children))
        return fan_outs

    def find_convergences(
        self, graph: dict[str, list[str]]
    ) -> list[tuple[str, list[str]]]:
        """Find convergence points: multiple causes → one target."""
        # Build reverse graph
        parents = {}
        for src, children in graph.items():
            for tgt in children:
                parents.setdefault(tgt, []).append(src)

        convergences = []
        for node, plist in parents.items():
            if len(plist) >= self.config.min_convergence:
                convergences.append((node, plist))
        return convergences

    def find_feed_forward_loops(
        self, graph: dict[str, list[str]]
    ) -> list[tuple[str, str, str]]:
        """Find feed-forward loops: A → B, A → C, B → C."""
        ffls = []
        for a in graph:
            children_a = set(graph.get(a, []))
            for b in children_a:
                children_b = set(graph.get(b, []))
                # C must be child of both A and B
                common = children_a & children_b
                for c in common:
                    ffls.append((a, b, c))
        return ffls

    def identify_conserved(
        self,
        subgroup_edges: dict[str, pd.DataFrame],
    ) -> ConservedMotifsResult:
        """
        Identify motifs conserved across multiple subgroup DAGs.

        Args:
            subgroup_edges: Dict of subgroup_name → edge DataFrame
        """
        result = ConservedMotifsResult()
        n_subgroups = len(subgroup_edges)

        if n_subgroups < 2:
            return result

        # Build graphs for each subgroup
        graphs = {name: self._edges_to_graph(edges) for name, edges in subgroup_edges.items()}

        # Find motifs in each subgroup
        all_chains = {}
        all_fan_outs = {}
        all_convergences = {}
        all_ffls = {}

        for name, graph in graphs.items():
            for chain in self.find_chains(graph):
                key = tuple(chain)
                all_chains.setdefault(key, set()).add(name)

            for hub, children in self.find_fan_outs(graph):
                key = hub
                all_fan_outs.setdefault(key, set()).add(name)

            for target, parents in self.find_convergences(graph):
                key = target
                all_convergences.setdefault(key, set()).add(name)

            for ffl in self.find_feed_forward_loops(graph):
                key = ffl
                all_ffls.setdefault(key, set()).add(name)

        min_present = int(n_subgroups * self.config.min_conservation)

        # Filter to conserved motifs
        for chain, subgroups in all_chains.items():
            if len(subgroups) >= min_present:
                nodes = list(chain)
                edges = [(nodes[i], nodes[i + 1]) for i in range(len(nodes) - 1)]
                motif = CausalMotif(
                    motif_id=self._next_id("chain"),
                    motif_type="chain",
                    nodes=nodes,
                    edges=edges,
                    n_subgroups_present=len(subgroups),
                    total_subgroups=n_subgroups,
                    conservation_score=len(subgroups) / n_subgroups,
                    description=f"Conserved chain: {' → '.join(nodes)}",
                )
                result.motifs.append(motif)
                result.n_chains += 1

        for hub, subgroups in all_fan_outs.items():
            if len(subgroups) >= min_present:
                motif = CausalMotif(
                    motif_id=self._next_id("fanout"),
                    motif_type="fan_out",
                    nodes=[hub],
                    edges=[],
                    n_subgroups_present=len(subgroups),
                    total_subgroups=n_subgroups,
                    conservation_score=len(subgroups) / n_subgroups,
                    description=f"Conserved hub: {hub}",
                )
                result.motifs.append(motif)
                result.n_fan_outs += 1

        for target, subgroups in all_convergences.items():
            if len(subgroups) >= min_present:
                motif = CausalMotif(
                    motif_id=self._next_id("conv"),
                    motif_type="convergence",
                    nodes=[target],
                    edges=[],
                    n_subgroups_present=len(subgroups),
                    total_subgroups=n_subgroups,
                    conservation_score=len(subgroups) / n_subgroups,
                    description=f"Conserved convergence point: {target}",
                )
                result.motifs.append(motif)
                result.n_convergences += 1

        for ffl, subgroups in all_ffls.items():
            if len(subgroups) >= min_present:
                a, b, c = ffl
                motif = CausalMotif(
                    motif_id=self._next_id("ffl"),
                    motif_type="feed_forward",
                    nodes=[a, b, c],
                    edges=[(a, b), (a, c), (b, c)],
                    n_subgroups_present=len(subgroups),
                    total_subgroups=n_subgroups,
                    conservation_score=len(subgroups) / n_subgroups,
                    description=f"Feed-forward loop: {a} → {b} → {c}, {a} → {c}",
                )
                result.motifs.append(motif)
                result.n_feed_forwards += 1

        # Universal targets: genes appearing in conserved motifs
        universal = set()
        for motif in result.motifs:
            universal.update(motif.nodes)
        result.universal_targets = sorted(universal)

        logger.info(
            f"Conserved motifs: {len(result.motifs)} total "
            f"({result.n_chains} chains, {result.n_fan_outs} fan-outs, "
            f"{result.n_convergences} convergences, {result.n_feed_forwards} FFLs), "
            f"{len(result.universal_targets)} universal targets"
        )
        return result
