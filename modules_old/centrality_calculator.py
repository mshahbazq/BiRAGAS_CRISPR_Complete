"""
Phase 2: NETWORK CAUSAL IMPORTANCE — Module 1
CentralityCalculator (INTENT I_01 Module 2)
=============================================
Computes causal centrality metrics for nodes in the DAG.

Determines which genes are the most causally important —
not by simple connectivity, but by their position in the
causal flow of information through the network.

Metrics computed:
  1. Causal Betweenness: How often a node lies on causal paths
  2. Causal Closeness: How close a node is to all downstream effects
  3. PageRank (causal): Importance via recursive causal influence
  4. Out-degree Centrality: Direct downstream causal impact
  5. Causal Influence Score: Composite metric for driver ranking

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase2.CentralityCalculator")


@dataclass
class NodeCentrality:
    """Centrality metrics for a single node."""
    node: str
    causal_betweenness: float = 0.0
    causal_closeness: float = 0.0
    causal_pagerank: float = 0.0
    out_degree: int = 0
    in_degree: int = 0
    causal_influence_score: float = 0.0
    downstream_reach: int = 0
    upstream_reach: int = 0
    is_root: bool = False
    is_hub: bool = False


@dataclass
class CentralityResult:
    """Complete centrality analysis result."""
    node_centralities: list[NodeCentrality] = field(default_factory=list)
    top_drivers: list[str] = field(default_factory=list)
    hub_nodes: list[str] = field(default_factory=list)
    root_nodes: list[str] = field(default_factory=list)
    n_nodes: int = 0
    n_edges: int = 0


@dataclass
class CentralityConfig:
    """Configuration for centrality computation."""
    pagerank_damping: float = 0.85
    pagerank_max_iter: int = 100
    pagerank_tolerance: float = 1e-6
    hub_threshold_percentile: float = 90.0
    top_n_drivers: int = 20
    # Composite score weights
    w_betweenness: float = 0.25
    w_closeness: float = 0.15
    w_pagerank: float = 0.30
    w_out_degree: float = 0.15
    w_downstream_reach: float = 0.15


class CentralityCalculator:
    """
    Computes causal centrality metrics for DAG nodes.

    Unlike standard network centrality, causal centrality respects
    edge directionality — a node's importance is determined by its
    position in the causal flow, not just its connectivity.

    This module corresponds to INTENT I_01 Module 2.
    """

    def __init__(self, config: Optional[CentralityConfig] = None):
        self.config = config or CentralityConfig()

    def _build_adjacency(
        self, edges: pd.DataFrame
    ) -> tuple[np.ndarray, list[str], dict[str, int]]:
        """Build adjacency matrix from edge DataFrame."""
        nodes = sorted(set(
            edges["source"].tolist() + edges["target"].tolist()
        ))
        n = len(nodes)
        idx = {name: i for i, name in enumerate(nodes)}
        adj = np.zeros((n, n))

        for _, row in edges.iterrows():
            src = row["source"]
            tgt = row["target"]
            w = row.get("weight", row.get("confidence", 1.0))
            if src in idx and tgt in idx:
                adj[idx[src], idx[tgt]] = abs(w)

        return adj, nodes, idx

    def compute_out_in_degree(
        self, adj: np.ndarray, nodes: list[str]
    ) -> dict[str, tuple[int, int]]:
        """Compute out-degree and in-degree for each node."""
        result = {}
        for i, node in enumerate(nodes):
            out_d = int(np.sum(adj[i, :] > 0))
            in_d = int(np.sum(adj[:, i] > 0))
            result[node] = (out_d, in_d)
        return result

    def compute_causal_betweenness(
        self, adj: np.ndarray, nodes: list[str]
    ) -> dict[str, float]:
        """
        Causal betweenness centrality.

        Measures how often a node lies on the shortest causal path
        between other pairs of nodes. High betweenness = critical
        mediator in causal chains.
        """
        n = len(nodes)
        betweenness = np.zeros(n)

        # Floyd-Warshall for shortest paths on DAG
        dist = np.full((n, n), np.inf)
        next_node = np.full((n, n), -1, dtype=int)

        for i in range(n):
            dist[i, i] = 0
            for j in range(n):
                if adj[i, j] > 0:
                    dist[i, j] = 1.0 / adj[i, j]  # Weight inversely
                    next_node[i, j] = j

        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if dist[i, k] + dist[k, j] < dist[i, j]:
                        dist[i, j] = dist[i, k] + dist[k, j]
                        next_node[i, j] = next_node[i, k]

        # Count how often each node is on shortest paths
        for s in range(n):
            for t in range(n):
                if s == t or dist[s, t] == np.inf:
                    continue
                # Trace path from s to t
                current = s
                path_nodes = []
                max_steps = n
                steps = 0
                while current != t and current != -1 and steps < max_steps:
                    current = next_node[current, t]
                    if current != t and current != -1:
                        path_nodes.append(current)
                    steps += 1

                for node_idx in path_nodes:
                    betweenness[node_idx] += 1

        # Normalize
        max_bt = betweenness.max()
        if max_bt > 0:
            betweenness = betweenness / max_bt

        return {nodes[i]: float(betweenness[i]) for i in range(n)}

    def compute_causal_closeness(
        self, adj: np.ndarray, nodes: list[str]
    ) -> dict[str, float]:
        """
        Causal closeness centrality (out-closeness).

        Measures how quickly effects from this node reach all
        downstream nodes. High closeness = effects propagate rapidly.
        """
        n = len(nodes)
        closeness = np.zeros(n)

        for i in range(n):
            # BFS to find reachable nodes and distances
            visited = {i: 0}
            queue = [i]
            while queue:
                current = queue.pop(0)
                for j in range(n):
                    if adj[current, j] > 0 and j not in visited:
                        visited[j] = visited[current] + 1
                        queue.append(j)

            reachable = len(visited) - 1  # Exclude self
            if reachable > 0:
                total_dist = sum(d for node, d in visited.items() if node != i)
                closeness[i] = reachable / total_dist if total_dist > 0 else 0.0

        # Normalize
        max_cl = closeness.max()
        if max_cl > 0:
            closeness = closeness / max_cl

        return {nodes[i]: float(closeness[i]) for i in range(n)}

    def compute_causal_pagerank(
        self, adj: np.ndarray, nodes: list[str]
    ) -> dict[str, float]:
        """
        Causal PageRank.

        Recursive importance measure: a node is important if it
        is causally influenced by other important nodes AND if it
        influences many downstream nodes.

        Modified for DAGs: uses reverse adjacency for authority scores.
        """
        n = len(nodes)
        d = self.config.pagerank_damping

        # Normalize adjacency columns (transition matrix)
        col_sums = adj.sum(axis=0)
        col_sums[col_sums == 0] = 1.0
        M = adj / col_sums

        # Power iteration
        pr = np.ones(n) / n
        for _ in range(self.config.pagerank_max_iter):
            pr_new = (1 - d) / n + d * M @ pr
            if np.linalg.norm(pr_new - pr) < self.config.pagerank_tolerance:
                break
            pr = pr_new

        # Normalize to [0, 1]
        max_pr = pr.max()
        if max_pr > 0:
            pr = pr / max_pr

        return {nodes[i]: float(pr[i]) for i in range(n)}

    def compute_downstream_reach(
        self, adj: np.ndarray, nodes: list[str]
    ) -> dict[str, int]:
        """
        Count how many nodes are downstream (reachable) from each node.

        High downstream reach = broad causal influence.
        """
        n = len(nodes)
        reach = {}

        for i in range(n):
            visited = set()
            queue = [i]
            while queue:
                current = queue.pop(0)
                for j in range(n):
                    if adj[current, j] > 0 and j not in visited and j != i:
                        visited.add(j)
                        queue.append(j)
            reach[nodes[i]] = len(visited)

        return reach

    def compute_upstream_reach(
        self, adj: np.ndarray, nodes: list[str]
    ) -> dict[str, int]:
        """Count how many nodes are upstream (can reach this node)."""
        n = len(nodes)
        adj_t = adj.T  # Transpose for upstream traversal
        reach = {}

        for i in range(n):
            visited = set()
            queue = [i]
            while queue:
                current = queue.pop(0)
                for j in range(n):
                    if adj_t[current, j] > 0 and j not in visited and j != i:
                        visited.add(j)
                        queue.append(j)
            reach[nodes[i]] = len(visited)

        return reach

    def compute_composite_score(
        self,
        betweenness: dict[str, float],
        closeness: dict[str, float],
        pagerank: dict[str, float],
        degrees: dict[str, tuple[int, int]],
        downstream: dict[str, int],
        nodes: list[str],
        n_nodes: int,
    ) -> dict[str, float]:
        """
        Compute composite Causal Influence Score.

        Weighted combination of all centrality metrics,
        normalized to [0, 1].
        """
        cfg = self.config
        scores = {}

        for node in nodes:
            out_d = degrees.get(node, (0, 0))[0]
            out_d_norm = out_d / n_nodes if n_nodes > 0 else 0.0
            ds_norm = downstream.get(node, 0) / n_nodes if n_nodes > 0 else 0.0

            score = (
                cfg.w_betweenness * betweenness.get(node, 0.0)
                + cfg.w_closeness * closeness.get(node, 0.0)
                + cfg.w_pagerank * pagerank.get(node, 0.0)
                + cfg.w_out_degree * out_d_norm
                + cfg.w_downstream_reach * ds_norm
            )
            scores[node] = score

        # Normalize
        max_score = max(scores.values()) if scores else 1.0
        if max_score > 0:
            scores = {k: v / max_score for k, v in scores.items()}

        return scores

    def calculate(self, edges: pd.DataFrame) -> CentralityResult:
        """
        Run full centrality analysis on the DAG.

        Returns CentralityResult with per-node metrics and
        ranked lists of top drivers and hub nodes.
        """
        adj, nodes, idx = self._build_adjacency(edges)
        n = len(nodes)

        degrees = self.compute_out_in_degree(adj, nodes)
        betweenness = self.compute_causal_betweenness(adj, nodes)
        closeness = self.compute_causal_closeness(adj, nodes)
        pagerank = self.compute_causal_pagerank(adj, nodes)
        downstream = self.compute_downstream_reach(adj, nodes)
        upstream = self.compute_upstream_reach(adj, nodes)

        composite = self.compute_composite_score(
            betweenness, closeness, pagerank, degrees, downstream, nodes, n
        )

        # Build per-node results
        hub_threshold = np.percentile(
            list(composite.values()),
            self.config.hub_threshold_percentile
        ) if composite else 0.0

        node_centralities = []
        for node in nodes:
            out_d, in_d = degrees.get(node, (0, 0))
            nc = NodeCentrality(
                node=node,
                causal_betweenness=betweenness.get(node, 0.0),
                causal_closeness=closeness.get(node, 0.0),
                causal_pagerank=pagerank.get(node, 0.0),
                out_degree=out_d,
                in_degree=in_d,
                causal_influence_score=composite.get(node, 0.0),
                downstream_reach=downstream.get(node, 0),
                upstream_reach=upstream.get(node, 0),
                is_root=(in_d == 0 and out_d > 0),
                is_hub=composite.get(node, 0.0) >= hub_threshold,
            )
            node_centralities.append(nc)

        # Sort by composite score
        node_centralities.sort(key=lambda x: x.causal_influence_score, reverse=True)

        result = CentralityResult(
            node_centralities=node_centralities,
            top_drivers=[
                nc.node for nc in node_centralities[:self.config.top_n_drivers]
            ],
            hub_nodes=[nc.node for nc in node_centralities if nc.is_hub],
            root_nodes=[nc.node for nc in node_centralities if nc.is_root],
            n_nodes=n,
            n_edges=int(np.sum(adj > 0)),
        )

        logger.info(
            f"Centrality computed: {n} nodes, "
            f"{len(result.hub_nodes)} hubs, "
            f"{len(result.root_nodes)} roots"
        )
        return result

    def to_dataframe(self, result: CentralityResult) -> pd.DataFrame:
        """Convert centrality results to a DataFrame."""
        records = []
        for nc in result.node_centralities:
            records.append({
                "node": nc.node,
                "causal_influence_score": nc.causal_influence_score,
                "causal_betweenness": nc.causal_betweenness,
                "causal_closeness": nc.causal_closeness,
                "causal_pagerank": nc.causal_pagerank,
                "out_degree": nc.out_degree,
                "in_degree": nc.in_degree,
                "downstream_reach": nc.downstream_reach,
                "upstream_reach": nc.upstream_reach,
                "is_root": nc.is_root,
                "is_hub": nc.is_hub,
            })
        return pd.DataFrame(records)
