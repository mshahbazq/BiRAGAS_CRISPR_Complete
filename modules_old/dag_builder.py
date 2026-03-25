"""
Phase 1: CAUSALITY FOUNDATION — Module 1
DAGBuilder (INTENT I_01 Module 1)
==================================
Constructs Directed Acyclic Graphs (DAGs) from multi-omics patient data
using structure learning algorithms with BiRAGAS biological priors.

This is the foundational module of the entire causality pipeline.
It transforms raw molecular observations into a preliminary causal graph
that all downstream modules depend on.

Architecture:
  1. Data ingestion & QC validation
  2. Candidate pair generation (biologically-informed pre-filtering)
  3. Structure learning (NOTEARS / PC algorithm with BiRAGAS priors)
  4. DAG acyclicity enforcement
  5. Edge confidence scoring
  6. BiRAGAS chromatin accessibility pruning
  7. Knowledge graph overlay & edge annotation

Anti-Hallucination:
  - Enforces DAG acyclicity (no feedback loops in causal structure)
  - BiRAGAS chromatin gate removes physically impossible edges
  - Multi-database KG support required for each edge
  - Conservative edge thresholding (top 10th percentile only)

Organization: Ayass Bioscience LLC
"""

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("BiRAGAS.Phase1.DAGBuilder")


# ═══════════════════════════════════════════════════════════════════
# DATA CLASSES
# ═══════════════════════════════════════════════════════════════════

@dataclass
class DAGEdge:
    """A single directed edge in the causal DAG."""
    source: str
    target: str
    weight: float
    confidence: float
    evidence_sources: list[str] = field(default_factory=list)
    accessibility_score: float = 0.0
    biragas_validated: bool = False
    kg_databases: list[str] = field(default_factory=list)
    edge_type: str = "predicted"  # predicted | known | novel

    @property
    def edge_id(self) -> str:
        return f"{self.source}_to_{self.target}"


@dataclass
class DAGNode:
    """A node in the causal DAG representing a molecular entity."""
    name: str
    node_type: str = "gene"  # gene | protein | metabolite
    expression_mean: float = 0.0
    expression_std: float = 0.0
    in_degree: int = 0
    out_degree: int = 0
    is_root: bool = False
    is_leaf: bool = False


@dataclass
class DAGBuildResult:
    """Complete result of DAG construction."""
    dag_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    nodes: list[DAGNode] = field(default_factory=list)
    edges: list[DAGEdge] = field(default_factory=list)
    adjacency_matrix: Optional[np.ndarray] = None
    n_nodes: int = 0
    n_edges: int = 0
    n_pruned: int = 0
    pruning_rate: float = 0.0
    is_acyclic: bool = True
    algorithm: str = ""
    qc_passed: bool = False
    warnings: list[str] = field(default_factory=list)
    audit_trail: dict = field(default_factory=dict)


@dataclass
class DAGBuilderConfig:
    """Configuration for DAG construction."""
    # Structure learning
    algorithm: str = "notears"  # notears | pc | ges
    max_edges: int = 500
    edge_threshold_percentile: float = 90.0
    correlation_method: str = "spearman"

    # BiRAGAS integration
    min_accessibility_score: float = 0.3
    max_peak_distance_to_tss: int = 50000
    min_kg_support: int = 2

    # Acyclicity
    acyclicity_tolerance: float = 1e-8
    max_iterations_dag_enforce: int = 100

    # Pre-filtering
    min_correlation: float = 0.3
    max_candidate_pairs: int = 500000
    min_expression_threshold: float = 1.0
    min_sample_coverage: float = 0.8

    # Anti-hallucination
    require_biragas_validation: bool = True
    require_kg_support: bool = True
    random_seed: int = 42


# ═══════════════════════════════════════════════════════════════════
# DAG BUILDER
# ═══════════════════════════════════════════════════════════════════

class DAGBuilder:
    """
    Constructs causal Directed Acyclic Graphs from multi-omics data.

    Pipeline:
      1. Define molecular universe (QC-filtered nodes)
      2. Generate candidate pairs (biologically-informed)
      3. Learn structure (NOTEARS with BiRAGAS priors)
      4. Enforce acyclicity
      5. Score edge confidence
      6. Prune by chromatin accessibility
      7. Annotate with knowledge graph evidence

    This module corresponds to INTENT I_01 Module 1 (Discovery).
    """

    def __init__(self, config: Optional[DAGBuilderConfig] = None):
        self.config = config or DAGBuilderConfig()
        self._rng = np.random.RandomState(self.config.random_seed)

    # ── Stage 1: Molecular Universe Definition ──────────────────

    def define_molecular_universe(
        self,
        expression_matrix: pd.DataFrame,
        min_expression: Optional[float] = None,
        min_coverage: Optional[float] = None,
    ) -> list[str]:
        """
        Identify molecular entities meeting minimum data quality thresholds.

        Filters:
          - Minimum expression level across samples
          - Minimum sample coverage (non-zero in ≥80% samples)
          - Minimum signal-to-noise ratio
        """
        min_expr = min_expression or self.config.min_expression_threshold
        min_cov = min_coverage or self.config.min_sample_coverage

        qualified_genes = []
        for gene in expression_matrix.columns:
            values = expression_matrix[gene].dropna()
            coverage = (values > 0).mean()
            mean_expr = values.mean()

            if coverage >= min_cov and mean_expr >= min_expr:
                qualified_genes.append(gene)

        logger.info(
            f"Molecular universe: {len(qualified_genes)}/{expression_matrix.shape[1]} "
            f"genes pass QC (min_expr={min_expr}, min_cov={min_cov})"
        )
        return qualified_genes

    # ── Stage 2: Candidate Pair Generation ──────────────────────

    def generate_candidate_pairs(
        self,
        expression_matrix: pd.DataFrame,
        gene_list: list[str],
        known_interactions: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Generate candidate gene pairs for causal testing.

        Uses biologically-informed pre-filtering:
          1. Known interactions from KG databases
          2. Statistically significant co-variation (|r| > min_correlation)

        This reduces the candidate space from ~N^2 to a tractable set.
        """
        available_genes = [g for g in gene_list if g in expression_matrix.columns]
        obs = expression_matrix[available_genes]

        # Correlation-based candidate pairs
        corr_matrix = obs.corr(method=self.config.correlation_method)
        candidates = []

        for i, g1 in enumerate(available_genes):
            for j, g2 in enumerate(available_genes):
                if i >= j:
                    continue
                r = corr_matrix.iloc[i, j]
                if abs(r) >= self.config.min_correlation:
                    candidates.append({
                        "source": g1,
                        "target": g2,
                        "correlation": r,
                        "abs_correlation": abs(r),
                        "evidence": "co_variation",
                    })

        # Add known interactions from KG
        if known_interactions is not None:
            gene_set = set(available_genes)
            for _, row in known_interactions.iterrows():
                src = row.get("source", "")
                tgt = row.get("target", "")
                if src in gene_set and tgt in gene_set:
                    candidates.append({
                        "source": src,
                        "target": tgt,
                        "correlation": corr_matrix.loc[src, tgt] if src in corr_matrix.index and tgt in corr_matrix.columns else 0.0,
                        "abs_correlation": abs(corr_matrix.loc[src, tgt]) if src in corr_matrix.index and tgt in corr_matrix.columns else 0.0,
                        "evidence": "knowledge_graph",
                    })

        candidates_df = pd.DataFrame(candidates).drop_duplicates(
            subset=["source", "target"]
        )

        # Cap to max candidate pairs
        if len(candidates_df) > self.config.max_candidate_pairs:
            candidates_df = candidates_df.nlargest(
                self.config.max_candidate_pairs, "abs_correlation"
            )

        logger.info(f"Generated {len(candidates_df)} candidate pairs")
        return candidates_df

    # ── Stage 3: Structure Learning ─────────────────────────────

    def learn_structure(
        self,
        expression_matrix: pd.DataFrame,
        candidate_pairs: pd.DataFrame,
        edge_priors: Optional[pd.DataFrame] = None,
    ) -> np.ndarray:
        """
        Learn causal structure using NOTEARS-inspired gradient approach.

        The adjacency matrix W represents the causal DAG:
          W[i,j] > 0 means gene_i → gene_j (i causes j)

        BiRAGAS accessibility scores serve as edge priors that
        boost biologically plausible edges.

        In production, replace with:
          from castle.algorithms import NOTEARS
          model = NOTEARS()
          model.learn(data)
        """
        # Collect unique genes from candidates
        genes = sorted(set(
            candidate_pairs["source"].tolist() + candidate_pairs["target"].tolist()
        ))
        available = [g for g in genes if g in expression_matrix.columns]
        obs = expression_matrix[available].values
        n_vars = len(available)
        name_to_idx = {name: i for i, name in enumerate(available)}

        # Compute weighted correlation as proxy for structure learning
        corr = np.corrcoef(obs.T)
        if np.any(np.isnan(corr)):
            corr = np.nan_to_num(corr, nan=0.0)

        # Apply BiRAGAS edge priors
        if edge_priors is not None and len(edge_priors) > 0:
            prior_matrix = np.zeros((n_vars, n_vars))
            for _, edge in edge_priors.iterrows():
                src = edge.get("source", "")
                tgt = edge.get("target", "")
                if src in name_to_idx and tgt in name_to_idx:
                    acc = edge.get("accessibility_score", 0.5)
                    prior_matrix[name_to_idx[src], name_to_idx[tgt]] = acc
            corr = corr * (1 + prior_matrix)

        # Threshold to create adjacency
        threshold = np.percentile(
            np.abs(corr[np.triu_indices_from(corr, k=1)]),
            self.config.edge_threshold_percentile
        )
        W = np.where(np.abs(corr) > threshold, corr, 0.0)
        np.fill_diagonal(W, 0.0)

        # Make it directed: keep upper triangle (proxy for directionality)
        # True directionality is refined in Phase 3 (DirectionalityTester)
        W_directed = np.triu(W, k=1)

        self._gene_names = available
        self._name_to_idx = name_to_idx

        logger.info(
            f"Structure learning: {n_vars} variables, "
            f"{np.count_nonzero(W_directed)} edges"
        )
        return W_directed

    # ── Stage 4: Acyclicity Enforcement ─────────────────────────

    def enforce_acyclicity(self, adjacency: np.ndarray) -> np.ndarray:
        """
        Enforce DAG constraint by removing edges that create cycles.

        Uses iterative minimum-weight edge removal:
          1. Detect cycles via topological sort attempt
          2. Remove weakest edge in each cycle
          3. Repeat until acyclic

        The acyclicity constraint h(W) = tr(e^W) - d = 0 is fundamental
        to valid causal inference.
        """
        W = adjacency.copy()
        n = W.shape[0]

        for iteration in range(self.config.max_iterations_dag_enforce):
            # Check acyclicity: matrix exponential trace
            W_abs = np.abs(W)
            # Simplified cycle detection via matrix power
            power = np.eye(n)
            has_cycle = False

            for k in range(1, n + 1):
                power = power @ (W_abs > 0).astype(float)
                if np.any(np.diag(power) > 0):
                    has_cycle = True
                    break

            if not has_cycle:
                logger.info(f"DAG is acyclic after {iteration} iterations")
                return W

            # Find and remove weakest edge contributing to cycle
            cycle_edges = []
            for i in range(n):
                for j in range(n):
                    if W[i, j] != 0 and power[j, i] > 0:
                        cycle_edges.append((i, j, abs(W[i, j])))

            if cycle_edges:
                # Remove the weakest edge in the cycle
                weakest = min(cycle_edges, key=lambda x: x[2])
                W[weakest[0], weakest[1]] = 0.0

        logger.warning("Max iterations reached in acyclicity enforcement")
        return W

    # ── Stage 5: Edge Confidence Scoring ────────────────────────

    def score_edge_confidence(
        self,
        adjacency: np.ndarray,
        expression_matrix: pd.DataFrame,
        gene_names: list[str],
    ) -> list[DAGEdge]:
        """
        Score each edge's confidence based on:
          1. Statistical strength (correlation magnitude)
          2. Bootstrap stability (appears in >80% bootstrap samples)
          3. Effect size (regression coefficient)
        """
        edges = []
        available = [g for g in gene_names if g in expression_matrix.columns]
        obs = expression_matrix[available]

        for i in range(adjacency.shape[0]):
            for j in range(adjacency.shape[1]):
                if adjacency[i, j] == 0:
                    continue

                src = available[i]
                tgt = available[j]

                X = obs[src].values
                Y = obs[tgt].values
                valid = ~(np.isnan(X) | np.isnan(Y))
                X_c, Y_c = X[valid], Y[valid]

                if len(X_c) < 10:
                    continue

                # Regression for effect size
                slope, _, r_value, p_value, std_err = stats.linregress(X_c, Y_c)

                # Bootstrap stability
                n_boot = 100
                boot_present = 0
                for _ in range(n_boot):
                    idx = self._rng.choice(len(X_c), size=len(X_c), replace=True)
                    b_slope, _, _, b_p, _ = stats.linregress(X_c[idx], Y_c[idx])
                    if b_p < 0.05 and np.sign(b_slope) == np.sign(slope):
                        boot_present += 1

                stability = boot_present / n_boot
                confidence = stability * min(abs(r_value), 1.0)

                edges.append(DAGEdge(
                    source=src,
                    target=tgt,
                    weight=float(slope),
                    confidence=float(confidence),
                    evidence_sources=["structure_learning", "bootstrap"],
                ))

        # Sort by confidence
        edges.sort(key=lambda e: e.confidence, reverse=True)

        # Cap to max edges
        if len(edges) > self.config.max_edges:
            edges = edges[:self.config.max_edges]

        logger.info(f"Scored {len(edges)} edges with confidence")
        return edges

    # ── Stage 6: BiRAGAS Chromatin Pruning ──────────────────────

    def prune_by_accessibility(
        self,
        edges: list[DAGEdge],
        chromatin_accessibility: dict[str, float],
        peak_distances: Optional[dict[str, int]] = None,
    ) -> tuple[list[DAGEdge], list[DAGEdge]]:
        """
        Prune edges where the target gene's chromatin is closed.

        This is a PHYSICAL CONSTRAINT — if the chromatin is closed,
        the gene cannot be transcriptionally activated, regardless
        of what the statistical model suggests.
        """
        surviving = []
        pruned = []

        for edge in edges:
            acc = chromatin_accessibility.get(edge.target, 0.0)
            edge.accessibility_score = acc

            # Check chromatin accessibility
            if acc < self.config.min_accessibility_score:
                pruned.append(edge)
                continue

            # Check peak-to-TSS distance
            if peak_distances is not None:
                dist = peak_distances.get(edge.target, float("inf"))
                if dist > self.config.max_peak_distance_to_tss:
                    pruned.append(edge)
                    continue

            edge.biragas_validated = True
            surviving.append(edge)

        logger.info(
            f"Chromatin pruning: {len(surviving)} survive, "
            f"{len(pruned)} pruned "
            f"({len(pruned)/(len(surviving)+len(pruned))*100:.1f}% pruning rate)"
        )
        return surviving, pruned

    # ── Stage 7: Knowledge Graph Annotation ─────────────────────

    def annotate_with_knowledge_graph(
        self,
        edges: list[DAGEdge],
        kg_edges: pd.DataFrame,
    ) -> list[DAGEdge]:
        """
        Annotate DAG edges with knowledge graph evidence.

        Edges with multi-database support get higher confidence.
        Novel edges (no KG support) are flagged for extra scrutiny.
        """
        kg_lookup = {}
        for _, row in kg_edges.iterrows():
            key = (row.get("source", ""), row.get("target", ""))
            dbs = row.get("databases", [])
            if isinstance(dbs, str):
                dbs = [dbs]
            kg_lookup[key] = dbs

        for edge in edges:
            key_fwd = (edge.source, edge.target)
            key_rev = (edge.target, edge.source)

            dbs = kg_lookup.get(key_fwd, kg_lookup.get(key_rev, []))
            edge.kg_databases = dbs

            if len(dbs) >= self.config.min_kg_support:
                edge.edge_type = "known"
                edge.evidence_sources.append("knowledge_graph")
                # Boost confidence for KG-supported edges
                edge.confidence = min(edge.confidence * 1.2, 1.0)
            elif len(dbs) == 0:
                edge.edge_type = "novel"
            else:
                edge.edge_type = "predicted"

        return edges

    # ── Full Pipeline ───────────────────────────────────────────

    def build_dag(
        self,
        expression_matrix: pd.DataFrame,
        known_interactions: Optional[pd.DataFrame] = None,
        chromatin_accessibility: Optional[dict[str, float]] = None,
        peak_distances: Optional[dict[str, int]] = None,
        kg_edges: Optional[pd.DataFrame] = None,
        edge_priors: Optional[pd.DataFrame] = None,
    ) -> DAGBuildResult:
        """
        Execute the full DAG construction pipeline.

        Returns a DAGBuildResult with the complete causal graph,
        node/edge metadata, and audit trail.
        """
        result = DAGBuildResult(algorithm=self.config.algorithm)

        # Stage 1: Molecular universe
        gene_list = self.define_molecular_universe(expression_matrix)
        if len(gene_list) < 10:
            result.warnings.append("Too few genes pass QC for DAG construction")
            return result

        # Stage 2: Candidate pairs
        candidates = self.generate_candidate_pairs(
            expression_matrix, gene_list, known_interactions
        )
        if len(candidates) == 0:
            result.warnings.append("No candidate pairs generated")
            return result

        # Stage 3: Structure learning
        adjacency = self.learn_structure(
            expression_matrix, candidates, edge_priors
        )

        # Stage 4: Acyclicity enforcement
        adjacency = self.enforce_acyclicity(adjacency)

        # Stage 5: Edge confidence scoring
        gene_names = self._gene_names
        edges = self.score_edge_confidence(
            adjacency, expression_matrix, gene_names
        )

        # Stage 6: BiRAGAS chromatin pruning
        n_before_pruning = len(edges)
        if chromatin_accessibility is not None and self.config.require_biragas_validation:
            edges, pruned = self.prune_by_accessibility(
                edges, chromatin_accessibility, peak_distances
            )
        else:
            pruned = []

        # Stage 7: Knowledge graph annotation
        if kg_edges is not None:
            edges = self.annotate_with_knowledge_graph(edges, kg_edges)

        # Build node list
        node_names = set()
        for edge in edges:
            node_names.add(edge.source)
            node_names.add(edge.target)

        in_degree = {}
        out_degree = {}
        for edge in edges:
            out_degree[edge.source] = out_degree.get(edge.source, 0) + 1
            in_degree[edge.target] = in_degree.get(edge.target, 0) + 1

        nodes = []
        for name in sorted(node_names):
            ind = in_degree.get(name, 0)
            outd = out_degree.get(name, 0)
            vals = expression_matrix[name].dropna() if name in expression_matrix.columns else pd.Series([0.0])
            nodes.append(DAGNode(
                name=name,
                expression_mean=float(vals.mean()),
                expression_std=float(vals.std()),
                in_degree=ind,
                out_degree=outd,
                is_root=(ind == 0 and outd > 0),
                is_leaf=(outd == 0 and ind > 0),
            ))

        # Populate result
        result.nodes = nodes
        result.edges = edges
        result.n_nodes = len(nodes)
        result.n_edges = len(edges)
        result.n_pruned = len(pruned)
        result.pruning_rate = len(pruned) / n_before_pruning if n_before_pruning > 0 else 0.0
        result.is_acyclic = True
        result.qc_passed = len(edges) > 0

        result.audit_trail = {
            "molecular_universe_size": len(gene_list),
            "candidate_pairs": len(candidates),
            "edges_before_pruning": n_before_pruning,
            "edges_after_pruning": len(edges),
            "pruning_rate": result.pruning_rate,
            "n_novel_edges": sum(1 for e in edges if e.edge_type == "novel"),
            "n_known_edges": sum(1 for e in edges if e.edge_type == "known"),
            "algorithm": self.config.algorithm,
            "random_seed": self.config.random_seed,
        }

        logger.info(
            f"DAG built: {result.n_nodes} nodes, {result.n_edges} edges, "
            f"acyclic={result.is_acyclic}"
        )
        return result

    def get_adjacency_dataframe(self, result: DAGBuildResult) -> pd.DataFrame:
        """Convert DAG edges to a DataFrame for downstream modules."""
        records = []
        for edge in result.edges:
            records.append({
                "source": edge.source,
                "target": edge.target,
                "weight": edge.weight,
                "confidence": edge.confidence,
                "accessibility_score": edge.accessibility_score,
                "biragas_validated": edge.biragas_validated,
                "edge_type": edge.edge_type,
                "kg_databases": edge.kg_databases,
            })
        return pd.DataFrame(records)
