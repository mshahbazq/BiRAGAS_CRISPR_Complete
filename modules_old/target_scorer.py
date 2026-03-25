"""
Phase 2: NETWORK CAUSAL IMPORTANCE — Module 2
TargetScorer (INTENT I_01 Module 3)
====================================
Scores and ranks causal driver genes by therapeutic actionability.

Combines causal centrality (from CentralityCalculator) with
druggability features, novelty assessment, and clinical relevance
to produce a prioritized target list for drug discovery.

Scoring criteria:
  1. Causal Centrality Score (from Phase 2 Module 1)
  2. Therapeutic Actionability (druggable protein class)
  3. Novelty Score (prior disease association in literature)
  4. Clinical Relevance (pathway involvement in disease phenotype)
  5. Safety Profile (essential gene penalty, broad expression penalty)

This corresponds to Stage D5 (Driver Prioritization) in the
Discovery module — the final output ranking.

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase2.TargetScorer")


@dataclass
class TargetScore:
    """Composite target score for a single gene."""
    gene: str
    # Component scores (0-1)
    causal_centrality: float = 0.0
    druggability: float = 0.0
    novelty: float = 0.0
    clinical_relevance: float = 0.0
    safety_penalty: float = 0.0
    # Composite
    composite_score: float = 0.0
    rank: int = 0
    # Annotations
    protein_class: str = "unknown"
    known_drugs: list[str] = field(default_factory=list)
    disease_associations: list[str] = field(default_factory=list)
    confidence_gate: str = "below_threshold"  # below_threshold | above_threshold


@dataclass
class TargetScorerConfig:
    """Configuration for target scoring."""
    # Composite weights
    w_causal: float = 0.35
    w_druggability: float = 0.25
    w_novelty: float = 0.15
    w_clinical: float = 0.15
    w_safety: float = 0.10

    # Confidence gate (BiRAGAS 0.65 threshold)
    confidence_threshold: float = 0.65
    top_n_targets: int = 50

    # Druggability categories and scores
    druggable_classes: dict = field(default_factory=lambda: {
        "kinase": 0.95,
        "gpcr": 0.90,
        "ion_channel": 0.85,
        "nuclear_receptor": 0.85,
        "protease": 0.80,
        "phosphatase": 0.75,
        "enzyme": 0.70,
        "transporter": 0.65,
        "receptor": 0.60,
        "transcription_factor": 0.40,
        "structural": 0.20,
        "unknown": 0.10,
    })

    # Essential gene penalty
    essential_gene_penalty: float = 0.3
    broad_expression_penalty: float = 0.2


class TargetScorer:
    """
    Scores and ranks causal driver genes for therapeutic targeting.

    The Triage Agent applies the ≥0.65 confidence gate and ranks
    surviving causal driver nodes by:
      1. Causal centrality (downstream impact in DAG)
      2. Therapeutic actionability (druggable protein class)
      3. Novelty (new vs. known disease association)

    Output: Ranked driver gene list with full causal DAG context.
    """

    def __init__(self, config: Optional[TargetScorerConfig] = None):
        self.config = config or TargetScorerConfig()

    def score_druggability(
        self,
        gene: str,
        protein_classes: dict[str, str],
    ) -> tuple[float, str]:
        """
        Score druggability based on protein class.

        Kinases, GPCRs, and ion channels are most druggable.
        Transcription factors and structural proteins are difficult.
        """
        pclass = protein_classes.get(gene, "unknown").lower()
        score = self.config.druggable_classes.get(pclass, 0.10)
        return score, pclass

    def score_novelty(
        self,
        gene: str,
        known_disease_genes: set[str],
        literature_counts: Optional[dict[str, int]] = None,
    ) -> tuple[float, list[str]]:
        """
        Score novelty of the gene as a disease target.

        Novel targets (not previously associated) score higher
        because they represent new IP opportunities.

        Known targets still score moderately (validation value).
        """
        is_known = gene in known_disease_genes
        pub_count = 0
        if literature_counts:
            pub_count = literature_counts.get(gene, 0)

        if not is_known and pub_count == 0:
            novelty = 1.0  # Completely novel
            associations = []
        elif not is_known and pub_count < 5:
            novelty = 0.8  # Minimally studied
            associations = [f"{pub_count} publications"]
        elif is_known and pub_count < 20:
            novelty = 0.5  # Known but under-explored
            associations = [f"known_disease_gene", f"{pub_count} publications"]
        else:
            novelty = 0.3  # Well-known — validation value
            associations = [f"well_studied", f"{pub_count} publications"]

        return novelty, associations

    def score_clinical_relevance(
        self,
        gene: str,
        pathway_involvement: dict[str, list[str]],
        disease_pathways: set[str],
    ) -> float:
        """
        Score clinical relevance based on pathway involvement.

        Genes involved in disease-relevant pathways score higher.
        """
        gene_pathways = set(pathway_involvement.get(gene, []))
        if not gene_pathways or not disease_pathways:
            return 0.0

        overlap = gene_pathways & disease_pathways
        relevance = len(overlap) / len(disease_pathways) if disease_pathways else 0.0
        return min(relevance * 2, 1.0)  # Scale up, cap at 1.0

    def compute_safety_penalty(
        self,
        gene: str,
        essential_genes: set[str],
        tissue_expression: Optional[dict[str, float]] = None,
        n_tissues_threshold: int = 10,
    ) -> float:
        """
        Compute safety penalty for targeting this gene.

        Penalizes:
          - Essential genes (cell viability required)
          - Broadly expressed genes (off-target risk)
        """
        penalty = 0.0

        if gene in essential_genes:
            penalty += self.config.essential_gene_penalty

        if tissue_expression is not None:
            n_expressed = sum(1 for v in tissue_expression.values() if v > 1.0)
            if n_expressed > n_tissues_threshold:
                penalty += self.config.broad_expression_penalty

        return min(penalty, 1.0)

    def score_targets(
        self,
        centrality_df: pd.DataFrame,
        protein_classes: Optional[dict[str, str]] = None,
        known_disease_genes: Optional[set[str]] = None,
        literature_counts: Optional[dict[str, int]] = None,
        pathway_involvement: Optional[dict[str, list[str]]] = None,
        disease_pathways: Optional[set[str]] = None,
        essential_genes: Optional[set[str]] = None,
        tissue_expression: Optional[dict[str, dict[str, float]]] = None,
    ) -> list[TargetScore]:
        """
        Score all genes from centrality analysis.

        Applies the BiRAGAS ≥0.65 confidence gate and produces
        a ranked target list.
        """
        protein_classes = protein_classes or {}
        known_disease_genes = known_disease_genes or set()
        pathway_involvement = pathway_involvement or {}
        disease_pathways = disease_pathways or set()
        essential_genes = essential_genes or set()

        scores = []
        for _, row in centrality_df.iterrows():
            gene = row["node"]
            causal = row.get("causal_influence_score", 0.0)

            drug_score, pclass = self.score_druggability(gene, protein_classes)
            novelty, associations = self.score_novelty(
                gene, known_disease_genes, literature_counts
            )
            clinical = self.score_clinical_relevance(
                gene, pathway_involvement, disease_pathways
            )
            safety = self.compute_safety_penalty(
                gene, essential_genes,
                tissue_expression.get(gene) if tissue_expression else None,
            )

            # Composite score
            cfg = self.config
            composite = (
                cfg.w_causal * causal
                + cfg.w_druggability * drug_score
                + cfg.w_novelty * novelty
                + cfg.w_clinical * clinical
                - cfg.w_safety * safety
            )
            composite = max(composite, 0.0)

            gate = (
                "above_threshold"
                if composite >= self.config.confidence_threshold
                else "below_threshold"
            )

            ts = TargetScore(
                gene=gene,
                causal_centrality=causal,
                druggability=drug_score,
                novelty=novelty,
                clinical_relevance=clinical,
                safety_penalty=safety,
                composite_score=composite,
                protein_class=pclass,
                disease_associations=associations,
                confidence_gate=gate,
            )
            scores.append(ts)

        # Sort and rank
        scores.sort(key=lambda x: x.composite_score, reverse=True)
        for i, ts in enumerate(scores):
            ts.rank = i + 1

        # Cap to top N
        if len(scores) > self.config.top_n_targets:
            scores = scores[:self.config.top_n_targets]

        n_above = sum(1 for s in scores if s.confidence_gate == "above_threshold")
        logger.info(
            f"Target scoring: {len(scores)} scored, "
            f"{n_above} above confidence gate (≥{self.config.confidence_threshold})"
        )
        return scores

    def to_dataframe(self, scores: list[TargetScore]) -> pd.DataFrame:
        """Convert target scores to DataFrame."""
        records = []
        for ts in scores:
            records.append({
                "rank": ts.rank,
                "gene": ts.gene,
                "composite_score": ts.composite_score,
                "causal_centrality": ts.causal_centrality,
                "druggability": ts.druggability,
                "novelty": ts.novelty,
                "clinical_relevance": ts.clinical_relevance,
                "safety_penalty": ts.safety_penalty,
                "protein_class": ts.protein_class,
                "confidence_gate": ts.confidence_gate,
            })
        return pd.DataFrame(records)
