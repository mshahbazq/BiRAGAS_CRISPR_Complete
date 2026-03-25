"""
Phase 5: PHARMA INTERVENTION — Module 2
DruggabilityScorer (INTENT I_03 Module 2)
==========================================
Assesses the druggability of causal driver genes.

Evaluates whether a causally validated target can be
pharmacologically modulated using existing or feasible
drug modalities.

Assessment criteria:
  1. Protein class (kinase, GPCR, ion channel, etc.)
  2. Structural tractability (binding pocket availability)
  3. Existing drugs/compounds (repurposing opportunities)
  4. Modality feasibility (small molecule, antibody, RNA, etc.)
  5. Selectivity potential (off-target risk)

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("BiRAGAS.Phase5.DruggabilityScorer")


@dataclass
class DruggabilityAssessment:
    """Complete druggability assessment for one gene."""
    gene: str
    # Component scores (0-1)
    protein_class_score: float = 0.0
    structural_score: float = 0.0
    existing_compounds_score: float = 0.0
    modality_score: float = 0.0
    selectivity_score: float = 0.0
    # Composite
    composite_druggability: float = 0.0
    # Annotations
    protein_class: str = "unknown"
    protein_family: str = "unknown"
    recommended_modality: str = "unknown"
    existing_drugs: list[str] = field(default_factory=list)
    clinical_trials: list[str] = field(default_factory=list)
    # Decision
    druggability_tier: str = "undruggable"  # highly_druggable | druggable | challenging | undruggable


@dataclass
class DruggabilityConfig:
    """Configuration for druggability scoring."""
    # Protein class scores
    protein_class_scores: dict = field(default_factory=lambda: {
        "kinase": 0.95, "gpcr": 0.92, "ion_channel": 0.88,
        "nuclear_receptor": 0.85, "protease": 0.82, "phosphatase": 0.78,
        "enzyme": 0.72, "transporter": 0.68, "receptor": 0.65,
        "ligand": 0.60, "epigenetic": 0.55, "transcription_factor": 0.35,
        "scaffold": 0.25, "structural": 0.15, "unknown": 0.10,
    })

    # Modality recommendations by protein class
    modality_map: dict = field(default_factory=lambda: {
        "kinase": "small_molecule",
        "gpcr": "small_molecule",
        "ion_channel": "small_molecule",
        "nuclear_receptor": "small_molecule",
        "protease": "small_molecule",
        "enzyme": "small_molecule",
        "receptor": "antibody",
        "transporter": "small_molecule",
        "transcription_factor": "protein_degrader",
        "scaffold": "protein_degrader",
        "structural": "antisense_oligonucleotide",
        "unknown": "screening_required",
    })

    # Tier thresholds
    highly_druggable_threshold: float = 0.75
    druggable_threshold: float = 0.50
    challenging_threshold: float = 0.25


class DruggabilityScorer:
    """
    Assesses druggability of causal driver genes.

    Evaluates each target across multiple pharmacological
    dimensions to determine feasibility of drug development.
    """

    def __init__(self, config: Optional[DruggabilityConfig] = None):
        self.config = config or DruggabilityConfig()

    def score_protein_class(self, gene: str, protein_classes: dict[str, str]) -> tuple[float, str]:
        """Score based on protein class."""
        pclass = protein_classes.get(gene, "unknown").lower()
        score = self.config.protein_class_scores.get(pclass, 0.10)
        return score, pclass

    def score_structural_tractability(
        self,
        gene: str,
        structural_data: Optional[dict[str, dict]] = None,
    ) -> float:
        """
        Score structural tractability (binding pocket availability).

        Uses PDB structure coverage and predicted druggable pockets.
        """
        if structural_data is None:
            return 0.5  # Default moderate

        info = structural_data.get(gene, {})
        has_structure = info.get("pdb_structures", 0) > 0
        has_pocket = info.get("druggable_pockets", 0) > 0
        resolution = info.get("best_resolution", 5.0)

        score = 0.0
        if has_structure:
            score += 0.4
        if has_pocket:
            score += 0.4
        if resolution < 2.5:
            score += 0.2

        return min(score, 1.0)

    def score_existing_compounds(
        self,
        gene: str,
        drug_database: Optional[dict[str, list[str]]] = None,
        clinical_trials_db: Optional[dict[str, list[str]]] = None,
    ) -> tuple[float, list[str], list[str]]:
        """
        Score based on existing drugs and clinical trials.

        Existing compounds = repurposing opportunity = faster development.
        """
        drugs = drug_database.get(gene, []) if drug_database else []
        trials = clinical_trials_db.get(gene, []) if clinical_trials_db else []

        score = 0.0
        if len(drugs) > 0:
            score += 0.5 + min(len(drugs) * 0.1, 0.3)
        if len(trials) > 0:
            score += 0.2

        return min(score, 1.0), drugs, trials

    def score_modality_feasibility(
        self, protein_class: str
    ) -> tuple[float, str]:
        """Score feasibility of drug modality."""
        modality = self.config.modality_map.get(protein_class, "screening_required")

        modality_scores = {
            "small_molecule": 0.95,
            "antibody": 0.80,
            "protein_degrader": 0.60,
            "antisense_oligonucleotide": 0.55,
            "gene_therapy": 0.40,
            "screening_required": 0.20,
        }

        score = modality_scores.get(modality, 0.20)
        return score, modality

    def score_selectivity(
        self,
        gene: str,
        protein_family_sizes: Optional[dict[str, int]] = None,
    ) -> float:
        """
        Score selectivity potential.

        Small protein families = easier to achieve selectivity.
        Large families (e.g., kinases with 500+ members) = harder.
        """
        if protein_family_sizes is None:
            return 0.5

        family_size = protein_family_sizes.get(gene, 1)
        if family_size <= 5:
            return 0.90
        elif family_size <= 20:
            return 0.70
        elif family_size <= 50:
            return 0.50
        elif family_size <= 100:
            return 0.30
        else:
            return 0.15

    def assess(
        self,
        genes: list[str],
        protein_classes: Optional[dict[str, str]] = None,
        structural_data: Optional[dict[str, dict]] = None,
        drug_database: Optional[dict[str, list[str]]] = None,
        clinical_trials_db: Optional[dict[str, list[str]]] = None,
        protein_family_sizes: Optional[dict[str, int]] = None,
    ) -> list[DruggabilityAssessment]:
        """
        Assess druggability for a list of genes.
        """
        protein_classes = protein_classes or {}
        results = []

        for gene in genes:
            pc_score, pclass = self.score_protein_class(gene, protein_classes)
            struct_score = self.score_structural_tractability(gene, structural_data)
            compound_score, drugs, trials = self.score_existing_compounds(
                gene, drug_database, clinical_trials_db
            )
            modality_score, modality = self.score_modality_feasibility(pclass)
            select_score = self.score_selectivity(gene, protein_family_sizes)

            composite = (
                0.30 * pc_score
                + 0.20 * struct_score
                + 0.20 * compound_score
                + 0.15 * modality_score
                + 0.15 * select_score
            )

            cfg = self.config
            if composite >= cfg.highly_druggable_threshold:
                tier = "highly_druggable"
            elif composite >= cfg.druggable_threshold:
                tier = "druggable"
            elif composite >= cfg.challenging_threshold:
                tier = "challenging"
            else:
                tier = "undruggable"

            results.append(DruggabilityAssessment(
                gene=gene,
                protein_class_score=pc_score,
                structural_score=struct_score,
                existing_compounds_score=compound_score,
                modality_score=modality_score,
                selectivity_score=select_score,
                composite_druggability=composite,
                protein_class=pclass,
                recommended_modality=modality,
                existing_drugs=drugs,
                clinical_trials=trials,
                druggability_tier=tier,
            ))

        logger.info(
            f"Druggability assessment: {len(results)} genes, "
            f"{sum(1 for r in results if r.druggability_tier in ('highly_druggable', 'druggable'))} druggable"
        )
        return results
