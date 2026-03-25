"""
Phase 6: COMPARATIVE EVOLUTION — Module 1
CohortStratifier (INTENT I_04 Module 1)
=========================================
Stratifies patient cohorts by molecular causal architecture.

Implements three modes:
  Mode A — Defined Subgroup Comparison (user-specified groups)
  Mode B — Unsupervised Molecular Subgroup Discovery (clustering)
  Mode C — Longitudinal Architecture Comparison (temporal)

This module produces patient subgroups with molecularly distinct
causal architectures — the foundation for precision medicine.

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

logger = logging.getLogger("BiRAGAS.Phase6.CohortStratifier")


@dataclass
class Subgroup:
    """A patient subgroup with its molecular profile."""
    subgroup_id: str
    patient_ids: list[str] = field(default_factory=list)
    n_patients: int = 0
    defining_features: dict[str, float] = field(default_factory=dict)
    mean_expression: dict[str, float] = field(default_factory=dict)
    differential_genes: list[str] = field(default_factory=list)


@dataclass
class StratificationResult:
    """Complete stratification result."""
    mode: str  # defined | unsupervised | longitudinal
    subgroups: list[Subgroup] = field(default_factory=list)
    n_subgroups: int = 0
    separation_quality: float = 0.0  # Silhouette score
    differential_drivers: list[dict] = field(default_factory=list)
    patient_assignments: dict[str, str] = field(default_factory=dict)


@dataclass
class StratifierConfig:
    """Configuration for cohort stratification."""
    # Clustering
    max_clusters: int = 10
    min_cluster_size: int = 10
    linkage_method: str = "ward"
    distance_metric: str = "euclidean"
    # Differential analysis
    diff_pvalue_threshold: float = 0.01
    diff_fold_change_min: float = 1.5
    random_seed: int = 42


class CohortStratifier:
    """
    Stratifies patient cohorts by causal molecular architecture.

    Identifies molecularly distinct patient subgroups that may
    require different therapeutic strategies.
    """

    def __init__(self, config: Optional[StratifierConfig] = None):
        self.config = config or StratifierConfig()

    def stratify_defined(
        self,
        expression_data: pd.DataFrame,
        group_labels: pd.Series,
        gene_list: Optional[list[str]] = None,
    ) -> StratificationResult:
        """
        Mode A: Compare pre-defined patient subgroups.

        User specifies group labels (e.g., responder vs non-responder).
        """
        result = StratificationResult(mode="defined")
        groups = group_labels.unique()
        genes = gene_list or list(expression_data.columns)
        genes = [g for g in genes if g in expression_data.columns]

        subgroups = []
        for group in sorted(groups):
            mask = group_labels == group
            patient_ids = list(expression_data.index[mask].astype(str))
            sub_data = expression_data.loc[mask, genes]

            sg = Subgroup(
                subgroup_id=str(group),
                patient_ids=patient_ids,
                n_patients=len(patient_ids),
                mean_expression={g: float(sub_data[g].mean()) for g in genes[:100]},
            )
            subgroups.append(sg)

        result.subgroups = subgroups
        result.n_subgroups = len(subgroups)

        # Differential analysis between groups
        if len(subgroups) == 2:
            g1_mask = group_labels == groups[0]
            g2_mask = group_labels == groups[1]
            diff_genes = []

            for gene in genes:
                vals1 = expression_data.loc[g1_mask, gene].dropna()
                vals2 = expression_data.loc[g2_mask, gene].dropna()

                if len(vals1) < 3 or len(vals2) < 3:
                    continue

                _, pval = stats.mannwhitneyu(vals1, vals2, alternative="two-sided")
                mean1 = vals1.mean()
                mean2 = vals2.mean()
                fc = mean1 / mean2 if mean2 > 0 else 0.0

                if pval < self.config.diff_pvalue_threshold and abs(np.log2(fc)) >= np.log2(self.config.diff_fold_change_min):
                    diff_genes.append({
                        "gene": gene,
                        "pvalue": pval,
                        "fold_change": fc,
                        "log2fc": np.log2(fc) if fc > 0 else 0.0,
                        "mean_group1": float(mean1),
                        "mean_group2": float(mean2),
                    })

            result.differential_drivers = sorted(diff_genes, key=lambda x: x["pvalue"])

        # Patient assignments
        for i, pid in enumerate(expression_data.index):
            result.patient_assignments[str(pid)] = str(group_labels.iloc[i])

        logger.info(
            f"Defined stratification: {result.n_subgroups} groups, "
            f"{len(result.differential_drivers)} differential genes"
        )
        return result

    def stratify_unsupervised(
        self,
        expression_data: pd.DataFrame,
        gene_list: Optional[list[str]] = None,
        n_clusters: Optional[int] = None,
    ) -> StratificationResult:
        """
        Mode B: Unsupervised molecular subgroup discovery.

        Uses hierarchical clustering to discover molecularly
        distinct patient subgroups without prior labels.
        """
        result = StratificationResult(mode="unsupervised")
        genes = gene_list or list(expression_data.columns)
        genes = [g for g in genes if g in expression_data.columns]

        data = expression_data[genes].dropna()
        if len(data) < self.config.min_cluster_size * 2:
            result.subgroups = [Subgroup(
                subgroup_id="all",
                patient_ids=list(data.index.astype(str)),
                n_patients=len(data),
            )]
            result.n_subgroups = 1
            return result

        # Standardize
        from scipy.stats import zscore
        data_z = data.apply(zscore, nan_policy='omit')
        data_z = data_z.fillna(0)

        # Hierarchical clustering
        dist_matrix = pdist(data_z.values, metric=self.config.distance_metric)
        Z = linkage(dist_matrix, method=self.config.linkage_method)

        # Determine optimal number of clusters
        if n_clusters is None:
            best_k = 2
            best_score = -1

            for k in range(2, min(self.config.max_clusters + 1, len(data) // self.config.min_cluster_size + 1)):
                labels = fcluster(Z, k, criterion='maxclust')

                # Check minimum cluster size
                unique, counts = np.unique(labels, return_counts=True)
                if min(counts) < self.config.min_cluster_size:
                    continue

                # Simplified silhouette-like score
                from scipy.spatial.distance import squareform
                dm = squareform(dist_matrix)
                score = 0.0
                for i in range(len(labels)):
                    same = dm[i, labels == labels[i]]
                    diff = dm[i, labels != labels[i]]
                    a = same.mean() if len(same) > 1 else 0.0
                    b = diff.mean() if len(diff) > 0 else 0.0
                    if max(a, b) > 0:
                        score += (b - a) / max(a, b)
                score /= len(labels)

                if score > best_score:
                    best_score = score
                    best_k = k

            n_clusters = best_k
            result.separation_quality = best_score

        labels = fcluster(Z, n_clusters, criterion='maxclust')

        # Build subgroups
        for cluster_id in sorted(np.unique(labels)):
            mask = labels == cluster_id
            patient_ids = list(data.index[mask].astype(str))
            sub_data = data.loc[mask]

            sg = Subgroup(
                subgroup_id=f"cluster_{cluster_id}",
                patient_ids=patient_ids,
                n_patients=len(patient_ids),
                mean_expression={g: float(sub_data[g].mean()) for g in genes[:100]},
            )
            result.subgroups.append(sg)

        result.n_subgroups = len(result.subgroups)

        for i, pid in enumerate(data.index):
            result.patient_assignments[str(pid)] = f"cluster_{labels[i]}"

        logger.info(
            f"Unsupervised stratification: {result.n_subgroups} clusters, "
            f"quality={result.separation_quality:.3f}"
        )
        return result

    def stratify_longitudinal(
        self,
        expression_t1: pd.DataFrame,
        expression_t2: pd.DataFrame,
        gene_list: Optional[list[str]] = None,
    ) -> StratificationResult:
        """
        Mode C: Longitudinal architecture comparison.

        Tracks how the molecular architecture changes over time,
        identifying patients whose causal architecture evolves
        differently (e.g., progressors vs. stable).
        """
        result = StratificationResult(mode="longitudinal")
        genes = gene_list or list(expression_t1.columns)
        genes = [g for g in genes if g in expression_t1.columns and g in expression_t2.columns]

        # Compute per-patient change vectors
        common_patients = list(set(expression_t1.index) & set(expression_t2.index))
        if len(common_patients) < self.config.min_cluster_size * 2:
            return result

        change_matrix = expression_t2.loc[common_patients, genes] - expression_t1.loc[common_patients, genes]
        change_matrix = change_matrix.fillna(0)

        # Cluster by change patterns
        unsupervised = self.stratify_unsupervised(change_matrix, genes)

        result.subgroups = unsupervised.subgroups
        result.n_subgroups = unsupervised.n_subgroups
        result.separation_quality = unsupervised.separation_quality
        result.patient_assignments = unsupervised.patient_assignments

        # Identify genes that change differently between subgroups
        if result.n_subgroups >= 2:
            for gene in genes[:500]:
                values_by_group = {}
                for pid, group in result.patient_assignments.items():
                    if pid in change_matrix.index:
                        values_by_group.setdefault(group, []).append(
                            change_matrix.loc[pid, gene]
                        )

                groups_list = list(values_by_group.values())
                if len(groups_list) >= 2 and all(len(g) >= 3 for g in groups_list):
                    _, pval = stats.kruskal(*groups_list)
                    if pval < self.config.diff_pvalue_threshold:
                        result.differential_drivers.append({
                            "gene": gene,
                            "pvalue": float(pval),
                            "type": "differential_trajectory",
                        })

        logger.info(
            f"Longitudinal stratification: {result.n_subgroups} trajectory groups, "
            f"{len(result.differential_drivers)} differential trajectory genes"
        )
        return result
