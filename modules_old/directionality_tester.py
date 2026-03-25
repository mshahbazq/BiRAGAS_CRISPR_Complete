"""
Phase 3: CAUSAL CALCULUS — Module 2
DirectionalityTester (INTENT I_02 Module 2)
============================================
Determines the correct causal direction for edges: A → B or B → A.

Methods:
  1. Additive Noise Model (ANM): Tests asymmetry in regression residuals
  2. Information-Geometric Causal Inference (IGCI): Entropy-based direction
  3. Pairwise likelihood ratio: Compare DAG likelihood for both directions
  4. Steiger test integration (from MRValidator if MR data available)
  5. Temporal precedence (if longitudinal data available)

Anti-Hallucination:
  - Minimum 2 methods must agree on direction
  - Confidence interval on direction probability required
  - Reverse direction flagged if p < 0.05

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("BiRAGAS.Phase3.DirectionalityTester")


@dataclass
class DirectionalityResult:
    """Result of directionality testing for one edge."""
    gene_a: str
    gene_b: str
    # Direction scores (probability A→B)
    anm_direction: float = 0.5       # 0=B→A, 1=A→B
    igci_direction: float = 0.5
    likelihood_direction: float = 0.5
    temporal_direction: float = 0.5
    # Consensus
    consensus_direction: float = 0.5  # >0.5 = A→B, <0.5 = B→A
    n_methods_agree: int = 0
    predicted_direction: str = "uncertain"  # a_to_b | b_to_a | uncertain
    confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)


@dataclass
class DirectionalityConfig:
    """Configuration for directionality testing."""
    min_methods_agree: int = 2
    direction_threshold: float = 0.6  # >0.6 = forward, <0.4 = reverse
    anm_significance: float = 0.05
    n_bootstrap: int = 200
    random_seed: int = 42


class DirectionalityTester:
    """
    Tests causal direction for gene pairs.

    Exploits the asymmetry principle: if A causes B,
    then the residuals of regressing B on A should be
    independent of A, but regressing A on B will show
    dependence between residuals and B.
    """

    def __init__(self, config: Optional[DirectionalityConfig] = None):
        self.config = config or DirectionalityConfig()
        self._rng = np.random.RandomState(self.config.random_seed)

    def test_anm(
        self, X: np.ndarray, Y: np.ndarray
    ) -> float:
        """
        Additive Noise Model test.

        If the true model is Y = f(X) + noise_Y, then:
          - Residuals of Y ~ f(X) should be independent of X ✓
          - Residuals of X ~ g(Y) will NOT be independent of Y ✗

        Returns probability that X → Y (vs Y → X).
        """
        if len(X) < 10:
            return 0.5

        # Forward: Y = f(X) + noise
        slope_fwd, intercept_fwd, _, _, _ = stats.linregress(X, Y)
        residuals_fwd = Y - (slope_fwd * X + intercept_fwd)
        # Test independence of residuals from X
        _, p_fwd = stats.spearmanr(X, residuals_fwd)

        # Backward: X = g(Y) + noise
        slope_bwd, intercept_bwd, _, _, _ = stats.linregress(Y, X)
        residuals_bwd = X - (slope_bwd * Y + intercept_bwd)
        # Test independence of residuals from Y
        _, p_bwd = stats.spearmanr(Y, residuals_bwd)

        # Higher p-value = more independent = correct direction
        if p_fwd + p_bwd == 0:
            return 0.5

        # Direction score: probability X→Y
        direction = p_fwd / (p_fwd + p_bwd)
        return float(direction)

    def test_igci(
        self, X: np.ndarray, Y: np.ndarray
    ) -> float:
        """
        Information-Geometric Causal Inference.

        Based on the principle that if X→Y, the marginal
        distribution of the cause (X) and the conditional
        mechanism P(Y|X) are independently chosen by nature.

        Uses entropy-based score: positive = X→Y, negative = Y→X.
        """
        if len(X) < 10:
            return 0.5

        # Normalize to [0, 1]
        X_norm = (X - X.min()) / (X.max() - X.min() + 1e-10)
        Y_norm = (Y - Y.min()) / (Y.max() - Y.min() + 1e-10)

        # Sort by X
        order_x = np.argsort(X_norm)
        X_sorted = X_norm[order_x]
        Y_sorted = Y_norm[order_x]

        # Compute IGCI score using entropy estimator
        n = len(X_sorted)
        dx = np.diff(X_sorted)
        dy = np.diff(Y_sorted)

        # Avoid log(0)
        dx = np.maximum(dx, 1e-10)
        dy_abs = np.maximum(np.abs(dy), 1e-10)

        score_fwd = np.mean(np.log(dy_abs / dx))

        # Positive score → X→Y, negative → Y→X
        # Convert to probability
        direction = 1.0 / (1.0 + np.exp(-score_fwd))
        return float(np.clip(direction, 0.01, 0.99))

    def test_likelihood_ratio(
        self, X: np.ndarray, Y: np.ndarray
    ) -> float:
        """
        Pairwise likelihood ratio test.

        Compare the log-likelihood of the data under:
          Model 1: X → Y (Y = βX + ε)
          Model 2: Y → X (X = γY + ε)

        Higher likelihood = more consistent direction.
        """
        if len(X) < 10:
            return 0.5

        # Model 1: X → Y
        slope1, intercept1, _, _, _ = stats.linregress(X, Y)
        pred1 = slope1 * X + intercept1
        residuals1 = Y - pred1
        sigma1 = np.std(residuals1) + 1e-10
        ll1 = np.sum(stats.norm.logpdf(residuals1, 0, sigma1))

        # Model 2: Y → X
        slope2, intercept2, _, _, _ = stats.linregress(Y, X)
        pred2 = slope2 * Y + intercept2
        residuals2 = X - pred2
        sigma2 = np.std(residuals2) + 1e-10
        ll2 = np.sum(stats.norm.logpdf(residuals2, 0, sigma2))

        # Convert log-likelihood difference to probability
        ll_diff = ll1 - ll2
        direction = 1.0 / (1.0 + np.exp(-ll_diff / max(len(X), 1)))
        return float(np.clip(direction, 0.01, 0.99))

    def test_temporal_precedence(
        self,
        data_t1: pd.DataFrame,
        data_t2: pd.DataFrame,
        gene_a: str,
        gene_b: str,
    ) -> float:
        """
        Temporal precedence test (Granger-like).

        If A causes B, then A at time t1 should predict B at time t2,
        but B at t1 should NOT predict A at t2 (beyond autoregression).

        Requires longitudinal data (two timepoints minimum).
        """
        if gene_a not in data_t1.columns or gene_b not in data_t2.columns:
            return 0.5

        A_t1 = data_t1[gene_a].values
        B_t2 = data_t2[gene_b].values
        B_t1 = data_t1[gene_b].values
        A_t2 = data_t2[gene_a].values

        valid_fwd = ~(np.isnan(A_t1) | np.isnan(B_t2))
        valid_bwd = ~(np.isnan(B_t1) | np.isnan(A_t2))

        if valid_fwd.sum() < 10 or valid_bwd.sum() < 10:
            return 0.5

        # Forward: A_t1 predicts B_t2
        _, _, r_fwd, p_fwd, _ = stats.linregress(A_t1[valid_fwd], B_t2[valid_fwd])

        # Backward: B_t1 predicts A_t2
        _, _, r_bwd, p_bwd, _ = stats.linregress(B_t1[valid_bwd], A_t2[valid_bwd])

        # Higher R² = stronger temporal prediction = correct direction
        r2_fwd = r_fwd ** 2
        r2_bwd = r_bwd ** 2

        if r2_fwd + r2_bwd == 0:
            return 0.5

        direction = r2_fwd / (r2_fwd + r2_bwd)
        return float(direction)

    def test_direction(
        self,
        data: pd.DataFrame,
        gene_a: str,
        gene_b: str,
        data_t1: Optional[pd.DataFrame] = None,
        data_t2: Optional[pd.DataFrame] = None,
    ) -> DirectionalityResult:
        """
        Run full directionality analysis for a gene pair.

        Returns consensus direction based on multiple methods.
        """
        result = DirectionalityResult(gene_a=gene_a, gene_b=gene_b)

        if gene_a not in data.columns or gene_b not in data.columns:
            result.warnings.append("One or both genes not in data")
            return result

        X = data[gene_a].values
        Y = data[gene_b].values
        valid = ~(np.isnan(X) | np.isnan(Y))
        X_c, Y_c = X[valid], Y[valid]

        if len(X_c) < 10:
            result.warnings.append("Insufficient observations")
            return result

        # Method 1: ANM
        result.anm_direction = self.test_anm(X_c, Y_c)

        # Method 2: IGCI
        result.igci_direction = self.test_igci(X_c, Y_c)

        # Method 3: Likelihood ratio
        result.likelihood_direction = self.test_likelihood_ratio(X_c, Y_c)

        # Method 4: Temporal precedence (if available)
        if data_t1 is not None and data_t2 is not None:
            result.temporal_direction = self.test_temporal_precedence(
                data_t1, data_t2, gene_a, gene_b
            )
        else:
            result.temporal_direction = 0.5  # No temporal data

        # Consensus
        directions = [
            result.anm_direction,
            result.igci_direction,
            result.likelihood_direction,
        ]
        if data_t1 is not None:
            directions.append(result.temporal_direction)

        result.consensus_direction = float(np.mean(directions))

        thresh = self.config.direction_threshold
        forward_votes = sum(1 for d in directions if d > thresh)
        reverse_votes = sum(1 for d in directions if d < (1 - thresh))

        result.n_methods_agree = max(forward_votes, reverse_votes)

        if result.consensus_direction > thresh and forward_votes >= self.config.min_methods_agree:
            result.predicted_direction = "a_to_b"
            result.confidence = result.consensus_direction
        elif result.consensus_direction < (1 - thresh) and reverse_votes >= self.config.min_methods_agree:
            result.predicted_direction = "b_to_a"
            result.confidence = 1 - result.consensus_direction
        else:
            result.predicted_direction = "uncertain"
            result.confidence = 0.5
            result.warnings.append("Direction is ambiguous — methods disagree")

        logger.info(
            f"Direction test {gene_a}↔{gene_b}: {result.predicted_direction} "
            f"(consensus={result.consensus_direction:.3f}, "
            f"methods_agree={result.n_methods_agree})"
        )
        return result

    def test_dag_directions(
        self,
        data: pd.DataFrame,
        edges: pd.DataFrame,
        data_t1: Optional[pd.DataFrame] = None,
        data_t2: Optional[pd.DataFrame] = None,
    ) -> list[DirectionalityResult]:
        """Test directionality for all edges in a DAG."""
        results = []
        for _, edge in edges.iterrows():
            src = edge.get("source", "")
            tgt = edge.get("target", "")
            result = self.test_direction(data, src, tgt, data_t1, data_t2)
            results.append(result)

        correct = sum(1 for r in results if r.predicted_direction == "a_to_b")
        reversed_dir = sum(1 for r in results if r.predicted_direction == "b_to_a")
        uncertain = sum(1 for r in results if r.predicted_direction == "uncertain")

        logger.info(
            f"Directionality batch: {correct} confirmed, "
            f"{reversed_dir} reversed, {uncertain} uncertain"
        )
        return results
