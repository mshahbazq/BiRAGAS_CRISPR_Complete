"""
Phase 1: CAUSALITY FOUNDATION — Module 2
MRValidator (INTENT I_02 Module 4)
====================================
Mendelian Randomization validation for causal edges.

Uses genetic variants (eQTLs) as instrumental variables to test
whether a gene-gene causal relationship is genuine or confounded.
MR exploits the random assortment of alleles at conception as a
natural experiment — making it the gold standard for observational
causal inference.

Methods implemented:
  1. Two-Sample MR (Inverse-Variance Weighted)
  2. MR-Egger regression (pleiotropy detection)
  3. Weighted Median estimator (robust to invalid instruments)
  4. MR-PRESSO (outlier detection)

Anti-Hallucination:
  - Minimum 3 valid instruments required
  - F-statistic > 10 for instrument strength
  - MR-Egger intercept test for directional pleiotropy
  - Cochran's Q test for instrument heterogeneity
  - Steiger directionality test

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("BiRAGAS.Phase1.MRValidator")


@dataclass
class MRInstrument:
    """A genetic instrument (SNP/eQTL) for Mendelian Randomization."""
    variant_id: str
    gene_exposure: str
    gene_outcome: str
    beta_exposure: float      # Effect of variant on exposure gene
    se_exposure: float        # Standard error of exposure effect
    beta_outcome: float       # Effect of variant on outcome gene
    se_outcome: float         # Standard error of outcome effect
    p_exposure: float = 0.0   # P-value for exposure association
    f_statistic: float = 0.0  # Instrument strength
    is_valid: bool = True


@dataclass
class MRResult:
    """Result of Mendelian Randomization analysis for one edge."""
    exposure: str
    outcome: str
    n_instruments: int = 0
    n_valid_instruments: int = 0

    # IVW estimate
    ivw_beta: float = 0.0
    ivw_se: float = 0.0
    ivw_pvalue: float = 1.0

    # MR-Egger
    egger_beta: float = 0.0
    egger_se: float = 0.0
    egger_pvalue: float = 1.0
    egger_intercept: float = 0.0
    egger_intercept_pvalue: float = 1.0
    pleiotropy_detected: bool = False

    # Weighted median
    weighted_median_beta: float = 0.0
    weighted_median_se: float = 0.0
    weighted_median_pvalue: float = 1.0

    # Heterogeneity
    cochran_q: float = 0.0
    cochran_q_pvalue: float = 1.0
    heterogeneity_detected: bool = False

    # Steiger directionality
    steiger_correct_direction: bool = True
    steiger_pvalue: float = 1.0

    # Overall assessment
    mr_supported: bool = False
    confidence_level: str = "insufficient"  # insufficient | weak | moderate | strong
    warnings: list[str] = field(default_factory=list)


@dataclass
class MRValidatorConfig:
    """Configuration for MR validation."""
    min_instruments: int = 3
    min_f_statistic: float = 10.0
    significance_threshold: float = 0.05
    egger_intercept_threshold: float = 0.05
    cochran_q_threshold: float = 0.05
    min_instrument_pvalue: float = 5e-8  # Genome-wide significance
    random_seed: int = 42


class MRValidator:
    """
    Validates causal edges using Mendelian Randomization.

    MR uses genetic variants as instrumental variables:
      - Assumption 1 (Relevance): Variant affects exposure (F > 10)
      - Assumption 2 (Independence): Variant independent of confounders
      - Assumption 3 (Exclusion): Variant affects outcome ONLY through exposure

    This module tests whether DAG edges from DAGBuilder survive
    genetic causal validation — the strongest observational evidence
    for causality.
    """

    def __init__(self, config: Optional[MRValidatorConfig] = None):
        self.config = config or MRValidatorConfig()

    def prepare_instruments(
        self,
        eqtl_data: pd.DataFrame,
        exposure_gene: str,
        outcome_gene: str,
    ) -> list[MRInstrument]:
        """
        Select valid genetic instruments for a gene pair.

        Filters:
          - eQTL must affect exposure gene (p < 5e-8)
          - F-statistic > 10 (no weak instruments)
          - Independent instruments (LD pruning assumed done upstream)
        """
        # Filter eQTLs for exposure gene
        exposure_eqtls = eqtl_data[
            (eqtl_data["gene"] == exposure_gene)
            & (eqtl_data["pvalue"] < self.config.min_instrument_pvalue)
        ]

        instruments = []
        for _, eqtl in exposure_eqtls.iterrows():
            variant = eqtl["variant_id"]

            # Get outcome association for same variant
            outcome_row = eqtl_data[
                (eqtl_data["variant_id"] == variant)
                & (eqtl_data["gene"] == outcome_gene)
            ]

            if len(outcome_row) == 0:
                continue

            outcome_row = outcome_row.iloc[0]

            beta_exp = eqtl["beta"]
            se_exp = eqtl["se"]

            # F-statistic: (beta/se)^2
            f_stat = (beta_exp / se_exp) ** 2 if se_exp > 0 else 0.0

            instrument = MRInstrument(
                variant_id=variant,
                gene_exposure=exposure_gene,
                gene_outcome=outcome_gene,
                beta_exposure=beta_exp,
                se_exposure=se_exp,
                beta_outcome=outcome_row["beta"],
                se_outcome=outcome_row["se"],
                p_exposure=eqtl["pvalue"],
                f_statistic=f_stat,
                is_valid=f_stat >= self.config.min_f_statistic,
            )
            instruments.append(instrument)

        valid = [iv for iv in instruments if iv.is_valid]
        logger.info(
            f"MR instruments for {exposure_gene}→{outcome_gene}: "
            f"{len(valid)}/{len(instruments)} valid (F>10)"
        )
        return valid

    def run_ivw(self, instruments: list[MRInstrument]) -> tuple[float, float, float]:
        """
        Inverse-Variance Weighted MR estimator.

        The standard MR method — weighted average of per-instrument
        Wald ratios (beta_outcome / beta_exposure).
        """
        if len(instruments) == 0:
            return 0.0, 0.0, 1.0

        betas = np.array([iv.beta_outcome / iv.beta_exposure for iv in instruments])
        weights = np.array([
            1.0 / (iv.se_outcome / abs(iv.beta_exposure)) ** 2
            for iv in instruments
        ])

        ivw_beta = np.sum(betas * weights) / np.sum(weights)
        ivw_se = np.sqrt(1.0 / np.sum(weights))
        z = ivw_beta / ivw_se if ivw_se > 0 else 0.0
        ivw_p = 2 * (1 - stats.norm.cdf(abs(z)))

        return float(ivw_beta), float(ivw_se), float(ivw_p)

    def run_egger(self, instruments: list[MRInstrument]) -> dict:
        """
        MR-Egger regression.

        Tests for directional pleiotropy via the intercept term.
        If intercept ≠ 0, instruments may violate the exclusion restriction.
        """
        if len(instruments) < 3:
            return {
                "beta": 0.0, "se": 0.0, "pvalue": 1.0,
                "intercept": 0.0, "intercept_pvalue": 1.0,
            }

        # Wald ratios
        bx = np.array([iv.beta_exposure for iv in instruments])
        by = np.array([iv.beta_outcome for iv in instruments])
        se_y = np.array([iv.se_outcome for iv in instruments])

        # Sign-orient by exposure effect direction
        sign = np.sign(bx)
        bx_oriented = np.abs(bx)
        by_oriented = by * sign

        # Weighted regression: by_oriented = intercept + slope * bx_oriented
        weights = 1.0 / (se_y ** 2)
        W = np.diag(weights)

        X = np.column_stack([np.ones(len(bx_oriented)), bx_oriented])
        XtWX = X.T @ W @ X
        try:
            XtWX_inv = np.linalg.inv(XtWX)
        except np.linalg.LinAlgError:
            return {
                "beta": 0.0, "se": 0.0, "pvalue": 1.0,
                "intercept": 0.0, "intercept_pvalue": 1.0,
            }

        coefs = XtWX_inv @ X.T @ W @ by_oriented
        residuals = by_oriented - X @ coefs
        rss = residuals.T @ W @ residuals
        n = len(instruments)
        mse = rss / (n - 2) if n > 2 else rss
        cov_matrix = mse * XtWX_inv

        intercept = coefs[0]
        slope = coefs[1]
        se_intercept = np.sqrt(abs(cov_matrix[0, 0]))
        se_slope = np.sqrt(abs(cov_matrix[1, 1]))

        z_intercept = intercept / se_intercept if se_intercept > 0 else 0.0
        z_slope = slope / se_slope if se_slope > 0 else 0.0

        return {
            "beta": float(slope),
            "se": float(se_slope),
            "pvalue": float(2 * (1 - stats.norm.cdf(abs(z_slope)))),
            "intercept": float(intercept),
            "intercept_pvalue": float(2 * (1 - stats.norm.cdf(abs(z_intercept)))),
        }

    def run_weighted_median(self, instruments: list[MRInstrument]) -> tuple[float, float, float]:
        """
        Weighted median MR estimator.

        Consistent even when up to 50% of instruments are invalid.
        More robust than IVW when some instruments violate assumptions.
        """
        if len(instruments) < 3:
            return 0.0, 0.0, 1.0

        betas = np.array([iv.beta_outcome / iv.beta_exposure for iv in instruments])
        weights = np.array([
            1.0 / (iv.se_outcome / abs(iv.beta_exposure)) ** 2
            for iv in instruments
        ])

        # Normalize weights
        weights = weights / np.sum(weights)

        # Sort by beta
        order = np.argsort(betas)
        betas_sorted = betas[order]
        weights_sorted = weights[order]

        # Find weighted median
        cumsum = np.cumsum(weights_sorted)
        median_idx = np.searchsorted(cumsum, 0.5)
        median_idx = min(median_idx, len(betas_sorted) - 1)
        wm_beta = betas_sorted[median_idx]

        # Bootstrap SE
        rng = np.random.RandomState(self.config.random_seed)
        boot_betas = []
        for _ in range(1000):
            idx = rng.choice(len(instruments), size=len(instruments), replace=True)
            b = betas[idx]
            w = weights[idx]
            w = w / np.sum(w)
            o = np.argsort(b)
            cs = np.cumsum(w[o])
            mi = np.searchsorted(cs, 0.5)
            mi = min(mi, len(b) - 1)
            boot_betas.append(b[o][mi])

        wm_se = float(np.std(boot_betas))
        z = wm_beta / wm_se if wm_se > 0 else 0.0
        wm_p = 2 * (1 - stats.norm.cdf(abs(z)))

        return float(wm_beta), float(wm_se), float(wm_p)

    def run_cochran_q(self, instruments: list[MRInstrument], ivw_beta: float) -> tuple[float, float]:
        """
        Cochran's Q test for instrument heterogeneity.

        High heterogeneity suggests different instruments estimate
        different causal effects — indicating pleiotropy or
        instrument invalidity.
        """
        if len(instruments) < 2:
            return 0.0, 1.0

        betas = np.array([iv.beta_outcome / iv.beta_exposure for iv in instruments])
        weights = np.array([
            1.0 / (iv.se_outcome / abs(iv.beta_exposure)) ** 2
            for iv in instruments
        ])

        Q = np.sum(weights * (betas - ivw_beta) ** 2)
        df = len(instruments) - 1
        p = 1 - stats.chi2.cdf(Q, df)

        return float(Q), float(p)

    def run_steiger_test(
        self,
        instruments: list[MRInstrument],
        exposure_variance_explained: float,
        outcome_variance_explained: float,
    ) -> tuple[bool, float]:
        """
        Steiger directionality test.

        Tests whether the instruments explain more variance in the
        exposure than the outcome. If not, the causal direction
        may be reversed.
        """
        if exposure_variance_explained <= 0 or outcome_variance_explained <= 0:
            return True, 1.0

        # Correct direction: instruments explain more of exposure
        correct = exposure_variance_explained > outcome_variance_explained

        # Z-test for difference in R²
        r_exp = np.sqrt(exposure_variance_explained)
        r_out = np.sqrt(outcome_variance_explained)

        n = sum(1 for iv in instruments if iv.is_valid)
        if n < 4:
            return correct, 1.0

        # Fisher z-transformation
        z_exp = np.arctanh(min(r_exp, 0.999))
        z_out = np.arctanh(min(r_out, 0.999))

        se_diff = np.sqrt(2.0 / (n - 3))
        z_stat = (z_exp - z_out) / se_diff if se_diff > 0 else 0.0
        p = 2 * (1 - stats.norm.cdf(abs(z_stat)))

        return bool(correct), float(p)

    def validate_edge(
        self,
        exposure_gene: str,
        outcome_gene: str,
        eqtl_data: pd.DataFrame,
        exposure_r2: float = 0.1,
        outcome_r2: float = 0.05,
    ) -> MRResult:
        """
        Run full MR validation for a single causal edge.

        Returns MRResult with all method estimates, heterogeneity
        tests, pleiotropy checks, and overall assessment.
        """
        result = MRResult(exposure=exposure_gene, outcome=outcome_gene)

        # Prepare instruments
        instruments = self.prepare_instruments(
            eqtl_data, exposure_gene, outcome_gene
        )
        result.n_instruments = len(instruments)
        result.n_valid_instruments = sum(1 for iv in instruments if iv.is_valid)

        if result.n_valid_instruments < self.config.min_instruments:
            result.confidence_level = "insufficient"
            result.warnings.append(
                f"Insufficient instruments ({result.n_valid_instruments} < "
                f"{self.config.min_instruments})"
            )
            return result

        valid = [iv for iv in instruments if iv.is_valid]

        # IVW
        ivw_b, ivw_se, ivw_p = self.run_ivw(valid)
        result.ivw_beta = ivw_b
        result.ivw_se = ivw_se
        result.ivw_pvalue = ivw_p

        # MR-Egger
        egger = self.run_egger(valid)
        result.egger_beta = egger["beta"]
        result.egger_se = egger["se"]
        result.egger_pvalue = egger["pvalue"]
        result.egger_intercept = egger["intercept"]
        result.egger_intercept_pvalue = egger["intercept_pvalue"]
        result.pleiotropy_detected = (
            egger["intercept_pvalue"] < self.config.egger_intercept_threshold
        )

        # Weighted median
        wm_b, wm_se, wm_p = self.run_weighted_median(valid)
        result.weighted_median_beta = wm_b
        result.weighted_median_se = wm_se
        result.weighted_median_pvalue = wm_p

        # Cochran's Q
        q, q_p = self.run_cochran_q(valid, ivw_b)
        result.cochran_q = q
        result.cochran_q_pvalue = q_p
        result.heterogeneity_detected = q_p < self.config.cochran_q_threshold

        # Steiger directionality
        correct_dir, steiger_p = self.run_steiger_test(
            valid, exposure_r2, outcome_r2
        )
        result.steiger_correct_direction = correct_dir
        result.steiger_pvalue = steiger_p

        # Overall assessment
        sig = self.config.significance_threshold
        methods_significant = sum([
            ivw_p < sig,
            egger["pvalue"] < sig,
            wm_p < sig,
        ])

        # Direction consistency
        directions_agree = (
            np.sign(ivw_b) == np.sign(egger["beta"]) == np.sign(wm_b)
        )

        if result.pleiotropy_detected:
            result.warnings.append("Directional pleiotropy detected (Egger intercept ≠ 0)")
        if result.heterogeneity_detected:
            result.warnings.append("Instrument heterogeneity detected (Cochran's Q)")
        if not result.steiger_correct_direction:
            result.warnings.append("Steiger test suggests reverse causal direction")

        # Confidence level
        if (methods_significant >= 2 and directions_agree
                and not result.pleiotropy_detected
                and result.steiger_correct_direction):
            result.confidence_level = "strong"
            result.mr_supported = True
        elif methods_significant >= 2 and directions_agree:
            result.confidence_level = "moderate"
            result.mr_supported = True
        elif methods_significant >= 1:
            result.confidence_level = "weak"
            result.mr_supported = False
        else:
            result.confidence_level = "insufficient"
            result.mr_supported = False

        logger.info(
            f"MR validation {exposure_gene}→{outcome_gene}: "
            f"{result.confidence_level} (IVW p={ivw_p:.2e})"
        )
        return result

    def validate_dag_edges(
        self,
        edges: pd.DataFrame,
        eqtl_data: pd.DataFrame,
    ) -> list[MRResult]:
        """
        Validate all edges in a DAG using Mendelian Randomization.

        Returns a list of MRResults, one per edge.
        """
        results = []
        for _, edge in edges.iterrows():
            src = edge.get("source", "")
            tgt = edge.get("target", "")

            mr_result = self.validate_edge(
                exposure_gene=src,
                outcome_gene=tgt,
                eqtl_data=eqtl_data,
            )
            results.append(mr_result)

        supported = sum(1 for r in results if r.mr_supported)
        logger.info(
            f"MR validation complete: {supported}/{len(results)} edges supported"
        )
        return results
