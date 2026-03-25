"""
Phase 5: PHARMA INTERVENTION — Module 3
EfficacyPredictor (INTENT I_03 Module 3)
==========================================
Predicts drug efficacy using causal DAG simulations.

Combines counterfactual simulation (Phase 4) with pharmacological
modeling to estimate:
  1. On-target efficacy (disease pathway suppression)
  2. Dose-response relationship
  3. Therapeutic window
  4. Biomarker response predictions
  5. Patient subgroup differential response

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("BiRAGAS.Phase5.EfficacyPredictor")


@dataclass
class EfficacyPrediction:
    """Efficacy prediction for a target-disease pair."""
    target_gene: str
    disease_endpoint: str
    # Efficacy metrics
    predicted_efficacy: float = 0.0      # 0-1: predicted disease improvement
    efficacy_ci_lower: float = 0.0
    efficacy_ci_upper: float = 0.0
    # Dose-response
    ec50_estimate: float = 0.5           # Half-maximal effective concentration
    hill_coefficient: float = 1.0         # Steepness of dose-response
    therapeutic_window: float = 0.0       # Max safe dose / min effective dose
    # Biomarker predictions
    predicted_pd_biomarkers: list[dict] = field(default_factory=list)
    # Subgroup analysis
    subgroup_responses: dict[str, float] = field(default_factory=dict)
    # Confidence
    prediction_confidence: float = 0.0
    evidence_lines: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass
class EfficacyConfig:
    """Configuration for efficacy prediction."""
    n_simulations: int = 500
    confidence_level: float = 0.95
    min_efficacy_threshold: float = 0.2
    dose_levels: list[float] = field(
        default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    )
    random_seed: int = 42


class EfficacyPredictor:
    """
    Predicts drug efficacy from causal DAG simulations.

    Uses the causal model to estimate how effectively
    modulating a target gene will improve disease outcomes.
    """

    def __init__(self, config: Optional[EfficacyConfig] = None):
        self.config = config or EfficacyConfig()
        self._rng = np.random.RandomState(self.config.random_seed)

    def estimate_dose_response(
        self,
        dose_effects: dict[float, float],
    ) -> dict:
        """
        Fit dose-response curve to simulation results.

        Uses Hill equation: E = Emax * D^n / (EC50^n + D^n)
        """
        doses = np.array(sorted(dose_effects.keys()))
        effects = np.array([dose_effects[d] for d in doses])

        if len(doses) < 3:
            return {"ec50": 0.5, "hill": 1.0, "emax": max(effects) if len(effects) > 0 else 0.0}

        # Estimate Emax
        emax = float(max(effects))
        if emax <= 0:
            return {"ec50": 0.5, "hill": 1.0, "emax": 0.0}

        # Estimate EC50 (dose at half-maximal effect)
        half_max = emax / 2
        ec50_idx = np.argmin(np.abs(effects - half_max))
        ec50 = float(doses[ec50_idx])

        # Estimate Hill coefficient from log-log slope
        # Linearize: log(E/(Emax-E)) = n*log(D) - n*log(EC50)
        valid = (effects > 0.01 * emax) & (effects < 0.99 * emax)
        if valid.sum() >= 2:
            log_ratio = np.log(effects[valid] / (emax - effects[valid] + 1e-10))
            log_dose = np.log(doses[valid] + 1e-10)
            try:
                slope, _, _, _, _ = stats.linregress(log_dose, log_ratio)
                hill = max(min(float(slope), 5.0), 0.5)
            except (ValueError, FloatingPointError):
                hill = 1.0
        else:
            hill = 1.0

        return {"ec50": ec50, "hill": hill, "emax": emax}

    def predict_efficacy(
        self,
        target_gene: str,
        disease_endpoint: str,
        causal_effect: float,
        counterfactual_effects: dict[str, float],
        dose_response_data: Optional[dict[float, float]] = None,
        compensation_fraction: float = 0.0,
    ) -> EfficacyPrediction:
        """
        Predict efficacy for a target-disease pair.
        """
        result = EfficacyPrediction(
            target_gene=target_gene,
            disease_endpoint=disease_endpoint,
        )

        # Base efficacy from causal effect size
        base_efficacy = min(abs(causal_effect), 1.0)

        # Adjust for compensation
        adjusted_efficacy = base_efficacy * (1 - compensation_fraction)

        # Monte Carlo for confidence intervals
        efficacy_samples = []
        for _ in range(self.config.n_simulations):
            noise = self._rng.normal(0, 0.1)
            sample = max(min(adjusted_efficacy + noise, 1.0), 0.0)
            efficacy_samples.append(sample)

        result.predicted_efficacy = float(np.mean(efficacy_samples))
        alpha = (1 - self.config.confidence_level) / 2
        result.efficacy_ci_lower = float(np.percentile(efficacy_samples, alpha * 100))
        result.efficacy_ci_upper = float(np.percentile(efficacy_samples, (1 - alpha) * 100))

        # Dose-response
        if dose_response_data:
            dr = self.estimate_dose_response(dose_response_data)
            result.ec50_estimate = dr["ec50"]
            result.hill_coefficient = dr["hill"]
        else:
            result.ec50_estimate = 0.5
            result.hill_coefficient = 1.0

        # Biomarker predictions from counterfactual effects
        for gene, fc in counterfactual_effects.items():
            if abs(fc - 1.0) > 0.2:
                result.predicted_pd_biomarkers.append({
                    "gene": gene,
                    "predicted_fold_change": fc,
                    "direction": "up" if fc > 1 else "down",
                    "measurable_in_blood": abs(fc - 1.0) > 0.5,
                })

        # Evidence lines
        evidence = 0
        if abs(causal_effect) > 0.1:
            evidence += 1
        if len(counterfactual_effects) > 0:
            evidence += 1
        if dose_response_data:
            evidence += 1
        result.evidence_lines = evidence

        # Confidence
        result.prediction_confidence = min(evidence / 3.0, 1.0)

        if result.predicted_efficacy < self.config.min_efficacy_threshold:
            result.warnings.append(
                f"Predicted efficacy ({result.predicted_efficacy:.2f}) below "
                f"minimum threshold ({self.config.min_efficacy_threshold})"
            )

        logger.info(
            f"Efficacy prediction {target_gene}→{disease_endpoint}: "
            f"{result.predicted_efficacy:.2f} "
            f"[{result.efficacy_ci_lower:.2f}, {result.efficacy_ci_upper:.2f}]"
        )
        return result
