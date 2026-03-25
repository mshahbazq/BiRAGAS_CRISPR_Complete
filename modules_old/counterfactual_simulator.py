"""
Phase 4: IN-SILICO PERTURBATION — Module 1
CounterfactualSimulator (INTENT I_05 Module 1)
================================================
Simulates counterfactual scenarios using Pearl's do-calculus.

Answers interventional queries: P(Y | do(X = x))
"What would happen to gene Y if we forcibly set gene X to value x?"

This is fundamentally different from observational queries P(Y | X = x):
  - Observational: What is Y when we OBSERVE X = x?
  - Interventional: What is Y when we FORCE X = x (break all causes of X)?

The do-calculus enables valid drug simulation because drugs FORCE
molecular changes (do-operator), they don't merely observe them.

Organization: Ayass Bioscience LLC
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger("BiRAGAS.Phase4.CounterfactualSimulator")


@dataclass
class InterventionSpec:
    """Specification of a pharmacological intervention."""
    target_gene: str
    intervention_type: str = "knockdown"  # knockdown | overexpress | set_value
    magnitude: float = 0.8  # 0.8 = 80% reduction for knockdown
    set_value: Optional[float] = None


@dataclass
class CounterfactualResult:
    """Result of a single counterfactual simulation."""
    intervention: InterventionSpec
    # Per-gene effects
    downstream_effects: dict[str, float] = field(default_factory=dict)  # gene → predicted fold-change
    on_target_effects: dict[str, float] = field(default_factory=dict)   # disease-relevant
    off_target_effects: dict[str, float] = field(default_factory=dict)  # non-disease
    # Summary
    n_genes_affected: int = 0
    mean_downstream_effect: float = 0.0
    max_downstream_effect: float = 0.0
    therapeutic_index: float = 0.0  # on-target / off-target ratio
    confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)


@dataclass
class CounterfactualConfig:
    """Configuration for counterfactual simulation."""
    min_effect_threshold: float = 0.05  # Minimum detectable effect
    max_propagation_depth: int = 10
    n_monte_carlo: int = 500
    confidence_level: float = 0.95
    random_seed: int = 42


class CounterfactualSimulator:
    """
    Simulates pharmacological interventions using do-calculus.

    Implements P(Y | do(X = x)) by:
      1. Removing all incoming edges to the intervention target
      2. Setting the target to the intervention value
      3. Propagating effects through the causal DAG
      4. Computing predicted downstream changes

    This is the mathematical foundation of the Intervention module
    (INTENT I_03).
    """

    def __init__(self, config: Optional[CounterfactualConfig] = None):
        self.config = config or CounterfactualConfig()
        self._rng = np.random.RandomState(self.config.random_seed)

    def _build_causal_model(
        self,
        dag_edges: pd.DataFrame,
        expression_data: pd.DataFrame,
    ) -> dict:
        """
        Build a structural causal model from DAG edges and data.

        For each edge A → B, estimates the structural equation:
          B = β_AB * A + noise
        """
        model = {}
        for _, edge in dag_edges.iterrows():
            src = edge["source"]
            tgt = edge["target"]

            if src not in expression_data.columns or tgt not in expression_data.columns:
                continue

            X = expression_data[src].values
            Y = expression_data[tgt].values
            valid = ~(np.isnan(X) | np.isnan(Y))

            if valid.sum() < 10:
                continue

            slope, intercept, _, _, std_err = stats.linregress(X[valid], Y[valid])
            residual_std = float(np.std(Y[valid] - (slope * X[valid] + intercept)))

            if tgt not in model:
                model[tgt] = {"parents": [], "coefficients": {}, "intercept": 0.0, "noise_std": 0.0}

            model[tgt]["parents"].append(src)
            model[tgt]["coefficients"][src] = float(slope)
            model[tgt]["intercept"] = float(intercept)
            model[tgt]["noise_std"] = residual_std

        return model

    def _topological_sort(self, model: dict, all_nodes: list[str]) -> list[str]:
        """Topological sort of DAG nodes for propagation order."""
        in_degree = {node: 0 for node in all_nodes}
        for node, info in model.items():
            for parent in info.get("parents", []):
                if node in in_degree:
                    in_degree[node] = in_degree.get(node, 0) + 1

        queue = [n for n in all_nodes if in_degree.get(n, 0) == 0]
        order = []
        visited = set()

        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            order.append(node)

            # Find children
            for child, info in model.items():
                if node in info.get("parents", []):
                    in_degree[child] -= 1
                    if in_degree[child] <= 0 and child not in visited:
                        queue.append(child)

        # Add remaining nodes
        for node in all_nodes:
            if node not in visited:
                order.append(node)

        return order

    def simulate_intervention(
        self,
        intervention: InterventionSpec,
        dag_edges: pd.DataFrame,
        expression_data: pd.DataFrame,
        disease_genes: Optional[set[str]] = None,
    ) -> CounterfactualResult:
        """
        Simulate a pharmacological intervention using do-calculus.

        P(Y | do(X = x)):
          1. Remove all incoming edges to X (do-operator)
          2. Set X to intervention value
          3. Propagate through DAG in topological order
          4. Compare to baseline (no intervention)
        """
        disease_genes = disease_genes or set()
        result = CounterfactualResult(intervention=intervention)

        # Build structural causal model
        model = self._build_causal_model(dag_edges, expression_data)

        # Get all nodes
        all_nodes = sorted(set(
            dag_edges["source"].tolist() + dag_edges["target"].tolist()
        ))

        # Baseline values (observational means)
        baseline = {}
        for node in all_nodes:
            if node in expression_data.columns:
                baseline[node] = float(expression_data[node].mean())
            else:
                baseline[node] = 0.0

        # Apply intervention (do-operator)
        target = intervention.target_gene
        if intervention.intervention_type == "knockdown":
            intervened_value = baseline.get(target, 0.0) * (1 - intervention.magnitude)
        elif intervention.intervention_type == "overexpress":
            intervened_value = baseline.get(target, 0.0) * (1 + intervention.magnitude)
        elif intervention.intervention_type == "set_value" and intervention.set_value is not None:
            intervened_value = intervention.set_value
        else:
            intervened_value = baseline.get(target, 0.0)

        # Monte Carlo simulation for confidence intervals
        all_effects = {node: [] for node in all_nodes}

        for _ in range(self.config.n_monte_carlo):
            # Initialize with baseline + noise
            values = {}
            for node in all_nodes:
                values[node] = baseline.get(node, 0.0)

            # Set intervention target (do-operator: break incoming edges)
            values[target] = intervened_value

            # Propagate in topological order
            topo_order = self._topological_sort(model, all_nodes)

            for node in topo_order:
                if node == target:
                    continue  # Skip intervened node

                if node in model:
                    info = model[node]
                    predicted = info["intercept"]
                    for parent in info["parents"]:
                        if parent == target:
                            # Use intervened value (do-operator)
                            predicted += info["coefficients"][parent] * intervened_value
                        else:
                            predicted += info["coefficients"][parent] * values.get(parent, 0.0)

                    # Add noise
                    noise = self._rng.normal(0, info["noise_std"])
                    values[node] = predicted + noise

                all_effects[node].append(values[node])

        # Compute effects relative to baseline
        for node in all_nodes:
            if node == target:
                continue

            effects = all_effects[node]
            if not effects:
                continue

            mean_effect = np.mean(effects)
            baseline_val = baseline.get(node, 0.0)

            if abs(baseline_val) > 1e-10:
                fold_change = mean_effect / baseline_val
            else:
                fold_change = 1.0

            if abs(fold_change - 1.0) > self.config.min_effect_threshold:
                result.downstream_effects[node] = float(fold_change)

                if node in disease_genes:
                    result.on_target_effects[node] = float(fold_change)
                else:
                    result.off_target_effects[node] = float(fold_change)

        result.n_genes_affected = len(result.downstream_effects)

        if result.downstream_effects:
            fc_values = list(result.downstream_effects.values())
            result.mean_downstream_effect = float(np.mean([abs(fc - 1) for fc in fc_values]))
            result.max_downstream_effect = float(max(abs(fc - 1) for fc in fc_values))

        # Therapeutic index
        on_target_magnitude = np.mean([abs(fc - 1) for fc in result.on_target_effects.values()]) if result.on_target_effects else 0.0
        off_target_magnitude = np.mean([abs(fc - 1) for fc in result.off_target_effects.values()]) if result.off_target_effects else 0.001

        result.therapeutic_index = float(on_target_magnitude / off_target_magnitude) if off_target_magnitude > 0 else float("inf")

        result.confidence = min(
            1.0,
            len([e for e in all_effects[target] if e]) / self.config.n_monte_carlo
        )

        logger.info(
            f"Counterfactual simulation: {intervention.intervention_type} "
            f"{target} → {result.n_genes_affected} genes affected, "
            f"TI={result.therapeutic_index:.2f}"
        )
        return result

    def simulate_dose_response(
        self,
        target_gene: str,
        dag_edges: pd.DataFrame,
        expression_data: pd.DataFrame,
        dose_levels: Optional[list[float]] = None,
        disease_genes: Optional[set[str]] = None,
    ) -> list[CounterfactualResult]:
        """
        Simulate dose-response relationship.

        Tests multiple intervention magnitudes to estimate
        the therapeutic window.
        """
        if dose_levels is None:
            dose_levels = [0.2, 0.4, 0.6, 0.8, 1.0]

        results = []
        for dose in dose_levels:
            spec = InterventionSpec(
                target_gene=target_gene,
                intervention_type="knockdown",
                magnitude=dose,
            )
            result = self.simulate_intervention(
                spec, dag_edges, expression_data, disease_genes
            )
            results.append(result)

        return results
