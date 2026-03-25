"""
BiRAGAS Causality Inference Framework
======================================
7-Phase Pipeline with 23 Specialized Modules

Phase 1: CAUSALITY FOUNDATION      - DAGBuilder, MRValidator
Phase 2: NETWORK CAUSAL IMPORTANCE - CentralityCalculator, TargetScorer
Phase 3: CAUSAL CALCULUS            - CausalityTester, DirectionalityTester, ConfoundingChecker
Phase 4: IN-SILICO PERTURBATION     - CounterfactualSimulator, DAGPropagationEngine,
                                      ResistanceMechanismIdentifier, CompensationPathwayAnalyzer
Phase 5: PHARMA INTERVENTION       - TargetRanker, DruggabilityScorer, EfficacyPredictor,
                                      SafetyAssessor, CombinationAnalyzer
Phase 6: COMPARATIVE EVOLUTION     - CohortStratifier, DAGComparator, ConservedMotifsIdentifier
Phase 7: INSPECTION & LLM ARBITRATION - EvidenceInspector, GapAnalyzer, LLMArbitrator,
                                         ResponseFormatter

Organization: Ayass Bioscience LLC
Platform: BiRAGAS (Biological Retrieval-Augmented Generation Assessment System)
"""

__version__ = "1.0.0"
__author__ = "Ayass Bioscience LLC"
