"""
BiRAGAS CRISPR Agentic Multi-Knockout Engine v2.0
====================================================
Ayass Bioscience LLC | Autonomous Agentic AI CRISPR System

UPGRADES over v1.0:
    - Autonomous pipeline orchestration (no manual file paths)
    - Auto-discovery of screening/simulator/targeted outputs
    - Perturb-seq h5ad data loader with AnnData integration
    - True 3-way epistasis modeling (not pairwise approximation)
    - Full Loewe isobole dose-response
    - DGIdb druggability lookup
    - Tissue-specific essentiality (DepMap/CERES)
    - ODE-based dynamic propagation
    - Automated HTML/PDF report generation
    - Persistent caching with JSON serialization
    - Input validation with eligibility gates
    - Self-correcting DAG integrity checks

Architecture (Agentic AI):
    CRISPRSupervisor (master agent)
    ├── DataDiscoveryAgent — auto-finds all CRISPR files
    ├── ScreeningAgent — loads MAGeCK/BAGEL2/FluteMLE
    ├── PerturbSeqAgent — loads h5ad, RF model, signatures
    ├── TargetedAgent — loads cigar/indel editing data
    ├── MultiKnockoutAgent — 7-method ensemble (upgraded)
    ├── CombinationAgent — true epistasis + isobole synergy
    ├── SuperiorACEAgent — 15-stream scoring (upgraded)
    ├── SafetyAgent — tissue-specific + DepMap integration
    ├── ReportAgent — HTML/PDF/Excel generation
    └── QualityAgent — input validation + self-correction
"""

__version__ = "2.0.0"

from .supervisor import CRISPRSupervisor
from .data_discovery import DataDiscoveryAgent
from .screening_agent import ScreeningAgent
from .perturbseq_agent import PerturbSeqAgent
from .knockout_agent import MultiKnockoutAgent, KnockoutResult
from .combination_agent import CombinationAgent, CombinationResult
from .ace_agent import SuperiorACEAgent
from .safety_agent import SafetyAgent
from .quality_agent import QualityAgent

__all__ = [
    "CRISPRSupervisor",
    "DataDiscoveryAgent",
    "ScreeningAgent",
    "PerturbSeqAgent",
    "MultiKnockoutAgent",
    "KnockoutResult",
    "CombinationAgent",
    "CombinationResult",
    "SuperiorACEAgent",
    "SafetyAgent",
    "QualityAgent",
]
