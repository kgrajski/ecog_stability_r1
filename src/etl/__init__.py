"""
ETL (Extract, Transform, Load) module for unified ECoG task data.

This module provides a factory method design pattern for signal preprocessing
and feature extraction from ECoG data, supporting multiple task types (SRT, KRT, etc.).

Classes:
    UnifiedTaskETL: Main ETL orchestrator for all task types
    TrialData: Container for individual trial data
    BasePreprocessor: Abstract base class for signal preprocessing
    BaseFeatureExtractor: Abstract base class for feature extraction

Author: kag
Created: 2025-01-13
"""

from src.etl.base_etl import UnifiedTaskETL
from src.etl.trial_data import TrialData

# Backward compatibility alias
SyllableRepetitionETL = UnifiedTaskETL

__all__ = [
    "UnifiedTaskETL",
    "SyllableRepetitionETL",  # Backward compatibility
    "TrialData",
]
