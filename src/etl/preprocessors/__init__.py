"""
Signal preprocessing factory module.

This module provides factory methods for creating signal preprocessors
that operate on individual electrode time series data.

Classes:
    BasePreprocessor: Abstract base class
    BasicPreprocessor: Zero-mean and basic filtering
    NotchFilterPreprocessor: Cascade notch filters for power line noise removal
    HighGammaPreprocessor: High-gamma band-pass and 120Hz notch filtering (Angrick et al.)
    AdvancedPreprocessor: Z-score normalization and advanced filtering

Functions:
    create_preprocessor: Factory method to create preprocessor instances

Author: kag
Created: 2025-01-13
"""

from src.etl.preprocessors.base_preprocessor import (
    BasePreprocessor,
    create_preprocessor,
    get_available_preprocessors,
)
from src.etl.preprocessors.basic_preprocessor import BasicPreprocessor
from src.etl.preprocessors.high_gamma_preprocessor import HighGammaPreprocessor
from src.etl.preprocessors.low_gamma_preprocessor import LowGammaPreprocessor
from src.etl.preprocessors.notch_filter_preprocessor import NotchFilterPreprocessor

__all__ = [
    "BasePreprocessor",
    "BasicPreprocessor",
    "NotchFilterPreprocessor",
    "HighGammaPreprocessor",
    "LowGammaPreprocessor",
    "create_preprocessor",
    "get_available_preprocessors",
]
