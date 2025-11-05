"""
Feature extraction factory module.

This module provides factory methods for creating feature extractors
that operate on trial data to generate various feature representations.

Classes:
    BaseFeatureExtractor: Abstract base class
    EnvelopeExtractor: Time-domain envelope features per electrode
    SpatialExtractor: Spatial correlation features (when implemented)
    CorrelationExtractor: Cross-electrode correlation features (when implemented)

Functions:
    create_feature_extractor: Factory method to create extractor instances

Author: kag
Created: 2025-01-13
"""

from src.etl.feature_extractors.base_extractor import (
    BaseFeatureExtractor,
    create_feature_extractor,
    get_available_extractors,
)
from src.etl.feature_extractors.envelope_extractor import EnvelopeExtractor

__all__ = [
    "BaseFeatureExtractor",
    "EnvelopeExtractor",
    "create_feature_extractor",
    "get_available_extractors",
]
