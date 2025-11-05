"""
Base feature extractor class and factory method for feature extraction.

This module defines the abstract base class for feature extractors
and provides a factory method to create specific extractor instances.

Author: kag
Created: 2025-01-13
"""

from abc import ABC, abstractmethod
from typing import Dict, Type

from src.etl.trial_data import TrialData


class BaseFeatureExtractor(ABC):
    """
    Abstract base class for feature extraction methods.

    All feature extractors operate on TrialData objects and return
    new TrialData objects with extracted features.
    """

    def __init__(self, **kwargs):
        """
        Initialize feature extractor with configuration parameters.

        Args:
            **kwargs: Extractor-specific configuration parameters
        """
        self.config = kwargs
        self.name = self.__class__.__name__.lower().replace("extractor", "")

    @abstractmethod
    def extract_features(self, trial_data: TrialData) -> TrialData:
        """
        Extract features from trial data.

        Args:
            trial_data: Input TrialData object with signal data

        Returns:
            New TrialData object with extracted features
        """
        pass

    @abstractmethod
    def get_feature_type(self) -> str:
        """
        Get the feature type name for this extractor.

        Returns:
            String identifier for the feature type
        """
        pass

    def get_description(self) -> str:
        """
        Get human-readable description of the feature extraction method.

        Returns:
            String description of the feature extraction method
        """
        return f"{self.__class__.__name__} with config: {self.config}"

    def __repr__(self) -> str:
        """String representation of the feature extractor."""
        return f"{self.__class__.__name__}({self.config})"


# Registry for available feature extractors
_EXTRACTOR_REGISTRY: Dict[str, Type[BaseFeatureExtractor]] = {}


def register_feature_extractor(name: str):
    """
    Decorator to register a feature extractor class.

    Args:
        name: Name to register the extractor under

    Returns:
        Decorator function
    """

    def decorator(cls: Type[BaseFeatureExtractor]):
        _EXTRACTOR_REGISTRY[name] = cls
        return cls

    return decorator


def create_feature_extractor(method_name: str, **kwargs) -> BaseFeatureExtractor:
    """
    Factory method to create feature extractor instances.

    Args:
        method_name: Name of the feature extraction method to create
        **kwargs: Configuration parameters for the extractor

    Returns:
        Instance of the requested feature extractor

    Raises:
        ValueError: If the method_name is not registered
    """
    if method_name not in _EXTRACTOR_REGISTRY:
        available_methods = list(_EXTRACTOR_REGISTRY.keys())
        raise ValueError(
            f"Unknown feature extraction method '{method_name}'. "
            f"Available methods: {available_methods}"
        )

    extractor_class = _EXTRACTOR_REGISTRY[method_name]
    return extractor_class(**kwargs)


def get_available_extractors() -> list:
    """
    Get list of available feature extractor method names.

    Returns:
        List of registered extractor names
    """
    return list(_EXTRACTOR_REGISTRY.keys())
