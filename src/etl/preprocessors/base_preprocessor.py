"""
Base preprocessor class and factory method for signal preprocessing.

This module defines the abstract base class for signal preprocessors
and provides a factory method to create specific preprocessor instances.

Author: kag
Created: 2025-01-13
"""

from abc import ABC, abstractmethod
from typing import Dict, Type

import numpy as np


class BasePreprocessor(ABC):
    """
    Abstract base class for signal preprocessing methods.

    All preprocessors operate on individual electrode time series data
    (1D numpy arrays) and return preprocessed 1D arrays of the same length.
    """

    def __init__(self, **kwargs):
        """
        Initialize preprocessor with configuration parameters.

        Args:
            **kwargs: Preprocessor-specific configuration parameters
        """
        self.config = kwargs
        self.name = self.__class__.__name__.lower().replace("preprocessor", "")

    @abstractmethod
    def preprocess(self, signal: np.ndarray, sampling_rate: int = 1000) -> np.ndarray:
        """
        Preprocess a single electrode's signal data.

        Args:
            signal: 1D numpy array of signal data for single electrode
            sampling_rate: Sampling rate in Hz

        Returns:
            Preprocessed 1D numpy array of same length as input
        """
        pass

    def preprocess_multi_channel(
        self, signal_data: np.ndarray, sampling_rate: int = 1000
    ) -> np.ndarray:
        """
        Preprocess multi-channel signal data.

        Args:
            signal_data: 2D numpy array with shape (n_channels, n_timepoints)
            sampling_rate: Sampling rate in Hz

        Returns:
            Preprocessed 2D numpy array of same shape as input
        """
        n_channels, n_timepoints = signal_data.shape
        preprocessed_data = np.zeros_like(signal_data)

        for channel_idx in range(n_channels):
            preprocessed_data[channel_idx, :] = self.preprocess(
                signal_data[channel_idx, :], sampling_rate
            )

        return preprocessed_data

    def get_description(self) -> str:
        """
        Get human-readable description of the preprocessing method.

        Returns:
            String description of the preprocessing method
        """
        return f"{self.__class__.__name__} with config: {self.config}"

    def __repr__(self) -> str:
        """String representation of the preprocessor."""
        return f"{self.__class__.__name__}({self.config})"


# Registry for available preprocessors
_PREPROCESSOR_REGISTRY: Dict[str, Type[BasePreprocessor]] = {}


def register_preprocessor(name: str):
    """
    Decorator to register a preprocessor class.

    Args:
        name: Name to register the preprocessor under

    Returns:
        Decorator function
    """

    def decorator(cls: Type[BasePreprocessor]):
        _PREPROCESSOR_REGISTRY[name] = cls
        return cls

    return decorator


def create_preprocessor(method_name: str, **kwargs) -> BasePreprocessor:
    """
    Factory method to create preprocessor instances.

    Args:
        method_name: Name of the preprocessing method to create
        **kwargs: Configuration parameters for the preprocessor

    Returns:
        Instance of the requested preprocessor

    Raises:
        ValueError: If the method_name is not registered
    """
    if method_name not in _PREPROCESSOR_REGISTRY:
        available_methods = list(_PREPROCESSOR_REGISTRY.keys())
        raise ValueError(
            f"Unknown preprocessing method '{method_name}'. "
            f"Available methods: {available_methods}"
        )

    preprocessor_class = _PREPROCESSOR_REGISTRY[method_name]
    return preprocessor_class(**kwargs)


def get_available_preprocessors() -> list:
    """
    Get list of available preprocessor method names.

    Returns:
        List of registered preprocessor names
    """
    return list(_PREPROCESSOR_REGISTRY.keys())
