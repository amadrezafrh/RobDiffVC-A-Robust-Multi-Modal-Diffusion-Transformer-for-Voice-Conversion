"""
Dataset preprocessing module for voice conversion.

This module provides dataset-specific preprocessing capabilities including
LibriTTS and custom datasets.
"""

from .base import DatasetPreprocessorBase
# Backward-compatible re-exports from new package layout
from .datasets.libritts import LibriTTSPreprocessor  # noqa: F401
from .datasets.custom import CustomPreprocessor  # noqa: F401

__all__ = ['DatasetPreprocessorBase', 'LibriTTSPreprocessor', 'CustomPreprocessor']
