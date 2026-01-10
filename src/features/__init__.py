"""Feature aggregation and processing modules."""

from .aggregators import (
    StatisticalAggregator,
    MeanAggregator,
    AttentionAggregator,
    AggregatorFactory
)
from .processors import (
    FeatureExtractor,
    SlideEmbeddingProcessor
)

__all__ = [
    'StatisticalAggregator',
    'MeanAggregator',
    'AttentionAggregator',
    'AggregatorFactory',
    'FeatureExtractor',
    'SlideEmbeddingProcessor',
]
