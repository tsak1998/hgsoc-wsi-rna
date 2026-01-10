"""Feature aggregation strategies for tile-level to slide-level."""

import numpy as np
from ..core.base import BaseAggregator
from ..core.exceptions import FeatureError


class StatisticalAggregator(BaseAggregator):
    """Aggregate using statistical measures (mean, std, min, max)."""
    
    def __init__(self, use_mean: bool = True, use_std: bool = True,
                 use_min: bool = True, use_max: bool = True):
        """
        Initialize statistical aggregator.
        
        Args:
            use_mean: Include mean statistics
            use_std: Include standard deviation
            use_min: Include minimum values
            use_max: Include maximum values
        """
        self.use_mean = use_mean
        self.use_std = use_std
        self.use_min = use_min
        self.use_max = use_max
        
        if not any([use_mean, use_std, use_min, use_max]):
            raise ValueError("At least one statistic must be enabled")
    
    def aggregate(self, features: np.ndarray) -> np.ndarray:
        """
        Aggregate tile features to slide embedding.
        
        Args:
            features: Tile-level features [n_tiles, feature_dim]
            
        Returns:
            Slide-level embedding [aggregated_dim]
        """
        if features.ndim != 2:
            raise FeatureError(
                f"Expected 2D array, got shape {features.shape}"
            )
        
        if features.shape[0] == 0:
            raise FeatureError("Cannot aggregate empty feature array")
        
        stats = []
        
        if self.use_mean:
            stats.append(np.mean(features, axis=0))
        
        if self.use_std:
            stats.append(np.std(features, axis=0))
        
        if self.use_min:
            stats.append(np.min(features, axis=0))
        
        if self.use_max:
            stats.append(np.max(features, axis=0))
        
        return np.concatenate(stats)
    
    def get_output_dim(self, input_dim: int) -> int:
        """Calculate output dimension."""
        multiplier = sum([
            self.use_mean,
            self.use_std,
            self.use_min,
            self.use_max
        ])
        return input_dim * multiplier


class MeanAggregator(BaseAggregator):
    """Simple mean pooling aggregator."""
    
    def aggregate(self, features: np.ndarray) -> np.ndarray:
        """
        Aggregate using mean pooling.
        
        Args:
            features: Tile-level features [n_tiles, feature_dim]
            
        Returns:
            Mean-pooled embedding [feature_dim]
        """
        if features.ndim != 2:
            raise FeatureError(
                f"Expected 2D array, got shape {features.shape}"
            )
        
        return np.mean(features, axis=0)
    
    def get_output_dim(self, input_dim: int) -> int:
        """Output dimension same as input for mean pooling."""
        return input_dim


class AttentionAggregator(BaseAggregator):
    """
    Attention-based aggregation using feature variance as attention weights.
    """
    
    def __init__(self, temperature: float = 1.0):
        """
        Initialize attention aggregator.
        
        Args:
            temperature: Temperature parameter for softmax
        """
        self.temperature = temperature
    
    def aggregate(self, features: np.ndarray) -> np.ndarray:
        """
        Aggregate using attention mechanism.
        
        Args:
            features: Tile-level features [n_tiles, feature_dim]
            
        Returns:
            Attention-weighted embedding [feature_dim]
        """
        if features.ndim != 2:
            raise FeatureError(
                f"Expected 2D array, got shape {features.shape}"
            )
        
        n_tiles = features.shape[0]
        
        if n_tiles == 1:
            return features[0]
        
        # Compute attention scores based on L2 norm of each tile
        norms = np.linalg.norm(features, axis=1)
        
        # Apply temperature and softmax
        attention = np.exp(norms / self.temperature)
        attention = attention / np.sum(attention)
        
        # Weighted sum
        weighted = features.T @ attention  # [feature_dim, n_tiles] @ [n_tiles]
        
        return weighted
    
    def get_output_dim(self, input_dim: int) -> int:
        """Output dimension same as input for attention."""
        return input_dim


class AggregatorFactory:
    """Factory for creating feature aggregators."""
    
    @staticmethod
    def create(
        strategy: str = "statistical",
        **kwargs
    ) -> BaseAggregator:
        """
        Create aggregator based on strategy.
        
        Args:
            strategy: Aggregation strategy ('statistical', 'mean', 'attention')
            **kwargs: Additional arguments for the aggregator
            
        Returns:
            Initialized aggregator instance
        """
        strategies = {
            "statistical": StatisticalAggregator,
            "mean": MeanAggregator,
            "attention": AttentionAggregator,
        }
        
        if strategy not in strategies:
            raise ValueError(
                f"Unknown strategy '{strategy}'. "
                f"Choose from: {list(strategies.keys())}"
            )
        
        return strategies[strategy](**kwargs)
