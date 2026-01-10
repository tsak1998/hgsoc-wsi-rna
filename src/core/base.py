"""Abstract base classes for the pipeline components."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np


class BaseProcessor(ABC):
    """Base class for all processing components."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize processor with configuration."""
        self.config = config or {}
        self._validate_config()
    
    def _validate_config(self) -> None:
        """Validate configuration parameters."""
        pass
    
    @abstractmethod
    def process(self, *args, **kwargs) -> Any:
        """Process data. Must be implemented by subclasses."""
        pass


class BaseLoader(ABC):
    """Base class for data loaders."""
    
    @abstractmethod
    def load(self, path: str, **kwargs) -> Any:
        """Load data from path."""
        pass
    
    @abstractmethod
    def validate(self, data: Any) -> bool:
        """Validate loaded data."""
        pass


class BaseAggregator(ABC):
    """Base class for feature aggregators."""
    
    @abstractmethod
    def aggregate(self, features: np.ndarray) -> np.ndarray:
        """Aggregate features from multiple samples."""
        pass
    
    def get_output_dim(self, input_dim: int) -> int:
        """Calculate output dimension given input dimension."""
        return input_dim


class BaseModel(ABC):
    """Base class for predictive models."""
    
    def __init__(self, **kwargs):
        """Initialize model with hyperparameters."""
        self.params = kwargs
        self.is_fitted = False
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BaseModel':
        """Train the model."""
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        pass
    
    def fit_predict(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit model and return predictions on training data."""
        self.fit(X, y)
        return self.predict(X)
