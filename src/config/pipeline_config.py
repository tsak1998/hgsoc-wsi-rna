"""Pipeline configuration classes and utilities."""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import json
from pathlib import Path


@dataclass
class AggregationConfig:
    """Configuration for feature aggregation."""
    
    strategy: str = "statistical"
    use_mean: bool = True
    use_std: bool = True
    use_min: bool = True
    use_max: bool = True
    attention_temperature: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "strategy": self.strategy,
            "use_mean": self.use_mean,
            "use_std": self.use_std,
            "use_min": self.use_min,
            "use_max": self.use_max,
            "attention_temperature": self.attention_temperature
        }


@dataclass
class ModelConfig:
    """Configuration for regression model."""
    
    model_type: str = "random_forest"
    n_splits: int = 5
    random_state: int = 0
    
    # Random Forest hyperparameters
    n_estimators: int = 500
    max_depth: Optional[int] = 30
    min_samples_leaf: int = 2
    bootstrap: bool = True
    max_features: str = "sqrt"
    n_jobs: int = -1
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_type": self.model_type,
            "n_splits": self.n_splits,
            "random_state": self.random_state,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "bootstrap": self.bootstrap,
            "max_features": self.max_features,
            "n_jobs": self.n_jobs
        }


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""
    
    # Data paths
    features_dir: Optional[str] = None
    metadata_csv: Optional[str] = None
    expression_csv: Optional[str] = None
    output_dir: str = "./output"
    
    # Feature settings
    feature_ext: str = "auto"
    dataset_key: str = "features"
    
    # ID column for merging
    id_col: str = "slide_id"
    
    # Sub-configurations
    aggregation: AggregationConfig = field(default_factory=AggregationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "features_dir": self.features_dir,
            "metadata_csv": self.metadata_csv,
            "expression_csv": self.expression_csv,
            "output_dir": self.output_dir,
            "feature_ext": self.feature_ext,
            "dataset_key": self.dataset_key,
            "id_col": self.id_col,
            "aggregation": self.aggregation.to_dict(),
            "model": self.model.to_dict()
        }
    
    def save(self, filepath: Path) -> None:
        """Save configuration to JSON file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, filepath: Path) -> 'PipelineConfig':
        """Load configuration from JSON file."""
        with open(filepath, "r") as f:
            config_dict = json.load(f)
        
        # Parse sub-configs
        if "aggregation" in config_dict:
            config_dict["aggregation"] = AggregationConfig(
                **config_dict["aggregation"]
            )
        
        if "model" in config_dict:
            config_dict["model"] = ModelConfig(**config_dict["model"])
        
        return cls(**config_dict)


def get_default_config() -> PipelineConfig:
    """
    Get default pipeline configuration.
    
    Returns:
        Default PipelineConfig instance
    """
    return PipelineConfig(
        aggregation=AggregationConfig(
            strategy="statistical",
            use_mean=True,
            use_std=True,
            use_min=True,
            use_max=True
        ),
        model=ModelConfig(
            n_splits=5,
            n_estimators=500,
            max_depth=30,
            min_samples_leaf=2,
            bootstrap=True,
            max_features="sqrt"
        )
    )
