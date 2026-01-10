"""Regression model wrappers."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor as SKRandomForest
from sklearn.preprocessing import StandardScaler
from typing import Optional
from ..core.base import BaseModel
from ..core.exceptions import ModelError


class RandomForestRegressor(BaseModel):
    """Random Forest regression model wrapper."""
    
    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: Optional[int] = 30,
        min_samples_leaf: int = 2,
        bootstrap: bool = True,
        max_features: str = "sqrt",
        random_state: int = 0,
        n_jobs: int = -1,
        **kwargs
    ):
        """
        Initialize Random Forest regressor.
        
        Args:
            n_estimators: Number of trees
            max_depth: Maximum tree depth
            min_samples_leaf: Minimum samples per leaf
            bootstrap: Whether to bootstrap samples
            max_features: Number of features for best split
            random_state: Random seed
            n_jobs: Number of parallel jobs
        """
        super().__init__(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            bootstrap=bootstrap,
            max_features=max_features,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs
        )
        self.model = None
        self.scaler = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForestRegressor':
        """
        Train the Random Forest model.
        
        Args:
            X: Features [n_samples, n_features]
            y: Targets [n_samples, n_targets]
            
        Returns:
            Self
        """
        if X.shape[0] != y.shape[0]:
            raise ModelError(
                f"X and y have different sample counts: "
                f"{X.shape[0]} vs {y.shape[0]}"
            )
        
        # Initialize and fit scaler
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Initialize and fit model
        self.model = SKRandomForest(
            n_estimators=self.params['n_estimators'],
            max_depth=self.params['max_depth'],
            min_samples_leaf=self.params['min_samples_leaf'],
            bootstrap=self.params['bootstrap'],
            max_features=self.params['max_features'],
            random_state=self.params['random_state'],
            n_jobs=self.params['n_jobs'],
            verbose=0
        )
        
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Features [n_samples, n_features]
            
        Returns:
            Predictions [n_samples, n_targets]
        """
        if not self.is_fitted or self.model is None or self.scaler is None:
            raise ModelError("Model must be fitted before prediction")
        
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)


class MultiOutputRegressor(BaseModel):
    """
    Multi-output regression with per-target models.
    
    Trains separate models for each output target.
    """
    
    def __init__(
        self,
        base_estimator: Optional[BaseModel] = None,
        **base_params
    ):
        """
        Initialize multi-output regressor.
        
        Args:
            base_estimator: Base model class to use
            **base_params: Parameters for base estimator
        """
        super().__init__(**base_params)
        self.base_estimator = base_estimator or RandomForestRegressor
        self.models = []
        self.n_targets = 0
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'MultiOutputRegressor':
        """
        Train models for each output.
        
        Args:
            X: Features [n_samples, n_features]
            y: Targets [n_samples, n_targets]
            
        Returns:
            Self
        """
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        
        self.n_targets = y.shape[1]
        self.models = []
        
        # Train model for each target
        for i in range(self.n_targets):
            model = self.base_estimator(**self.params)
            model.fit(X, y[:, i])
            self.models.append(model)
        
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions for all outputs.
        
        Args:
            X: Features [n_samples, n_features]
            
        Returns:
            Predictions [n_samples, n_targets]
        """
        if not self.is_fitted:
            raise ModelError("Model must be fitted before prediction")
        
        predictions = []
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        return np.column_stack(predictions)
