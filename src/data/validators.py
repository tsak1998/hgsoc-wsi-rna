"""Data validation utilities."""

import pandas as pd
import numpy as np
from typing import List, Optional
from ..core.exceptions import ValidationError


class MetadataValidator:
    """Validator for metadata CSV files."""
    
    def __init__(self, required_columns: Optional[List[str]] = None):
        """
        Initialize metadata validator.
        
        Args:
            required_columns: List of required column names
        """
        self.required_columns = required_columns or ["slide_id", "patient_id"]
    
    def validate(self, df: pd.DataFrame) -> bool:
        """
        Validate metadata DataFrame.
        
        Args:
            df: Metadata DataFrame to validate
            
        Returns:
            True if valid
            
        Raises:
            ValidationError: If validation fails
        """
        # Check required columns
        missing_cols = set(self.required_columns) - set(df.columns)
        if missing_cols:
            raise ValidationError(
                f"Missing required columns: {missing_cols}"
            )
        
        # Check for empty DataFrame
        if len(df) == 0:
            raise ValidationError("Metadata DataFrame is empty")
        
        # Check for null values in required columns
        for col in self.required_columns:
            null_count = df[col].isnull().sum()
            if null_count > 0:
                raise ValidationError(
                    f"Column '{col}' contains {null_count} null values"
                )
        
        return True


class FeatureValidator:
    """Validator for feature arrays."""
    
    def __init__(
        self,
        min_tiles: int = 1,
        max_tiles: Optional[int] = None,
        expected_dim: Optional[int] = None
    ):
        """
        Initialize feature validator.
        
        Args:
            min_tiles: Minimum number of tiles required
            max_tiles: Maximum number of tiles allowed
            expected_dim: Expected feature dimension
        """
        self.min_tiles = min_tiles
        self.max_tiles = max_tiles
        self.expected_dim = expected_dim
    
    def validate(self, features: np.ndarray) -> bool:
        """
        Validate feature array.
        
        Args:
            features: Feature array to validate [n_tiles, feature_dim]
            
        Returns:
            True if valid
            
        Raises:
            ValidationError: If validation fails
        """
        # Check that it's a numpy array
        if not isinstance(features, np.ndarray):
            raise ValidationError(
                f"Expected numpy array, got {type(features)}"
            )
        
        # Check dimensionality
        if features.ndim != 2:
            raise ValidationError(
                f"Expected 2D array, got shape {features.shape}"
            )
        
        n_tiles, feature_dim = features.shape
        
        # Check number of tiles
        if n_tiles < self.min_tiles:
            raise ValidationError(
                f"Too few tiles: {n_tiles} < {self.min_tiles}"
            )
        
        if self.max_tiles is not None and n_tiles > self.max_tiles:
            raise ValidationError(
                f"Too many tiles: {n_tiles} > {self.max_tiles}"
            )
        
        # Check feature dimension
        if self.expected_dim is not None and feature_dim != self.expected_dim:
            raise ValidationError(
                f"Feature dimension mismatch: {feature_dim} != {self.expected_dim}"
            )
        
        # Check for NaN or Inf values
        if np.isnan(features).any():
            raise ValidationError("Features contain NaN values")
        
        if np.isinf(features).any():
            raise ValidationError("Features contain Inf values")
        
        return True


class ExpressionValidator:
    """Validator for gene expression data."""
    
    def __init__(
        self,
        id_column: str = "slide_id",
        min_genes: int = 1
    ):
        """
        Initialize expression validator.
        
        Args:
            id_column: Column name for sample IDs
            min_genes: Minimum number of genes required
        """
        self.id_column = id_column
        self.min_genes = min_genes
    
    def validate(self, df: pd.DataFrame) -> bool:
        """
        Validate expression DataFrame.
        
        Args:
            df: Expression DataFrame to validate
            
        Returns:
            True if valid
            
        Raises:
            ValidationError: If validation fails
        """
        # Check ID column exists
        if self.id_column not in df.columns:
            raise ValidationError(
                f"Missing ID column: '{self.id_column}'"
            )
        
        # Check for duplicate IDs
        duplicate_ids = df[self.id_column].duplicated().sum()
        if duplicate_ids > 0:
            raise ValidationError(
                f"Found {duplicate_ids} duplicate IDs in '{self.id_column}'"
            )
        
        # Get gene columns (all except ID column)
        gene_cols = [col for col in df.columns if col != self.id_column]
        
        # Check minimum number of genes
        if len(gene_cols) < self.min_genes:
            raise ValidationError(
                f"Too few genes: {len(gene_cols)} < {self.min_genes}"
            )
        
        # Check that gene values are numeric
        try:
            df[gene_cols].astype(float)
        except (ValueError, TypeError):
            raise ValidationError(
                "Gene expression values must be numeric"
            )
        
        # Check for NaN values
        nan_count = df[gene_cols].isnull().sum().sum()
        if nan_count > 0:
            raise ValidationError(
                f"Expression data contains {nan_count} NaN values"
            )
        
        return True
