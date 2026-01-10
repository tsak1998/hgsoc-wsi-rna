"""Model training and cross-validation pipelines."""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from typing import Tuple, Dict, Any
from ..core.exceptions import ModelError
from .regressors import RandomForestRegressor


class CrossValidationTrainer:
    """Cross-validation trainer with group-based splitting."""
    
    def __init__(
        self,
        model_class: type = RandomForestRegressor,
        n_splits: int = 5,
        random_state: int = 0,
        **model_params
    ):
        """
        Initialize CV trainer.
        
        Args:
            model_class: Model class to use
            n_splits: Number of CV folds
            random_state: Random seed
            **model_params: Parameters for model initialization
        """
        self.model_class = model_class
        self.n_splits = n_splits
        self.random_state = random_state
        self.model_params = model_params
        
        self.fold_models = []
        self.cv_splitter = GroupKFold(n_splits=n_splits)
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        verbose: bool = True
    ) -> np.ndarray:
        """
        Train model with cross-validation.
        
        Args:
            X: Features [n_samples, n_features]
            y: Targets [n_samples, n_targets]
            groups: Group labels for GroupKFold (e.g., patient IDs)
            verbose: Print progress
            
        Returns:
            Out-of-fold predictions [n_samples, n_targets]
        """
        if X.shape[0] != y.shape[0] or X.shape[0] != len(groups):
            raise ModelError(
                "X, y, and groups must have the same number of samples"
            )
        
        y_pred_oof = np.zeros_like(y)
        self.fold_models = []
        
        if verbose:
            print(f"Running {self.n_splits}-fold cross-validation...")
            print(f"  Samples: {X.shape[0]}")
            print(f"  Features: {X.shape[1]}")
            print(f"  Targets: {y.shape[1] if y.ndim > 1 else 1}")
            print(f"  Groups: {len(np.unique(groups))}")
        
        for fold_idx, (train_idx, val_idx) in enumerate(
            self.cv_splitter.split(X, y, groups=groups), 1
        ):
            if verbose:
                print(f"\nFold {fold_idx}/{self.n_splits}...")
                print(f"  Train samples: {len(train_idx)}")
                print(f"  Val samples: {len(val_idx)}")
            
            X_train, X_val = X[train_idx], X[val_idx]
            y_train = y[train_idx]
            
            # Initialize and train model
            model = self.model_class(
                random_state=self.random_state + fold_idx,
                **self.model_params
            )
            
            model.fit(X_train, y_train)
            
            # Predict on validation set
            y_pred_oof[val_idx] = model.predict(X_val)
            
            # Store model
            self.fold_models.append(model)
        
        if verbose:
            print("\nCross-validation complete!")
        
        return y_pred_oof
    
    def predict_average(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using average of all fold models.
        
        Args:
            X: Features [n_samples, n_features]
            
        Returns:
            Averaged predictions [n_samples, n_targets]
        """
        if not self.fold_models:
            raise ModelError("No models trained. Call train() first.")
        
        predictions = []
        for model in self.fold_models:
            predictions.append(model.predict(X))
        
        return np.mean(predictions, axis=0)


class RegressionPipeline:
    """Complete regression pipeline for gene expression prediction."""
    
    def __init__(
        self,
        model_class: type = RandomForestRegressor,
        n_splits: int = 5,
        random_state: int = 0,
        **model_params
    ):
        """
        Initialize regression pipeline.
        
        Args:
            model_class: Model class to use
            n_splits: Number of CV folds
            random_state: Random seed
            **model_params: Model hyperparameters
        """
        self.trainer = CrossValidationTrainer(
            model_class=model_class,
            n_splits=n_splits,
            random_state=random_state,
            **model_params
        )
        
        self.X = None
        self.y = None
        self.groups = None
        self.gene_names = None
        self.slide_ids = None
        self.y_pred_oof = None
    
    def load_data(
        self,
        embeddings_npz: Path,
        expression_csv: Path,
        id_col: str = "slide_id"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list, np.ndarray]:
        """
        Load and merge embeddings with expression data.
        
        Args:
            embeddings_npz: Path to embeddings file
            expression_csv: Path to expression data
            id_col: ID column to merge on
            
        Returns:
            Tuple of (X, y, groups, gene_names, slide_ids)
        """
        print("Loading embeddings...")
        data = np.load(embeddings_npz, allow_pickle=True)
        emb_slide_ids = data["slide_ids"]
        emb_patient_ids = data["patient_ids"]
        X_all = data["X"]
        
        print("Loading expression data...")
        expr_df = pd.read_csv(expression_csv)
        
        if id_col not in expr_df.columns:
            raise ModelError(f"Expression CSV missing column: {id_col}")
        
        expr_df = expr_df.set_index(id_col)
        
        # Merge
        emb_df = pd.DataFrame({
            "slide_id": emb_slide_ids,
            "patient_id": emb_patient_ids
        })
        emb_df["idx"] = np.arange(len(emb_df))
        
        merged = emb_df.merge(
            expr_df,
            left_on=id_col,
            right_index=True,
            how="inner"
        )
        
        if len(merged) == 0:
            raise ModelError(
                f"No matching samples between embeddings and "
                f"expression data on {id_col}"
            )
        
        print(f"Matched {len(merged)} samples")
        print(
            f"Dropped {len(emb_df) - len(merged)} embeddings and "
            f"{len(expr_df) - len(merged)} expression samples"
        )
        
        # Extract data
        indices = merged["idx"].values
        X = X_all[indices]
        
        gene_cols = [
            col for col in merged.columns
            if col not in ["slide_id", "patient_id", "idx"]
        ]
        y = merged[gene_cols].values.astype(float)
        groups = merged["patient_id"].values
        slide_ids = merged["slide_id"].values
        
        print(f"Features shape: {X.shape}")
        print(f"Targets shape: {y.shape}")
        print(f"Number of genes: {len(gene_cols)}")
        print(f"Number of unique patients: {len(np.unique(groups))}")
        
        return X, y, groups, gene_cols, slide_ids
    
    def train(
        self,
        embeddings_npz: Path,
        expression_csv: Path,
        id_col: str = "slide_id",
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Train the complete pipeline.
        
        Args:
            embeddings_npz: Path to embeddings file
            expression_csv: Path to expression data
            id_col: ID column to merge on
            verbose: Print progress
            
        Returns:
            Training summary dictionary
        """
        # Load data
        self.X, self.y, self.groups, self.gene_names, self.slide_ids = \
            self.load_data(embeddings_npz, expression_csv, id_col)
        
        # Train with CV
        self.y_pred_oof = self.trainer.train(
            self.X,
            self.y,
            self.groups,
            verbose=verbose
        )
        
        return {
            "n_samples": len(self.X),
            "n_features": self.X.shape[1],
            "n_genes": len(self.gene_names),
            "n_patients": len(np.unique(self.groups))
        }
    
    def get_predictions(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get out-of-fold predictions.
        
        Returns:
            Tuple of (y_true, y_pred)
        """
        if self.y is None or self.y_pred_oof is None:
            raise ModelError("No predictions available. Run train() first.")
        
        return self.y, self.y_pred_oof
    
    def get_data(self) -> Dict[str, Any]:
        """
        Get all training data and predictions.
        
        Returns:
            Dictionary with all data
        """
        return {
            "X": self.X,
            "y_true": self.y,
            "y_pred": self.y_pred_oof,
            "groups": self.groups,
            "gene_names": self.gene_names,
            "slide_ids": self.slide_ids
        }
