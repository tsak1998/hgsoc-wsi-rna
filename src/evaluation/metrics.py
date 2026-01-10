"""Evaluation metrics for regression tasks."""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class RegressionMetrics:
    """Container for regression metrics."""
    
    pearson_r: float
    r2: float
    mse: float
    rmse: float
    mae: float
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "pearson_r": self.pearson_r,
            "r2": self.r2,
            "mse": self.mse,
            "rmse": self.rmse,
            "mae": self.mae
        }


class PerGeneMetrics:
    """Calculate metrics for each gene independently."""
    
    @staticmethod
    def calculate(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        gene_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Calculate per-gene metrics.
        
        Args:
            y_true: True values [n_samples, n_genes]
            y_pred: Predicted values [n_samples, n_genes]
            gene_names: List of gene names
            
        Returns:
            DataFrame with metrics for each gene
        """
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"Shape mismatch: y_true {y_true.shape} vs "
                f"y_pred {y_pred.shape}"
            )
        
        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)
            y_pred = y_pred.reshape(-1, 1)
        
        n_genes = y_true.shape[1]
        
        if gene_names is None:
            gene_names = [f"gene_{i}" for i in range(n_genes)]
        
        metrics_list = []
        
        for i in range(n_genes):
            y_true_gene = y_true[:, i]
            y_pred_gene = y_pred[:, i]
            
            # Pearson correlation
            pearson = np.corrcoef(y_true_gene, y_pred_gene)[0, 1]
            
            # R²
            r2 = r2_score(y_true_gene, y_pred_gene)
            
            # MSE and RMSE
            mse = mean_squared_error(y_true_gene, y_pred_gene)
            rmse = np.sqrt(mse)
            
            # MAE
            mae = mean_absolute_error(y_true_gene, y_pred_gene)
            
            metrics_list.append({
                "gene": gene_names[i],
                "pearson_r": pearson,
                "r2": r2,
                "mse": mse,
                "rmse": rmse,
                "mae": mae
            })
        
        return pd.DataFrame(metrics_list)


class MetricsCalculator:
    """Calculate comprehensive regression metrics."""
    
    @staticmethod
    def calculate_single(
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> RegressionMetrics:
        """
        Calculate metrics for a single output.
        
        Args:
            y_true: True values [n_samples]
            y_pred: Predicted values [n_samples]
            
        Returns:
            RegressionMetrics object
        """
        # Pearson correlation
        pearson = np.corrcoef(y_true, y_pred)[0, 1]
        
        # R²
        r2 = r2_score(y_true, y_pred)
        
        # MSE and RMSE
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        # MAE
        mae = mean_absolute_error(y_true, y_pred)
        
        return RegressionMetrics(
            pearson_r=pearson,
            r2=r2,
            mse=mse,
            rmse=rmse,
            mae=mae
        )
    
    @staticmethod
    def calculate_summary(
        metrics_df: pd.DataFrame
    ) -> Dict[str, float]:
        """
        Calculate summary statistics from per-gene metrics.
        
        Args:
            metrics_df: DataFrame with per-gene metrics
            
        Returns:
            Dictionary of summary statistics
        """
        summary = {
            # Pearson r statistics
            "mean_pearson_r": float(metrics_df["pearson_r"].mean()),
            "median_pearson_r": float(metrics_df["pearson_r"].median()),
            "std_pearson_r": float(metrics_df["pearson_r"].std()),
            "min_pearson_r": float(metrics_df["pearson_r"].min()),
            "max_pearson_r": float(metrics_df["pearson_r"].max()),
            
            # R² statistics
            "mean_r2": float(metrics_df["r2"].mean()),
            "median_r2": float(metrics_df["r2"].median()),
            "std_r2": float(metrics_df["r2"].std()),
            
            # Error statistics
            "mean_rmse": float(metrics_df["rmse"].mean()),
            "median_rmse": float(metrics_df["rmse"].median()),
            "mean_mae": float(metrics_df["mae"].mean()),
            "median_mae": float(metrics_df["mae"].median()),
            
            # Count statistics
            "n_genes_r_gt_0_5": int((metrics_df["pearson_r"] > 0.5).sum()),
            "n_genes_r_gt_0_3": int((metrics_df["pearson_r"] > 0.3).sum()),
            "n_genes_r_gt_0_1": int((metrics_df["pearson_r"] > 0.1).sum()),
            "n_genes_r_lt_0": int((metrics_df["pearson_r"] < 0.0).sum()),
            
            # Total genes
            "n_genes": len(metrics_df)
        }
        
        return summary
    
    @staticmethod
    def calculate_percentiles(
        metrics_df: pd.DataFrame,
        percentiles: List[int] = [25, 50, 75, 90, 95, 99]
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate percentiles for each metric.
        
        Args:
            metrics_df: DataFrame with per-gene metrics
            percentiles: List of percentile values
            
        Returns:
            Dictionary of percentile statistics
        """
        metric_cols = ["pearson_r", "r2", "rmse", "mae"]
        
        percentile_stats = {}
        
        for metric in metric_cols:
            if metric in metrics_df.columns:
                percentile_stats[metric] = {}
                for p in percentiles:
                    value = np.percentile(metrics_df[metric], p)
                    percentile_stats[metric][f"p{p}"] = float(value)
        
        return percentile_stats
