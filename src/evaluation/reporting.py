"""Results reporting and output generation."""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional
from .metrics import PerGeneMetrics, MetricsCalculator


class ResultsReporter:
    """Generate and save evaluation results."""
    
    def __init__(self, output_dir: Path):
        """
        Initialize results reporter.
        
        Args:
            output_dir: Directory to save results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def save_gene_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        gene_names: list,
        filename: str = "gene_metrics.csv"
    ) -> pd.DataFrame:
        """
        Calculate and save per-gene metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            gene_names: List of gene names
            filename: Output filename
            
        Returns:
            DataFrame with metrics
        """
        metrics_df = PerGeneMetrics.calculate(y_true, y_pred, gene_names)
        
        output_path = self.output_dir / filename
        metrics_df.to_csv(output_path, index=False)
        
        print(f"Saved gene metrics to {output_path}")
        
        return metrics_df
    
    def save_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        gene_names: list,
        slide_ids: np.ndarray,
        patient_ids: np.ndarray,
        filename: str = "oof_predictions.npz"
    ) -> Path:
        """
        Save out-of-fold predictions.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            gene_names: List of gene names
            slide_ids: Slide identifiers
            patient_ids: Patient identifiers
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        output_path = self.output_dir / filename
        
        np.savez(
            output_path,
            y_true=y_true,
            y_pred=y_pred,
            gene_names=gene_names,
            slide_ids=slide_ids,
            patient_ids=patient_ids
        )
        
        print(f"Saved predictions to {output_path}")
        
        return output_path
    
    def save_summary(
        self,
        metrics_df: pd.DataFrame,
        additional_info: Optional[Dict[str, Any]] = None,
        filename: str = "summary.json"
    ) -> Dict[str, Any]:
        """
        Generate and save summary statistics.
        
        Args:
            metrics_df: DataFrame with per-gene metrics
            additional_info: Additional information to include
            filename: Output filename
            
        Returns:
            Summary dictionary
        """
        summary = MetricsCalculator.calculate_summary(metrics_df)
        
        if additional_info:
            summary.update(additional_info)
        
        output_path = self.output_dir / filename
        
        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2)
        
        print(f"Saved summary to {output_path}")
        
        return summary


class SummaryGenerator:
    """Generate comprehensive summary reports."""
    
    @staticmethod
    def print_summary(
        summary: Dict[str, Any],
        metrics_df: Optional[pd.DataFrame] = None
    ) -> None:
        """
        Print formatted summary to console.
        
        Args:
            summary: Summary dictionary
            metrics_df: Optional metrics DataFrame for top performers
        """
        print("\n" + "=" * 60)
        print("EVALUATION SUMMARY")
        print("=" * 60)
        
        # Dataset info
        if "n_samples" in summary:
            print("\nDataset:")
            print(f"  Samples: {summary['n_samples']}")
            print(f"  Genes: {summary.get('n_genes', 'N/A')}")
            if "n_patients" in summary:
                print(f"  Patients: {summary['n_patients']}")
        
        # Performance metrics
        print("\nPerformance Metrics:")
        print(f"  Mean Pearson r: {summary['mean_pearson_r']:.4f}")
        print(f"  Median Pearson r: {summary['median_pearson_r']:.4f}")
        print(f"  Std Pearson r: {summary.get('std_pearson_r', 0):.4f}")
        print(f"  Mean R²: {summary['mean_r2']:.4f}")
        print(f"  Median R²: {summary['median_r2']:.4f}")
        
        # Error metrics
        if "mean_rmse" in summary:
            print("\nError Metrics:")
            print(f"  Mean RMSE: {summary['mean_rmse']:.4f}")
            print(f"  Mean MAE: {summary['mean_mae']:.4f}")
        
        # Gene counts
        print("\nGene Performance:")
        print(f"  Genes with r > 0.5: {summary['n_genes_r_gt_0_5']}")
        print(f"  Genes with r > 0.3: {summary['n_genes_r_gt_0_3']}")
        n_genes_gt_01 = summary.get('n_genes_r_gt_0_1', 'N/A')
        print(f"  Genes with r > 0.1: {n_genes_gt_01}")
        n_genes_lt_0 = summary.get('n_genes_r_lt_0', 'N/A')
        print(f"  Genes with r < 0.0: {n_genes_lt_0}")
        
        # Top performers
        if metrics_df is not None:
            print("\nTop 10 Genes by Pearson r:")
            top_genes = metrics_df.nlargest(10, "pearson_r")
            for idx, row in top_genes.iterrows():
                print(f"  {row['gene']}: r={row['pearson_r']:.4f}, "
                      f"R²={row['r2']:.4f}")
        
        print("=" * 60 + "\n")
    
    @staticmethod
    def generate_report(
        output_dir: Path,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        gene_names: list,
        slide_ids: np.ndarray,
        patient_ids: np.ndarray,
        additional_info: Optional[Dict[str, Any]] = None,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Generate complete evaluation report.
        
        Args:
            output_dir: Directory to save results
            y_true: True values
            y_pred: Predicted values
            gene_names: List of gene names
            slide_ids: Slide identifiers
            patient_ids: Patient identifiers
            additional_info: Additional information
            verbose: Print summary
            
        Returns:
            Summary dictionary
        """
        reporter = ResultsReporter(output_dir)
        
        # Save gene metrics
        metrics_df = reporter.save_gene_metrics(
            y_true, y_pred, gene_names
        )
        
        # Save predictions
        reporter.save_predictions(
            y_true, y_pred, gene_names, slide_ids, patient_ids
        )
        
        # Save summary
        summary = reporter.save_summary(metrics_df, additional_info)
        
        # Print summary
        if verbose:
            SummaryGenerator.print_summary(summary, metrics_df)
        
        return summary
