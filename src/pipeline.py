"""Refactored pipeline with object-oriented architecture."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

from .features.processors import SlideEmbeddingProcessor
from .features.aggregators import AggregatorFactory
from .models.trainers import RegressionPipeline
from .models.regressors import RandomForestRegressor
from .evaluation.reporting import SummaryGenerator


def aggregate_slide_features(
    features_dir: str,
    metadata_csv: str,
    out_dir: str,
    feature_ext: str = "auto",
    dataset_key: str = "features",
    aggregation_strategy: str = "statistical"
) -> None:
    """
    Aggregate tile-level features to slide-level embeddings.
    
    Uses object-oriented architecture with specialized processors.
    
    Args:
        features_dir: Directory containing feature files
        metadata_csv: CSV with slide_id, patient_id columns
        out_dir: Output directory for aggregated embeddings
        feature_ext: Feature file format
        dataset_key: H5 dataset key
        aggregation_strategy: Aggregation method
        
    Outputs:
        - slide_embeddings.npz
        - manifest.csv
    """
    features_dir = Path(features_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    print(f"Loading metadata from {metadata_csv}...")
    metadata = pd.read_csv(metadata_csv)
    
    # Create aggregator
    aggregator = AggregatorFactory.create(aggregation_strategy)
    
    # Create processor
    processor = SlideEmbeddingProcessor(
        features_dir=features_dir,
        aggregator=aggregator,
        feature_ext=feature_ext,
        dataset_key=dataset_key
    )
    
    # Process all slides
    embeddings, slide_ids, patient_ids, manifest_df = processor.process(
        metadata=metadata,
        verbose=True
    )
    
    # Save aggregated embeddings
    feature_dim = manifest_df["feature_dim"].iloc[0]
    slide_dim = embeddings.shape[1]
    
    np.savez(
        out_dir / "slide_embeddings.npz",
        slide_ids=slide_ids,
        patient_ids=patient_ids,
        X=embeddings,
        feature_dim=feature_dim,
        slide_dim=slide_dim
    )
    
    # Save manifest
    manifest_df.to_csv(out_dir / "manifest.csv", index=False)
    
    print("\nAggregation complete!")
    print(f"  Slides processed: {len(slide_ids)}")
    print(f"  Feature dimension: {feature_dim}")
    print(f"  Slide dimension: {slide_dim}")
    print(f"  Output: {out_dir}")


def train_regression(
    embeddings_npz: str,
    expression_csv: str,
    out_dir: str,
    id_col: str = "slide_id",
    n_splits: int = 5,
    seed: int = 0,
    n_estimators: int = 500,
    max_depth: Optional[int] = 30,
    min_samples_leaf: int = 2,
    bootstrap: bool = True,
    max_features: str = "sqrt"
) -> None:
    """
    Train multi-output Random Forest regression with patient-level CV.
    
    Uses object-oriented architecture with specialized trainers and evaluators.
    
    Args:
        embeddings_npz: Path to slide_embeddings.npz from aggregation
        expression_csv: Path to expression matrix CSV
        out_dir: Output directory
        id_col: Column name for sample IDs ('slide_id' or 'patient_id')
        n_splits: Number of CV folds
        seed: Random seed
        n_estimators: Number of trees in Random Forest
        max_depth: Maximum tree depth
        min_samples_leaf: Minimum samples per leaf
        bootstrap: Bootstrap samples when building trees
        max_features: Number of features for best split
        
    Outputs:
        - gene_metrics.csv
        - summary.json
        - oof_predictions.npz
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Create regression pipeline
    pipeline = RegressionPipeline(
        model_class=RandomForestRegressor,
        n_splits=n_splits,
        random_state=seed,
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        bootstrap=bootstrap,
        max_features=max_features
    )
    
    # Train model
    print("\n" + "=" * 60)
    print("TRAINING REGRESSION MODEL")
    print("=" * 60 + "\n")
    
    train_info = pipeline.train(
        embeddings_npz=Path(embeddings_npz),
        expression_csv=Path(expression_csv),
        id_col=id_col,
        verbose=True
    )
    
    # Get results
    data = pipeline.get_data()
    
    # Generate comprehensive report
    print("\n" + "=" * 60)
    print("GENERATING EVALUATION REPORT")
    print("=" * 60 + "\n")
    
    SummaryGenerator.generate_report(
        output_dir=out_dir,
        y_true=data["y_true"],
        y_pred=data["y_pred"],
        gene_names=data["gene_names"],
        slide_ids=data["slide_ids"],
        patient_ids=data["groups"],
        additional_info={
            "n_samples": train_info["n_samples"],
            "n_features": train_info["n_features"],
            "n_patients": train_info["n_patients"]
        },
        verbose=True
    )
    
    print(f"\nResults saved to {out_dir}")


# Backward compatibility: keep original function signatures
def load_feature_file(filepath, feature_ext="auto", dataset_key="features"):
    """
    Legacy function for backward compatibility.
    
    Load tile-level features from various file formats.
    
    Args:
        filepath: Path to feature file
        feature_ext: File extension hint ('auto', 'h5', 'pt', 'npy')
        dataset_key: For H5 files, which dataset to load
        
    Returns:
        numpy array of shape [n_tiles, d]
    """
    from .data.loaders import FeatureLoader
    
    filepath = Path(filepath)
    
    if feature_ext == "auto":
        feature_ext = filepath.suffix.lstrip(".")
    
    loader = FeatureLoader(dataset_key=dataset_key)
    return loader.load(filepath)
