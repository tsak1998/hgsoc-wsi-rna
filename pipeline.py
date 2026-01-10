"""Core aggregation and regression pipeline logic."""

import numpy as np
import pandas as pd
import h5py
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import json


def load_feature_file(filepath, feature_ext="auto", dataset_key="features"):
    """
    Load tile-level features from various file formats.
    
    Args:
        filepath: Path to feature file
        feature_ext: File extension hint ('auto', 'h5', 'pt', 'npy')
        dataset_key: For H5 files, which dataset to load
        
    Returns:
        numpy array of shape [n_tiles, d]
    """
    filepath = Path(filepath)
    
    if feature_ext == "auto":
        feature_ext = filepath.suffix.lstrip(".")
    
    if feature_ext == "h5":
        with h5py.File(filepath, "r") as f:
            if dataset_key not in f:
                raise KeyError(f"Dataset '{dataset_key}' not found in {filepath}")
            features = f[dataset_key][()]
    elif feature_ext == "pt":
        try:
            import torch
            data = torch.load(filepath, map_location="cpu")
            if isinstance(data, torch.Tensor):
                features = data.numpy()
            else:
                features = data
        except ImportError:
            raise ImportError("PyTorch not installed. Install with: pip install torch")
    elif feature_ext == "npy":
        features = np.load(filepath)
    elif feature_ext == "npz":
        data = np.load(filepath)
        # Try common keys
        if "features" in data:
            features = data["features"]
        elif "arr_0" in data:
            features = data["arr_0"]
        else:
            raise KeyError(f"No recognizable key in .npz file: {filepath}")
    else:
        raise ValueError(f"Unsupported feature extension: {feature_ext}")
    
    if not isinstance(features, np.ndarray):
        features = np.array(features)
    
    return features


def aggregate_slide_features(
    features_dir,
    metadata_csv,
    out_dir,
    feature_ext="auto",
    dataset_key="features"
):
    """
    Aggregate tile-level features to slide-level embeddings.
    
    Computes mean, std, min, max per feature dimension and concatenates.
    
    Args:
        features_dir: Directory containing feature files
        metadata_csv: CSV with slide_id, patient_id columns
        out_dir: Output directory for aggregated embeddings
        feature_ext: Feature file format
        dataset_key: H5 dataset key
        
    Outputs:
        - slide_embeddings.npz
        - manifest.csv
    """
    features_dir = Path(features_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    metadata = pd.read_csv(metadata_csv)
    required_cols = ["slide_id", "patient_id"]
    for col in required_cols:
        if col not in metadata.columns:
            raise ValueError(f"Metadata CSV must contain column: {col}")
    
    slide_ids = []
    patient_ids = []
    embeddings = []
    manifest_data = []
    
    print(f"Processing {len(metadata)} slides...")
    
    for idx, row in metadata.iterrows():
        slide_id = row["slide_id"]
        patient_id = row["patient_id"]
        
        # Determine feature filename
        if "feature_file" in metadata.columns and pd.notna(row["feature_file"]):
            feature_file = features_dir / row["feature_file"]
        else:
            # Try common extensions
            for ext in ["h5", "pt", "npy", "npz"]:
                candidate = features_dir / f"{slide_id}.{ext}"
                if candidate.exists():
                    feature_file = candidate
                    break
            else:
                print(f"Warning: Feature file not found for slide {slide_id}, skipping")
                continue
        
        # Load tile features
        try:
            tile_features = load_feature_file(feature_file, feature_ext, dataset_key)
        except Exception as e:
            print(f"Error loading {feature_file}: {e}, skipping")
            continue
        
        if len(tile_features.shape) != 2:
            print(f"Warning: Expected 2D array, got shape {tile_features.shape} for {slide_id}, skipping")
            continue
        
        n_tiles, d = tile_features.shape
        
        # Compute statistics per feature dimension
        mean_feats = np.mean(tile_features, axis=0)
        std_feats = np.std(tile_features, axis=0)
        min_feats = np.min(tile_features, axis=0)
        max_feats = np.max(tile_features, axis=0)
        
        # Concatenate into slide embedding
        slide_emb = np.concatenate([mean_feats, std_feats, min_feats, max_feats])
        
        slide_ids.append(slide_id)
        patient_ids.append(patient_id)
        embeddings.append(slide_emb)
        
        manifest_data.append({
            "slide_id": slide_id,
            "patient_id": patient_id,
            "n_tiles": n_tiles,
            "feature_dim": d,
            "slide_dim": len(slide_emb),
            "feature_file": str(feature_file.relative_to(features_dir))
        })
        
        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(metadata)} slides")
    
    # Save aggregated embeddings
    embeddings = np.array(embeddings)
    slide_ids = np.array(slide_ids)
    patient_ids = np.array(patient_ids)
    
    np.savez(
        out_dir / "slide_embeddings.npz",
        slide_ids=slide_ids,
        patient_ids=patient_ids,
        X=embeddings,
        feature_dim=d,
        slide_dim=embeddings.shape[1]
    )
    
    # Save manifest
    manifest_df = pd.DataFrame(manifest_data)
    manifest_df.to_csv(out_dir / "manifest.csv", index=False)
    
    print(f"\nAggregation complete!")
    print(f"  Slides processed: {len(slide_ids)}")
    print(f"  Feature dimension: {d}")
    print(f"  Slide dimension: {embeddings.shape[1]}")
    print(f"  Output: {out_dir}")


def train_regression(
    embeddings_npz,
    expression_csv,
    out_dir,
    id_col="slide_id",
    n_splits=5,
    seed=0,
    n_estimators=500,
    max_depth=30,
    min_samples_leaf=2,
    bootstrap=True,
    max_features="sqrt"
):
    """
    Train multi-output Random Forest regression with patient-level CV.
    
    Args:
        embeddings_npz: Path to slide_embeddings.npz from aggregation
        expression_csv: Path to expression matrix CSV
        out_dir: Output directory
        id_col: Column name for sample IDs ('slide_id' or 'patient_id')
        n_splits: Number of CV folds
        seed: Random seed
        n_estimators, max_depth, min_samples_leaf, bootstrap, max_features: RF hyperparameters
        
    Outputs:
        - gene_metrics.csv
        - summary.json
        - oof_predictions.npz
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load embeddings
    print("Loading embeddings...")
    data = np.load(embeddings_npz)
    emb_slide_ids = data["slide_ids"]
    emb_patient_ids = data["patient_ids"]
    X = data["X"]
    
    # Load expression data
    print("Loading expression data...")
    expr_df = pd.read_csv(expression_csv)
    
    if id_col not in expr_df.columns:
        raise ValueError(f"Expression CSV must contain column: {id_col}")
    
    expr_df = expr_df.set_index(id_col)
    
    # Merge on slide_id or patient_id
    emb_df = pd.DataFrame({
        "slide_id": emb_slide_ids,
        "patient_id": emb_patient_ids
    })
    emb_df["idx"] = np.arange(len(emb_df))
    
    # Inner join
    merged = emb_df.merge(expr_df, left_on=id_col, right_index=True, how="inner")
    
    if len(merged) == 0:
        raise ValueError(f"No matching samples found between embeddings and expression data on {id_col}")
    
    print(f"Matched {len(merged)} samples")
    print(f"Dropped {len(emb_df) - len(merged)} embeddings and {len(expr_df) - len(merged)} expression samples")
    
    # Extract features and targets
    indices = merged["idx"].values
    X_matched = X[indices]
    
    gene_cols = [col for col in merged.columns if col not in ["slide_id", "patient_id", "idx"]]
    y = merged[gene_cols].values.astype(float)
    patients = merged["patient_id"].values
    
    print(f"Features shape: {X_matched.shape}")
    print(f"Targets shape: {y.shape}")
    print(f"Number of genes: {len(gene_cols)}")
    print(f"Number of unique patients: {len(np.unique(patients))}")
    
    # Patient-level GroupKFold
    gkf = GroupKFold(n_splits=n_splits)
    
    # Storage for OOF predictions
    y_pred_oof = np.zeros_like(y)
    
    print(f"\nRunning {n_splits}-fold patient-level CV...")
    
    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X_matched, y, groups=patients), 1):
        print(f"Fold {fold_idx}/{n_splits}...")
        
        X_train, X_val = X_matched[train_idx], X_matched[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Z-score normalization on train set
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # Train Random Forest
        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            bootstrap=bootstrap,
            max_features=max_features,
            random_state=seed,
            n_jobs=-1,
            verbose=0
        )
        
        rf.fit(X_train_scaled, y_train)
        
        # Predict on validation
        y_pred_oof[val_idx] = rf.predict(X_val_scaled)
    
    # Compute per-gene metrics
    print("\nComputing per-gene metrics...")
    gene_metrics = []
    
    for i, gene in enumerate(gene_cols):
        y_true_gene = y[:, i]
        y_pred_gene = y_pred_oof[:, i]
        
        # Pearson correlation
        pearson = np.corrcoef(y_true_gene, y_pred_gene)[0, 1]
        
        # R²
        r2 = r2_score(y_true_gene, y_pred_gene)
        
        gene_metrics.append({
            "gene": gene,
            "pearson_r": pearson,
            "r2": r2
        })
    
    metrics_df = pd.DataFrame(gene_metrics)
    metrics_df.to_csv(out_dir / "gene_metrics.csv", index=False)
    
    # Summary statistics
    summary = {
        "n_genes": len(gene_cols),
        "n_samples": len(y),
        "n_patients": len(np.unique(patients)),
        "mean_pearson_r": float(metrics_df["pearson_r"].mean()),
        "median_pearson_r": float(metrics_df["pearson_r"].median()),
        "mean_r2": float(metrics_df["r2"].mean()),
        "median_r2": float(metrics_df["r2"].median()),
        "n_genes_r_gt_0_5": int((metrics_df["pearson_r"] > 0.5).sum()),
        "n_genes_r_gt_0_3": int((metrics_df["pearson_r"] > 0.3).sum()),
    }
    
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    # Save OOF predictions
    np.savez(
        out_dir / "oof_predictions.npz",
        y_true=y,
        y_pred=y_pred_oof,
        gene_names=gene_cols,
        slide_ids=merged["slide_id"].values,
        patient_ids=patients
    )
    
    print(f"\nResults saved to {out_dir}")
    print(f"  Mean Pearson r: {summary['mean_pearson_r']:.3f}")
    print(f"  Median Pearson r: {summary['median_pearson_r']:.3f}")
    print(f"  Genes with r > 0.5: {summary['n_genes_r_gt_0_5']}")
    print(f"  Genes with r > 0.3: {summary['n_genes_r_gt_0_3']}")
