# VT: Gene Expression Prediction from WSI Features

A minimal Python project for predicting gene expression from whole-slide image (WSI) tile-level features using:
- Slide-level embedding aggregation (mean/std/min/max) from tile features
- Multi-output Random Forest regression with patient-level 5-fold CV

**IMPORTANT**: This project does NOT implement WSI tiling, MoCo/AdCo training, or tile-level feature extraction.
Instead, it uses the external repository `hliulab/wsi2recurrence` for feature extraction.

## What This Repo Does

1. **Aggregates** tile-level features from wsi2recurrence into slide-level embeddings
   - Computes mean, std, min, max statistics per feature dimension
   - Concatenates into unified slide embedding vectors

2. **Trains/Evaluates** multi-output RandomForestRegressor
   - Predicts gene expression values
   - Uses patient-level 5-fold CV to avoid data leakage
   - Reports per-gene Pearson correlation and R² metrics

## Step 0: Generate Tile Features with wsi2recurrence

Before using this project, you must extract tile-level features using the external repository.

### A) Clone and Install Dependencies

```bash
git clone https://github.com/hliulab/wsi2recurrence.git
cd wsi2recurrence
# Install dependencies as per their README
pip install -r requirements.txt
```

### B) WSI Segmentation and Tiling

```bash
python process_data/create_patches_fp.py \
    --source ../slides/TCGA-... \
    --patch_size 256 \
    --save_dir ../tile_results \
    --patch --seg --tcga_flag
```

### C) Optional: Sample Tiles

```bash
python process_data/save_tiles.py \
    --patch_size 256 \
    --sample_number 100 \
    --save_dir ../tiles_result
```

### D) Train AdCo Model

```bash
python3 train/train_adco.py \
    --dist_url=tcp://localhost:10001 \
    --data ../tiles_result/tiles_40x \
    --save_path ../MODELS_SAVE \
    --model_path ../MODELS_SAVE
```

### E) Extract Tile-Level Features

```bash
python process_data/extract_features_fp.py \
    --data_h5_dir ../tile_results \
    --data_slide_dir ../slides/... \
    --csv_path ../dataset_csv/...csv \
    --feat_dir ../FEATURES \
    --data_type ... \
    --model_path ../MODELS_SAVE/adco_tcga.pth.tar
```

This will output tile-level features as `.h5` files in the `--feat_dir` directory.

## Installation

```bash
pip install -e .
```

## Usage

### 1. Aggregate Tile Features

```bash
vt aggregate \
    --features_dir ../FEATURES \
    --metadata_csv metadata.csv \
    --out_dir ./aggregated
```

**Input Requirements:**
- `--features_dir`: Directory containing `.h5` files from wsi2recurrence
- `--metadata_csv`: CSV with columns: `slide_id`, `patient_id`
  - Optional: `feature_file` column if filenames don't match slide_id

**Options:**
- `--feature_ext {auto,h5,pt,npy}`: Feature file format (default: auto)
- `--dataset_key features`: H5 dataset key (default: "features")

**Outputs:**
- `slide_embeddings.npz`: Contains slide_ids, patient_ids, X (embeddings), feature dimensions
- `manifest.csv`: Per-slide metadata (tile counts, dimensions, file paths)

### 2. Train Multi-Output Regression

```bash
vt regress \
    --embeddings_npz ./aggregated/slide_embeddings.npz \
    --expression_csv expression_matrix.csv \
    --out_dir ./regression_results
```

**Input Requirements:**
- `--embeddings_npz`: Output from `vt aggregate`
- `--expression_csv`: Wide CSV with rows=samples, columns=genes
  - Values should be log2(FPKM-UQ+1) or similar normalized expression
  - First column should be `slide_id` or `patient_id` (specify with `--id_col`)

**Options:**
- `--id_col slide_id`: Column name for sample IDs
- `--n_splits 5`: Number of CV folds
- `--seed 0`: Random seed
- RF hyperparameters: `--n_estimators 500 --max_depth 30 --min_samples_leaf 2`

**Outputs:**
- `gene_metrics.csv`: Per-gene Pearson r and R²
- `summary.json`: Overall statistics (mean_r, median_r, n_genes_r_gt_0_5, etc.)
- `oof_predictions.npz`: Out-of-fold predictions (y_true, y_pred)

## Expected Data Formats

### Metadata CSV
```csv
slide_id,patient_id
TCGA-01-001,P001
TCGA-01-002,P001
TCGA-02-001,P002
```

### Expression Matrix CSV
```csv
slide_id,GENE1,GENE2,GENE3
TCGA-01-001,12.5,8.3,10.1
TCGA-01-002,11.8,9.2,10.5
```

### Feature Files
- `.h5` files: Dataset key "features" (default) containing [n_tiles, d] array
- `.pt` files: PyTorch tensors
- `.npy` files: NumPy arrays

Feature files should be named `{slide_id}.h5` (or `.pt`, `.npy`) unless `feature_file` column is provided in metadata.

## Example Workflow

```bash
# 1. Follow wsi2recurrence steps (A-E above) to extract features

# 2. Aggregate tile features to slide embeddings
vt aggregate \
    --features_dir /path/to/FEATURES \
    --metadata_csv metadata.csv \
    --out_dir ./slide_embeddings

# 3. Train regression model
vt regress \
    --embeddings_npz ./slide_embeddings/slide_embeddings.npz \
    --expression_csv gene_expression.csv \
    --id_col slide_id \
    --out_dir ./results \
    --n_splits 5 \
    --seed 42
```

## Dependencies

- Python ≥ 3.8
- numpy
- pandas
- scikit-learn
- h5py (for .h5 feature files)
- (optional) torch (for .pt feature files)

See `pyproject.toml` for complete dependency list.
