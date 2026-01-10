"""Command-line interface for VT."""

import argparse
from .pipeline import aggregate_slide_features, train_regression


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="VT: Gene expression prediction from WSI features"
    )
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Aggregate command
    agg_parser = subparsers.add_parser(
        "aggregate",
        help="Aggregate tile features to slide embeddings"
    )
    agg_parser.add_argument(
        "--features_dir",
        required=True,
        help="Directory containing feature files from wsi2recurrence"
    )
    agg_parser.add_argument(
        "--metadata_csv",
        required=True,
        help="CSV with slide_id, patient_id columns"
    )
    agg_parser.add_argument(
        "--out_dir",
        required=True,
        help="Output directory for aggregated embeddings"
    )
    agg_parser.add_argument(
        "--feature_ext",
        default="auto",
        choices=["auto", "h5", "pt", "npy", "npz"],
        help="Feature file extension (default: auto-detect)"
    )
    agg_parser.add_argument(
        "--dataset_key",
        default="features",
        help="H5 dataset key (default: features)"
    )
    
    # Regress command
    reg_parser = subparsers.add_parser(
        "regress",
        help="Train multi-output regression model"
    )
    reg_parser.add_argument(
        "--embeddings_npz",
        required=True,
        help="Path to slide_embeddings.npz from aggregation"
    )
    reg_parser.add_argument(
        "--expression_csv",
        required=True,
        help="Path to expression matrix CSV"
    )
    reg_parser.add_argument(
        "--out_dir",
        required=True,
        help="Output directory for regression results"
    )
    reg_parser.add_argument(
        "--id_col",
        default="slide_id",
        help="Column name for sample IDs (default: slide_id)"
    )
    reg_parser.add_argument(
        "--n_splits",
        type=int,
        default=5,
        help="Number of CV folds (default: 5)"
    )
    reg_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0)"
    )
    reg_parser.add_argument(
        "--n_estimators",
        type=int,
        default=500,
        help="RF n_estimators (default: 500)"
    )
    reg_parser.add_argument(
        "--max_depth",
        type=int,
        default=30,
        help="RF max_depth (default: 30)"
    )
    reg_parser.add_argument(
        "--min_samples_leaf",
        type=int,
        default=2,
        help="RF min_samples_leaf (default: 2)"
    )
    reg_parser.add_argument(
        "--bootstrap",
        action="store_true",
        default=True,
        help="RF bootstrap (default: True)"
    )
    reg_parser.add_argument(
        "--max_features",
        default="sqrt",
        help="RF max_features (default: sqrt)"
    )
    
    args = parser.parse_args()
    
    if args.command == "aggregate":
        aggregate_slide_features(
            features_dir=args.features_dir,
            metadata_csv=args.metadata_csv,
            out_dir=args.out_dir,
            feature_ext=args.feature_ext,
            dataset_key=args.dataset_key
        )
    elif args.command == "regress":
        train_regression(
            embeddings_npz=args.embeddings_npz,
            expression_csv=args.expression_csv,
            out_dir=args.out_dir,
            id_col=args.id_col,
            n_splits=args.n_splits,
            seed=args.seed,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf,
            bootstrap=args.bootstrap,
            max_features=args.max_features
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
