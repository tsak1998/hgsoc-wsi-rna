"""Feature processing and slide embedding generation."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple
from ..core.base import BaseProcessor
from ..core.exceptions import FeatureError
from ..data.loaders import FeatureLoader
from ..data.validators import MetadataValidator, FeatureValidator
from .aggregators import BaseAggregator, StatisticalAggregator


class FeatureExtractor(BaseProcessor):
    """Extract and validate tile-level features."""
    
    def __init__(
        self,
        loader: Optional[FeatureLoader] = None,
        validator: Optional[FeatureValidator] = None
    ):
        """
        Initialize feature extractor.
        
        Args:
            loader: Feature loader instance
            validator: Feature validator instance
        """
        super().__init__()
        self.loader = loader or FeatureLoader()
        self.validator = validator or FeatureValidator()
    
    def process(self, filepath: Path) -> np.ndarray:
        """
        Load and validate features from file.
        
        Args:
            filepath: Path to feature file
            
        Returns:
            Validated feature array
        """
        features = self.loader.load(filepath)
        
        if not self.validator.validate(features):
            raise FeatureError(f"Feature validation failed for {filepath}")
        
        return features


class SlideEmbeddingProcessor(BaseProcessor):
    """Process multiple slides to generate slide-level embeddings."""
    
    def __init__(
        self,
        features_dir: Path,
        aggregator: Optional[BaseAggregator] = None,
        feature_ext: str = "auto",
        dataset_key: str = "features"
    ):
        """
        Initialize slide embedding processor.
        
        Args:
            features_dir: Directory containing feature files
            aggregator: Aggregation strategy
            feature_ext: Feature file extension
            dataset_key: H5 dataset key
        """
        super().__init__()
        self.features_dir = Path(features_dir)
        self.aggregator = aggregator or StatisticalAggregator()
        self.feature_ext = feature_ext
        self.dataset_key = dataset_key
        
        # Initialize components
        self.feature_loader = FeatureLoader(dataset_key=dataset_key)
        self.feature_validator = FeatureValidator(min_tiles=1)
        self.extractor = FeatureExtractor(
            loader=self.feature_loader,
            validator=self.feature_validator
        )
    
    def _find_feature_file(
        self,
        slide_id: str,
        feature_file: Optional[str] = None
    ) -> Optional[Path]:
        """
        Locate feature file for a slide.
        
        Args:
            slide_id: Slide identifier
            feature_file: Explicit feature filename (optional)
            
        Returns:
            Path to feature file or None if not found
        """
        if feature_file is not None:
            candidate = self.features_dir / feature_file
            if candidate.exists():
                return candidate
        
        # Try common extensions
        for ext in ["h5", "pt", "npy", "npz"]:
            candidate = self.features_dir / f"{slide_id}.{ext}"
            if candidate.exists():
                return candidate
        
        return None
    
    def process_slide(
        self,
        slide_id: str,
        patient_id: str,
        feature_file: Optional[str] = None
    ) -> Tuple[np.ndarray, Dict]:
        """
        Process single slide to generate embedding.
        
        Args:
            slide_id: Slide identifier
            patient_id: Patient identifier
            feature_file: Optional explicit feature filename
            
        Returns:
            Tuple of (embedding array, metadata dict)
        """
        # Find feature file
        filepath = self._find_feature_file(slide_id, feature_file)
        
        if filepath is None:
            raise FeatureError(
                f"Feature file not found for slide {slide_id}"
            )
        
        # Load and validate features
        tile_features = self.extractor.process(filepath)
        
        n_tiles, feature_dim = tile_features.shape
        
        # Aggregate to slide level
        slide_embedding = self.aggregator.aggregate(tile_features)
        
        # Metadata
        metadata = {
            "slide_id": slide_id,
            "patient_id": patient_id,
            "n_tiles": n_tiles,
            "feature_dim": feature_dim,
            "slide_dim": len(slide_embedding),
            "feature_file": str(filepath.relative_to(self.features_dir))
        }
        
        return slide_embedding, metadata
    
    def process(
        self,
        metadata: pd.DataFrame,
        verbose: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Process all slides in metadata.
        
        Args:
            metadata: DataFrame with slide_id, patient_id columns
            verbose: Print progress updates
            
        Returns:
            Tuple of (embeddings, slide_ids, patient_ids, manifest_df)
        """
        # Validate metadata
        validator = MetadataValidator()
        validator.validate(metadata)
        
        slide_ids = []
        patient_ids = []
        embeddings = []
        manifest_data = []
        
        if verbose:
            print(f"Processing {len(metadata)} slides...")
        
        for idx, row in metadata.iterrows():
            slide_id = row["slide_id"]
            patient_id = row["patient_id"]
            
            feature_file = None
            if "feature_file" in metadata.columns:
                feature_file = row.get("feature_file")
            
            try:
                embedding, meta = self.process_slide(
                    slide_id,
                    patient_id,
                    feature_file
                )
                
                slide_ids.append(slide_id)
                patient_ids.append(patient_id)
                embeddings.append(embedding)
                manifest_data.append(meta)
                
            except Exception as e:
                if verbose:
                    print(f"Warning: Skipping slide {slide_id}: {e}")
                continue
            
            if verbose and (idx + 1) % 100 == 0:
                print(f"Processed {idx + 1}/{len(metadata)} slides")
        
        # Convert to arrays
        embeddings = np.array(embeddings)
        slide_ids = np.array(slide_ids)
        patient_ids = np.array(patient_ids)
        manifest_df = pd.DataFrame(manifest_data)
        
        if verbose:
            print("\nProcessing complete!")
            print(f"  Successfully processed: {len(slide_ids)} slides")
            print(f"  Slide embedding dimension: {embeddings.shape[1]}")
        
        return embeddings, slide_ids, patient_ids, manifest_df
