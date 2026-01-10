"""Feature loading implementations for various file formats."""

import numpy as np
import h5py
from pathlib import Path
from typing import Union
from ..core.base import BaseLoader
from ..core.exceptions import DataLoadError


class FeatureLoader(BaseLoader):
    """Base feature loader with format detection."""
    
    def __init__(self, dataset_key: str = "features"):
        """
        Initialize feature loader.
        
        Args:
            dataset_key: Key for H5 datasets
        """
        self.dataset_key = dataset_key
    
    def load(self, path: Union[str, Path], **kwargs) -> np.ndarray:
        """
        Load features from file with automatic format detection.
        
        Args:
            path: File path to load
            
        Returns:
            Numpy array of features
        """
        path = Path(path)
        
        if not path.exists():
            raise DataLoadError(f"File not found: {path}")
        
        ext = path.suffix.lstrip(".")
        
        try:
            if ext == "h5":
                return H5FeatureLoader(self.dataset_key).load(path)
            elif ext == "pt":
                return PyTorchFeatureLoader().load(path)
            elif ext in ["npy", "npz"]:
                return NumpyFeatureLoader().load(path)
            else:
                raise DataLoadError(f"Unsupported file format: {ext}")
        except Exception as e:
            raise DataLoadError(f"Error loading {path}: {str(e)}")
    
    def validate(self, data: np.ndarray) -> bool:
        """Validate loaded feature data."""
        if not isinstance(data, np.ndarray):
            return False
        if data.ndim != 2:
            return False
        if data.size == 0:
            return False
        return True


class H5FeatureLoader(BaseLoader):
    """Loader for HDF5 feature files."""
    
    def __init__(self, dataset_key: str = "features"):
        self.dataset_key = dataset_key
    
    def load(self, path: Union[str, Path], **kwargs) -> np.ndarray:
        """Load features from H5 file."""
        with h5py.File(path, "r") as f:
            if self.dataset_key not in f:
                available_keys = list(f.keys())
                raise DataLoadError(
                    f"Dataset '{self.dataset_key}' not found. "
                    f"Available keys: {available_keys}"
                )
            features = f[self.dataset_key][()]
        
        return np.array(features)
    
    def validate(self, data: np.ndarray) -> bool:
        """Validate H5 features."""
        return isinstance(data, np.ndarray) and data.ndim == 2


class PyTorchFeatureLoader(BaseLoader):
    """Loader for PyTorch tensor files."""
    
    def load(self, path: Union[str, Path], **kwargs) -> np.ndarray:
        """Load features from PyTorch file."""
        try:
            import torch
        except ImportError:
            raise DataLoadError(
                "PyTorch not installed. Install with: pip install torch"
            )
        
        data = torch.load(path, map_location="cpu")
        
        if isinstance(data, torch.Tensor):
            features = data.numpy()
        elif isinstance(data, dict):
            # Try common keys
            for key in ["features", "embeddings", "data"]:
                if key in data:
                    features = data[key]
                    if isinstance(features, torch.Tensor):
                        features = features.numpy()
                    break
            else:
                raise DataLoadError(
                    f"No recognizable key in PyTorch file. "
                    f"Available keys: {list(data.keys())}"
                )
        else:
            features = np.array(data)
        
        return features
    
    def validate(self, data: np.ndarray) -> bool:
        """Validate PyTorch features."""
        return isinstance(data, np.ndarray) and data.ndim == 2


class NumpyFeatureLoader(BaseLoader):
    """Loader for NumPy array files."""
    
    def load(self, path: Union[str, Path], **kwargs) -> np.ndarray:
        """Load features from NumPy file."""
        path = Path(path)
        
        if path.suffix == ".npy":
            features = np.load(path)
        elif path.suffix == ".npz":
            data = np.load(path)
            # Try common keys
            for key in ["features", "embeddings", "arr_0", "data"]:
                if key in data:
                    features = data[key]
                    break
            else:
                raise DataLoadError(
                    f"No recognizable key in .npz file. "
                    f"Available keys: {list(data.keys())}"
                )
        else:
            raise DataLoadError(f"Unsupported NumPy format: {path.suffix}")
        
        return features
    
    def validate(self, data: np.ndarray) -> bool:
        """Validate NumPy features."""
        return isinstance(data, np.ndarray) and data.ndim == 2


class FeatureLoaderFactory:
    """Factory for creating appropriate feature loaders."""
    
    @staticmethod
    def create_loader(
        file_format: str,
        dataset_key: str = "features"
    ) -> BaseLoader:
        """
        Create appropriate loader for file format.
        
        Args:
            file_format: File extension ('h5', 'pt', 'npy', 'npz')
            dataset_key: Key for H5 datasets
            
        Returns:
            Appropriate feature loader instance
        """
        loaders = {
            "h5": H5FeatureLoader(dataset_key),
            "pt": PyTorchFeatureLoader(),
            "npy": NumpyFeatureLoader(),
            "npz": NumpyFeatureLoader(),
        }
        
        if file_format not in loaders:
            raise ValueError(f"Unsupported format: {file_format}")
        
        return loaders[file_format]
