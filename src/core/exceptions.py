"""Custom exceptions for the pipeline."""


class PipelineError(Exception):
    """Base exception for all pipeline errors."""
    pass


class DataLoadError(PipelineError):
    """Raised when data loading fails."""
    pass


class FeatureError(PipelineError):
    """Raised when feature processing fails."""
    pass


class ModelError(PipelineError):
    """Raised when model training or prediction fails."""
    pass


class ValidationError(PipelineError):
    """Raised when data validation fails."""
    pass
