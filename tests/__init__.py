"""
Test configuration module initialization.
"""

import pytest

# Mark tests requiring TensorFlow
tensorflow_required = pytest.mark.skipif(
    True,  # Will be set based on import
    reason="TensorFlow not available"
)

try:
    import tensorflow as tf
    tensorflow_required = pytest.mark.skipif(False, reason="")
except ImportError:
    pass
