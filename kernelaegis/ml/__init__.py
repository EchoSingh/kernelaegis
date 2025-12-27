"""
Machine learning module initialization.
"""

from kernelaegis.ml.feature_engineering import FeatureEngineer
from kernelaegis.ml.anomaly_detector import AnomalyDetector

__all__ = ["FeatureEngineer", "AnomalyDetector"]

# LSTM predictor requires TensorFlow
try:
    from kernelaegis.ml.lstm_predictor import LSTMPredictor
    __all__.append("LSTMPredictor")
except ImportError:
    pass
