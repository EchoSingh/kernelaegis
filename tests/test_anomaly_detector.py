"""
Tests for anomaly detector.
"""

import pytest
import numpy as np
from kernelaegis.ml.anomaly_detector import AnomalyDetector


def test_detector_initialization():
    """Test detector initialization."""
    detector = AnomalyDetector(contamination=0.1)
    assert detector.contamination == 0.1
    assert not detector.is_fitted


def test_fit_predict():
    """Test fitting and prediction."""
    # Generate synthetic data
    np.random.seed(42)
    normal_data = np.random.randn(100, 5)
    anomalies = np.random.randn(10, 5) * 5  # Outliers
    
    X_train = normal_data
    X_test = np.vstack([normal_data[:20], anomalies])
    
    # Fit model
    detector = AnomalyDetector(contamination=0.1)
    detector.fit(X_train)
    assert detector.is_fitted
    
    # Predict
    predictions = detector.predict(X_test)
    assert len(predictions) == len(X_test)
    assert -1 in predictions  # Should detect some anomalies


def test_anomaly_scores():
    """Test anomaly score calculation."""
    np.random.seed(42)
    X = np.random.randn(50, 3)
    
    detector = AnomalyDetector()
    detector.fit(X)
    
    scores = detector.predict_proba(X)
    assert len(scores) == len(X)
    assert np.all(scores >= 0) and np.all(scores <= 1)


def test_detect_anomalies():
    """Test anomaly detection with results."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    
    detector = AnomalyDetector(contamination=0.1)
    detector.fit(X)
    
    results = detector.detect_anomalies(X)
    assert 'anomaly_count' in results
    assert 'anomaly_percentage' in results
    assert 'scores' in results
    assert results['anomaly_percentage'] > 0


def test_statistical_anomalies():
    """Test statistical anomaly detection."""
    detector = AnomalyDetector()
    
    # Data with clear outliers
    data = np.array([1, 2, 3, 2, 3, 100, 2, 3, -50, 2])
    anomalies = detector.detect_statistical_anomalies(data, std_threshold=2.0)
    
    assert anomalies[5] == True  # 100 is an outlier
    assert anomalies[8] == True  # -50 is an outlier
