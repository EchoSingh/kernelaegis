"""
Anomaly detection using Isolation Forest and statistical methods.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import logging
import joblib

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """Anomaly detection for system metrics."""
    
    def __init__(self, contamination: float = 0.1, n_estimators: int = 100,
                 max_samples: int = 256, random_state: int = 42):
        """
        Initialize anomaly detector.
        
        Args:
            contamination: Expected proportion of anomalies
            n_estimators: Number of trees
            max_samples: Number of samples to train each tree
            random_state: Random seed
        """
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=-1
        )
        
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.feature_names: List[str] = []
        
    def fit(self, X: np.ndarray, feature_names: List[str] = None):
        """
        Fit the anomaly detection model.
        
        Args:
            X: Training data (samples, features)
            feature_names: Names of features
        """
        logger.info(f"Training Isolation Forest on {X.shape[0]} samples...")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit model
        self.model.fit(X_scaled)
        self.is_fitted = True
        self.feature_names = feature_names or [f"feature_{i}" for i in range(X.shape[1])]
        
        logger.info("Anomaly detector trained successfully")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomalies.
        
        Args:
            X: Data to check (samples, features)
            
        Returns:
            Array of predictions (1 = normal, -1 = anomaly)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        return predictions
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get anomaly scores.
        
        Args:
            X: Data to check (samples, features)
            
        Returns:
            Array of anomaly scores (lower = more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        X_scaled = self.scaler.transform(X)
        scores = self.model.score_samples(X_scaled)
        
        # Convert to probability-like scores (0 to 1)
        # Lower score = more anomalous
        # Normalize using sigmoid-like transformation
        normalized_scores = 1 / (1 + np.exp(-scores))
        
        return normalized_scores
    
    def detect_anomalies(self, X: np.ndarray, return_scores: bool = True) -> Dict:
        """
        Detect anomalies and return detailed results.
        
        Args:
            X: Data to check
            return_scores: Whether to return anomaly scores
            
        Returns:
            Dictionary with anomaly detection results
        """
        predictions = self.predict(X)
        scores = self.predict_proba(X) if return_scores else None
        
        anomaly_indices = np.where(predictions == -1)[0]
        normal_indices = np.where(predictions == 1)[0]
        
        results = {
            'predictions': predictions,
            'anomaly_count': len(anomaly_indices),
            'normal_count': len(normal_indices),
            'anomaly_percentage': len(anomaly_indices) / len(predictions) * 100,
            'anomaly_indices': anomaly_indices.tolist(),
        }
        
        if return_scores:
            results['scores'] = scores
            results['mean_score'] = np.mean(scores)
            results['anomaly_mean_score'] = np.mean(scores[anomaly_indices]) if len(anomaly_indices) > 0 else None
        
        logger.info(f"Detected {results['anomaly_count']} anomalies ({results['anomaly_percentage']:.2f}%)")
        return results
    
    def detect_threshold_anomalies(self, df: pd.DataFrame, 
                                   thresholds: Dict[str, float]) -> Dict:
        """
        Detect anomalies based on simple threshold rules.
        
        Args:
            df: DataFrame with metrics
            thresholds: Dictionary of {metric_name: threshold_value}
            
        Returns:
            Dictionary with threshold-based anomaly results
        """
        anomalies = {}
        
        for metric, threshold in thresholds.items():
            if metric not in df.columns:
                logger.warning(f"Metric {metric} not found in dataframe")
                continue
            
            # Find values exceeding threshold
            exceeded = df[metric] > threshold
            anomaly_indices = df[exceeded].index.tolist()
            
            anomalies[metric] = {
                'threshold': threshold,
                'anomaly_count': len(anomaly_indices),
                'anomaly_indices': anomaly_indices,
                'max_value': df[metric].max(),
                'mean_value': df[metric].mean(),
            }
        
        return anomalies
    
    def detect_statistical_anomalies(self, data: np.ndarray, 
                                    std_threshold: float = 3.0) -> np.ndarray:
        """
        Detect anomalies using statistical methods (z-score).
        
        Args:
            data: 1D array of values
            std_threshold: Number of standard deviations for threshold
            
        Returns:
            Boolean array indicating anomalies
        """
        mean = np.mean(data)
        std = np.std(data)
        
        z_scores = np.abs((data - mean) / std)
        anomalies = z_scores > std_threshold
        
        return anomalies
    
    def analyze_feature_importance(self, X: np.ndarray) -> pd.DataFrame:
        """
        Analyze which features contribute most to anomalies.
        
        Args:
            X: Data samples
            
        Returns:
            DataFrame with feature importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Get anomaly predictions and scores
        predictions = self.predict(X)
        scores = self.predict_proba(X)
        
        # Find anomalous samples
        anomaly_mask = predictions == -1
        
        if not np.any(anomaly_mask):
            logger.warning("No anomalies found in data")
            return pd.DataFrame()
        
        # Calculate feature statistics for anomalies vs normal
        anomaly_data = X[anomaly_mask]
        normal_data = X[~anomaly_mask]
        
        feature_analysis = []
        for i, feature_name in enumerate(self.feature_names):
            anom_mean = np.mean(anomaly_data[:, i])
            norm_mean = np.mean(normal_data[:, i])
            
            anom_std = np.std(anomaly_data[:, i])
            norm_std = np.std(normal_data[:, i])
            
            # Difference in means (normalized)
            diff = abs(anom_mean - norm_mean) / (norm_std + 1e-8)
            
            feature_analysis.append({
                'feature': feature_name,
                'anomaly_mean': anom_mean,
                'normal_mean': norm_mean,
                'anomaly_std': anom_std,
                'normal_std': norm_std,
                'difference_score': diff
            })
        
        df = pd.DataFrame(feature_analysis)
        df = df.sort_values('difference_score', ascending=False)
        
        return df
    
    def save(self, path: str):
        """Save model to file."""
        if not self.is_fitted:
            raise ValueError("Model not fitted. Cannot save.")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'contamination': self.contamination
        }
        
        joblib.dump(model_data, path)
        logger.info(f"Anomaly detector saved to {path}")
    
    def load(self, path: str):
        """Load model from file."""
        model_data = joblib.load(path)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.contamination = model_data['contamination']
        self.is_fitted = True
        
        logger.info(f"Anomaly detector loaded from {path}")
