"""
Feature engineering module.
Transforms raw metrics into features suitable for ML models.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Feature engineering for time-series system metrics."""
    
    def __init__(self, window_sizes: List[int] = None, normalize: bool = True):
        """
        Initialize feature engineer.
        
        Args:
            window_sizes: Rolling window sizes for feature creation
            normalize: Whether to normalize features
        """
        self.window_sizes = window_sizes or [5, 10, 30]
        self.normalize = normalize
        self.scaler = StandardScaler() if normalize else None
        self.feature_names: List[str] = []
        
    def create_rolling_features(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """
        Create rolling window features (mean, std, min, max).
        
        Args:
            df: DataFrame with time-series data
            columns: Columns to create rolling features for
            
        Returns:
            DataFrame with additional rolling features
        """
        result_df = df.copy()
        
        for col in columns:
            if col not in df.columns:
                logger.warning(f"Column {col} not found in dataframe")
                continue
                
            for window in self.window_sizes:
                # Rolling statistics
                result_df[f'{col}_rolling_mean_{window}'] = df[col].rolling(window=window, min_periods=1).mean()
                result_df[f'{col}_rolling_std_{window}'] = df[col].rolling(window=window, min_periods=1).std()
                result_df[f'{col}_rolling_min_{window}'] = df[col].rolling(window=window, min_periods=1).min()
                result_df[f'{col}_rolling_max_{window}'] = df[col].rolling(window=window, min_periods=1).max()
        
        return result_df
    
    def create_derivative_features(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """
        Create rate of change (derivative) features.
        
        Args:
            df: DataFrame with time-series data
            columns: Columns to create derivatives for
            
        Returns:
            DataFrame with derivative features
        """
        result_df = df.copy()
        
        for col in columns:
            if col not in df.columns:
                continue
                
            # First derivative (rate of change)
            result_df[f'{col}_diff'] = df[col].diff()
            
            # Second derivative (acceleration)
            result_df[f'{col}_diff2'] = df[col].diff().diff()
            
            # Percentage change
            result_df[f'{col}_pct_change'] = df[col].pct_change()
        
        return result_df
    
    def create_lag_features(self, df: pd.DataFrame, columns: List[str], lags: List[int] = None) -> pd.DataFrame:
        """
        Create lagged features for time-series prediction.
        
        Args:
            df: DataFrame with time-series data
            columns: Columns to create lags for
            lags: Lag values to create
            
        Returns:
            DataFrame with lag features
        """
        result_df = df.copy()
        lags = lags or [1, 2, 3, 5, 10]
        
        for col in columns:
            if col not in df.columns:
                continue
                
            for lag in lags:
                result_df[f'{col}_lag_{lag}'] = df[col].shift(lag)
        
        return result_df
    
    def create_time_features(self, df: pd.DataFrame, timestamp_col: str = 'timestamp') -> pd.DataFrame:
        """
        Create time-based features from timestamp.
        
        Args:
            df: DataFrame with timestamp column
            timestamp_col: Name of timestamp column
            
        Returns:
            DataFrame with time features
        """
        result_df = df.copy()
        
        if timestamp_col not in df.columns:
            logger.warning(f"Timestamp column {timestamp_col} not found")
            return result_df
        
        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(df[timestamp_col]):
            result_df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        
        # Extract time features
        result_df['hour'] = result_df[timestamp_col].dt.hour
        result_df['day_of_week'] = result_df[timestamp_col].dt.dayofweek
        result_df['day_of_month'] = result_df[timestamp_col].dt.day
        
        # Cyclical encoding for time features
        result_df['hour_sin'] = np.sin(2 * np.pi * result_df['hour'] / 24)
        result_df['hour_cos'] = np.cos(2 * np.pi * result_df['hour'] / 24)
        result_df['day_sin'] = np.sin(2 * np.pi * result_df['day_of_week'] / 7)
        result_df['day_cos'] = np.cos(2 * np.pi * result_df['day_of_week'] / 7)
        
        return result_df
    
    def engineer_features(self, df: pd.DataFrame, metric_columns: List[str]) -> pd.DataFrame:
        """
        Apply all feature engineering steps.
        
        Args:
            df: Raw DataFrame with system metrics
            metric_columns: Columns containing metrics to engineer
            
        Returns:
            DataFrame with engineered features
        """
        logger.info(f"Engineering features for {len(metric_columns)} metrics")
        
        result_df = df.copy()
        
        # Create time features
        if 'timestamp' in df.columns:
            result_df = self.create_time_features(result_df)
        
        # Create rolling features
        result_df = self.create_rolling_features(result_df, metric_columns)
        
        # Create derivative features
        result_df = self.create_derivative_features(result_df, metric_columns)
        
        # Create lag features
        result_df = self.create_lag_features(result_df, metric_columns)
        
        # Drop NaN values created by rolling/lag operations
        initial_rows = len(result_df)
        result_df = result_df.dropna()
        dropped_rows = initial_rows - len(result_df)
        
        if dropped_rows > 0:
            logger.info(f"Dropped {dropped_rows} rows with NaN values")
        
        # Store feature names (excluding timestamp and target)
        self.feature_names = [col for col in result_df.columns 
                             if col not in ['timestamp', 'target']]
        
        logger.info(f"Created {len(self.feature_names)} features")
        return result_df
    
    def normalize_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Normalize features using StandardScaler.
        
        Args:
            df: DataFrame with features
            fit: Whether to fit the scaler (True for training data)
            
        Returns:
            DataFrame with normalized features
        """
        if not self.normalize or self.scaler is None:
            return df
        
        result_df = df.copy()
        numeric_columns = result_df.select_dtypes(include=[np.number]).columns
        numeric_columns = [col for col in numeric_columns if col != 'timestamp']
        
        if fit:
            result_df[numeric_columns] = self.scaler.fit_transform(result_df[numeric_columns])
            logger.info("Fitted and transformed features")
        else:
            result_df[numeric_columns] = self.scaler.transform(result_df[numeric_columns])
            logger.info("Transformed features using existing scaler")
        
        return result_df
    
    def create_sequences(self, data: np.ndarray, sequence_length: int, 
                        prediction_horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training.
        
        Args:
            data: 2D array of features
            sequence_length: Number of time steps in each sequence
            prediction_horizon: Steps ahead to predict
            
        Returns:
            Tuple of (X sequences, y targets)
        """
        X, y = [], []
        
        for i in range(len(data) - sequence_length - prediction_horizon + 1):
            X.append(data[i:i + sequence_length])
            y.append(data[i + sequence_length + prediction_horizon - 1])
        
        X = np.array(X)
        y = np.array(y)
        
        logger.info(f"Created {len(X)} sequences of length {sequence_length}")
        return X, y
    
    def prepare_training_data(self, df: pd.DataFrame, metric_columns: List[str],
                            sequence_length: int, prediction_horizon: int = 1,
                            train_split: float = 0.8) -> Tuple:
        """
        Complete pipeline to prepare training data.
        
        Args:
            df: Raw DataFrame
            metric_columns: Metrics to use
            sequence_length: LSTM sequence length
            prediction_horizon: Steps ahead to predict
            train_split: Train/test split ratio
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Engineer features
        engineered_df = self.engineer_features(df, metric_columns)
        
        # Normalize
        normalized_df = self.normalize_features(engineered_df, fit=True)
        
        # Select feature columns
        feature_df = normalized_df[self.feature_names]
        
        # Create sequences
        X, y = self.create_sequences(
            feature_df.values,
            sequence_length,
            prediction_horizon
        )
        
        # Split train/test
        split_idx = int(len(X) * train_split)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        logger.info(f"Training data: X_train={X_train.shape}, y_train={y_train.shape}")
        logger.info(f"Test data: X_test={X_test.shape}, y_test={y_test.shape}")
        
        return X_train, X_test, y_train, y_test
