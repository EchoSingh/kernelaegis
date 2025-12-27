"""
LSTM-based predictor for time-series kernel metrics.
"""

import numpy as np
from typing import Tuple, Optional
import logging
from pathlib import Path

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logging.warning("TensorFlow not available. LSTM predictor will not work.")

logger = logging.getLogger(__name__)


class LSTMPredictor:
    """LSTM model for predicting system metrics."""
    
    def __init__(self, sequence_length: int = 60, n_features: int = None,
                 hidden_units: int = 128, dropout: float = 0.2,
                 learning_rate: float = 0.001):
        """
        Initialize LSTM predictor.
        
        Args:
            sequence_length: Number of time steps to look back
            n_features: Number of input features
            hidden_units: Number of LSTM units
            dropout: Dropout rate
            learning_rate: Learning rate for optimizer
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM predictor")
        
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.model: Optional[keras.Model] = None
        self.history = None
        
    def build_model(self, n_features: int) -> keras.Model:
        """
        Build LSTM model architecture.
        
        Args:
            n_features: Number of input features
            
        Returns:
            Compiled Keras model
        """
        self.n_features = n_features
        
        model = keras.Sequential([
            # First LSTM layer with return sequences
            layers.LSTM(
                self.hidden_units,
                return_sequences=True,
                input_shape=(self.sequence_length, n_features)
            ),
            layers.Dropout(self.dropout),
            
            # Second LSTM layer
            layers.LSTM(self.hidden_units // 2, return_sequences=False),
            layers.Dropout(self.dropout),
            
            # Dense layers
            layers.Dense(64, activation='relu'),
            layers.Dropout(self.dropout),
            layers.Dense(32, activation='relu'),
            
            # Output layer
            layers.Dense(n_features)
        ])
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        self.model = model
        logger.info(f"Built LSTM model with {model.count_params()} parameters")
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = 50, batch_size: int = 32,
              model_save_path: str = None) -> keras.callbacks.History:
        """
        Train the LSTM model.
        
        Args:
            X_train: Training sequences (samples, time_steps, features)
            y_train: Training targets (samples, features)
            X_val: Validation sequences
            y_val: Validation targets
            epochs: Number of training epochs
            batch_size: Batch size
            model_save_path: Path to save best model
            
        Returns:
            Training history
        """
        if self.model is None:
            self.build_model(X_train.shape[2])
        
        # Callbacks
        callbacks = []
        
        # Early stopping
        early_stop = EarlyStopping(
            monitor='val_loss' if X_val is not None else 'loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stop)
        
        # Model checkpoint
        if model_save_path:
            checkpoint = ModelCheckpoint(
                model_save_path,
                monitor='val_loss' if X_val is not None else 'loss',
                save_best_only=True,
                verbose=1
            )
            callbacks.append(checkpoint)
        
        # Validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # Train model
        logger.info(f"Training LSTM model for {epochs} epochs...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Training completed")
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input sequences (samples, time_steps, features)
            
        Returns:
            Predictions (samples, features)
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        predictions = self.model.predict(X, verbose=0)
        return predictions
    
    def predict_next(self, recent_data: np.ndarray) -> np.ndarray:
        """
        Predict the next time step given recent data.
        
        Args:
            recent_data: Recent sequence (time_steps, features) or (1, time_steps, features)
            
        Returns:
            Prediction for next time step (features,)
        """
        # Ensure correct shape
        if recent_data.ndim == 2:
            recent_data = np.expand_dims(recent_data, axis=0)
        
        prediction = self.predict(recent_data)
        return prediction[0]
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model performance.
        
        Args:
            X_test: Test sequences
            y_test: Test targets
            
        Returns:
            Dictionary of metrics
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        results = self.model.evaluate(X_test, y_test, verbose=0)
        
        metrics = {
            'loss': results[0],
            'mae': results[1],
            'mse': results[2],
            'rmse': np.sqrt(results[2])
        }
        
        logger.info(f"Evaluation - Loss: {metrics['loss']:.4f}, MAE: {metrics['mae']:.4f}")
        return metrics
    
    def save(self, path: str):
        """Save model to file."""
        if self.model is None:
            raise ValueError("No model to save")
        
        self.model.save(path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model from file."""
        self.model = keras.models.load_model(path)
        logger.info(f"Model loaded from {path}")
        
        # Extract model parameters
        self.sequence_length = self.model.input_shape[1]
        self.n_features = self.model.input_shape[2]
    
    def get_model_summary(self) -> str:
        """Get model architecture summary."""
        if self.model is None:
            return "No model built"
        
        from io import StringIO
        stream = StringIO()
        self.model.summary(print_fn=lambda x: stream.write(x + '\n'))
        return stream.getvalue()
