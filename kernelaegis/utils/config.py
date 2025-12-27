"""
Configuration management module.
"""

import yaml
from pathlib import Path
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


class Config:
    """Configuration manager for KernelAegis."""
    
    def __init__(self, config_path: str = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to YAML config file
        """
        self.config_path = config_path or "config/config.yaml"
        self.config: Dict[str, Any] = {}
        
    def load(self) -> Dict[str, Any]:
        """Load configuration from file."""
        try:
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f)
            logger.info(f"Configuration loaded from {self.config_path}")
            return self.config
        except FileNotFoundError:
            logger.error(f"Config file not found: {self.config_path}")
            raise
        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML config: {e}")
            raise
    
    def save(self, config: Dict[str, Any] = None):
        """Save configuration to file."""
        config_to_save = config or self.config
        
        # Ensure directory exists
        Path(self.config_path).parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(self.config_path, 'w') as f:
                yaml.dump(config_to_save, f, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {self.config_path}")
        except Exception as e:
            logger.error(f"Error saving config: {e}")
            raise
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key (supports nested keys with dot notation).
        
        Args:
            key: Configuration key (e.g., 'ml.lstm.epochs')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """
        Set configuration value by key (supports nested keys with dot notation).
        
        Args:
            key: Configuration key (e.g., 'ml.lstm.epochs')
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def get_collection_config(self) -> Dict:
        """Get data collection configuration."""
        return self.get('collection', {})
    
    def get_ml_config(self) -> Dict:
        """Get ML configuration."""
        return self.get('ml', {})
    
    def get_monitoring_config(self) -> Dict:
        """Get monitoring configuration."""
        return self.get('monitoring', {})
    
    def get_alert_config(self) -> Dict:
        """Get alert configuration."""
        return self.get('alerts', {})
    
    def get_dashboard_config(self) -> Dict:
        """Get dashboard configuration."""
        return self.get('dashboard', {})


def load_config(config_path: str = None) -> Config:
    """
    Load configuration from file.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Config object
    """
    config = Config(config_path)
    config.load()
    return config
