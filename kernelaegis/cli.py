"""
Command-line interface for KernelAegis.
"""

import click
import sys
import pandas as pd
from pathlib import Path
from kernelaegis.utils.config import load_config
from kernelaegis.utils.logger import setup_logger
from kernelaegis.collector.system_metrics import SystemMetricsCollector
from kernelaegis.collector.log_parser import LogParser
from kernelaegis.ml.feature_engineering import FeatureEngineer
from kernelaegis.ml.anomaly_detector import AnomalyDetector

logger = None


def parse_duration(duration_str: str) -> int:
    """Parse duration string like '24h', '30m' to seconds."""
    if duration_str.endswith('h'):
        return int(duration_str[:-1]) * 3600
    elif duration_str.endswith('m'):
        return int(duration_str[:-1]) * 60
    elif duration_str.endswith('s'):
        return int(duration_str[:-1])
    else:
        return int(duration_str)


@click.group()
@click.option('--config', default='config/config.yaml', help='Configuration file path')
@click.option('--log-level', default='INFO', help='Logging level')
def cli(config, log_level):
    """KernelAegis - AI-Powered Linux Kernel Behavior Predictor"""
    global logger
    logger = setup_logger(level=log_level)
    logger.info("KernelAegis CLI started")


@cli.command()
@click.option('--duration', default='1h', help='Collection duration (e.g., 24h, 30m)')
@click.option('--interval', default=5, help='Collection interval in seconds')
@click.option('--output', default='data/collected_metrics.csv', help='Output CSV file')
def collect(duration, interval, output):
    """Collect system metrics and logs."""
    logger.info(f"Starting data collection for {duration}")
    
    # Parse duration
    duration_seconds = parse_duration(duration)
    
    # Initialize collector
    collector = SystemMetricsCollector(interval=interval)
    
    # Collect metrics
    try:
        metrics = collector.start_collection(duration_seconds=duration_seconds)
        
        # Save to CSV
        df = pd.DataFrame(metrics)
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output, index=False)
        
        logger.info(f"Collected {len(metrics)} metric snapshots")
        logger.info(f"Data saved to {output}")
        
    except KeyboardInterrupt:
        logger.info("Collection interrupted by user")
        sys.exit(0)


@cli.command()
@click.option('--tail', default=1000, help='Number of recent log lines to parse')
@click.option('--output', default='data/parsed_logs.csv', help='Output CSV file')
def parse_logs(tail, output):
    """Parse system logs for kernel events."""
    logger.info("Parsing system logs...")
    
    try:
        # Initialize parser
        parser = LogParser()
        
        # Parse logs
        events = parser.parse_all_logs(tail_lines=tail)
        
        # Get summary
        summary = parser.get_event_summary()
        logger.info(f"Event summary: {summary}")
        
        # Save to CSV
        if events:
            df = pd.DataFrame(events)
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output, index=False)
            logger.info(f"Parsed {len(events)} events, saved to {output}")
        else:
            logger.info("No kernel events found in logs")
            
    except PermissionError:
        logger.error("Permission denied. Try running with sudo.")
        sys.exit(1)


@cli.command()
@click.option('--data', required=True, help='Input CSV file with collected metrics')
@click.option('--model-dir', default='models', help='Directory to save trained models')
@click.option('--config', default='config/config.yaml', help='Configuration file')
def train(data, model_dir, config):
    """Train ML models on collected data."""
    logger.info(f"Training models on {data}")
    
    # Load configuration
    cfg = load_config(config)
    ml_config = cfg.get_ml_config()
    
    # Load data
    df = pd.read_csv(data)
    logger.info(f"Loaded {len(df)} samples")
    
    # Identify metric columns
    metric_columns = [col for col in df.columns 
                     if col not in ['timestamp'] and df[col].dtype in ['float64', 'int64']]
    
    logger.info(f"Training on {len(metric_columns)} metrics")
    
    # Train Anomaly Detector
    logger.info("Training Isolation Forest...")
    feature_engineer = FeatureEngineer()
    engineered_df = feature_engineer.engineer_features(df, metric_columns)
    
    X = engineered_df[feature_engineer.feature_names].values
    
    anomaly_detector = AnomalyDetector(
        contamination=ml_config.get('isolation_forest', {}).get('contamination', 0.1),
        n_estimators=ml_config.get('isolation_forest', {}).get('n_estimators', 100)
    )
    anomaly_detector.fit(X, feature_names=feature_engineer.feature_names)
    
    # Save models
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    anomaly_detector.save(f"{model_dir}/anomaly_detector.pkl")
    
    logger.info("✓ Models trained and saved successfully")
    
    # Show training summary
    results = anomaly_detector.detect_anomalies(X)
    logger.info(f"Training set anomaly rate: {results['anomaly_percentage']:.2f}%")


@cli.command()
@click.option('--config', default='config/config.yaml', help='Configuration file')
@click.option('--daemon', is_flag=True, help='Run as daemon')
def monitor(config, daemon):
    """Start real-time monitoring (requires sudo)."""
    logger.info("Starting real-time monitoring...")
    
    if daemon:
        logger.info("Daemon mode not yet implemented")
        # TODO: Implement daemon mode
    
    click.echo("Real-time monitoring coming soon!")
    click.echo("This will continuously monitor system metrics and predict anomalies.")


@cli.command()
@click.option('--port', default=8080, help='Dashboard port')
@click.option('--host', default='0.0.0.0', help='Dashboard host')
def dashboard(port, host):
    """Start visualization dashboard."""
    logger.info(f"Starting dashboard on {host}:{port}")
    
    click.echo("Dashboard coming soon!")
    click.echo(f"Will be available at http://{host}:{port}")


@cli.command()
def version():
    """Show version information."""
    from kernelaegis import __version__
    click.echo(f"KernelAegis version {__version__}")


def main():
    """Main entry point."""
    cli()


if __name__ == '__main__':
    main()
