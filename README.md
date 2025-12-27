# KernelAegis

AI-Powered Linux Kernel Behavior Predictor

KernelAegis uses machine learning to predict kernel anomalies and resource spikes before they cause system failures. Unlike reactive monitoring tools, this operates predictively.

## Features

- Predictive anomaly detection using LSTM and Isolation Forest
- Real-time system metrics collection
- Kernel log parsing and event analysis
- Configurable alert thresholds
- Low system overhead

## Installation

Requirements:
- Python 3.8+
- Linux with systemd
- Root access for log reading

```bash
git clone https://github.com/EchoSingh/kernelaegis.git
cd kernelaegis
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

## Usage

```bash
# Collect metrics
sudo kernelaegis collect --duration 24h

# Train models
kernelaegis train --data data/collected_metrics.csv

# Monitor
sudo kernelaegis monitor
```

## Structure

```
kernelaegis/
├── collector/      # System metrics and log parsing
├── ml/             # ML models and feature engineering
├── utils/          # Configuration and logging
└── cli.py          # Command-line interface
```

## Configuration

Edit `config/config.yaml` for thresholds, intervals, and model parameters.

## How It Works

1. Collects system metrics and parses kernel logs
2. Engineers time-series features from raw data
3. Trains LSTM and Isolation Forest models
4. Predicts anomalies 5-15 minutes ahead
5. Sends alerts before failures occur

## Testing

```bash
pytest tests/
```

## License

MIT License

## Author

Aditya Singh (EchoSingh)

## Notes

Requires root privileges for log access. Test in non-production environments first.
