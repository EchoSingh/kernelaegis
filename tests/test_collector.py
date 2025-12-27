"""
Tests for system metrics collector.
"""

import pytest
from kernelaegis.collector.system_metrics import SystemMetricsCollector


def test_collector_initialization():
    """Test collector initialization."""
    collector = SystemMetricsCollector(interval=5)
    assert collector.interval == 5
    assert collector.metrics_history == []


def test_collect_cpu_metrics():
    """Test CPU metrics collection."""
    collector = SystemMetricsCollector()
    metrics = collector.collect_cpu_metrics()
    
    assert 'cpu_usage' in metrics
    assert 'cpu_frequency' in metrics
    assert 'load_average_1' in metrics
    assert metrics['cpu_usage'] >= 0
    assert metrics['cpu_usage'] <= 100


def test_collect_memory_metrics():
    """Test memory metrics collection."""
    collector = SystemMetricsCollector()
    metrics = collector.collect_memory_metrics()
    
    assert 'memory_total' in metrics
    assert 'memory_available' in metrics
    assert 'memory_percent' in metrics
    assert metrics['memory_percent'] >= 0
    assert metrics['memory_percent'] <= 100


def test_collect_all_metrics():
    """Test collecting all metrics."""
    collector = SystemMetricsCollector()
    metrics = collector.collect_all_metrics()
    
    assert 'timestamp' in metrics
    assert 'cpu_usage' in metrics
    assert 'memory_percent' in metrics
    assert 'disk_read_bytes' in metrics
    assert 'network_bytes_sent' in metrics
    assert len(metrics) > 10


def test_metrics_history():
    """Test metrics history tracking."""
    collector = SystemMetricsCollector()
    metrics = collector.collect_all_metrics()
    collector.metrics_history.append(metrics)
    
    assert len(collector.get_metrics_history()) == 1
    
    collector.clear_history()
    assert len(collector.get_metrics_history()) == 0
