"""
System metrics collector module.
Collects CPU, memory, disk, network, and other system metrics.
"""

import time
from typing import Dict, List
from datetime import datetime
import psutil
import logging

logger = logging.getLogger(__name__)


class SystemMetricsCollector:
    """Collects various system metrics using psutil."""
    
    def __init__(self, interval: int = 5):
        """
        Initialize the metrics collector.
        
        Args:
            interval: Collection interval in seconds
        """
        self.interval = interval
        self.metrics_history: List[Dict] = []
        
    def collect_cpu_metrics(self) -> Dict[str, float]:
        """Collect CPU-related metrics."""
        try:
            cpu_percent = psutil.cpu_percent(interval=1, percpu=False)
            cpu_freq = psutil.cpu_freq()
            load_avg = psutil.getloadavg()
            
            return {
                'cpu_usage': cpu_percent,
                'cpu_frequency': cpu_freq.current if cpu_freq else 0.0,
                'load_average_1': load_avg[0],
                'load_average_5': load_avg[1],
                'load_average_15': load_avg[2],
                'cpu_count': psutil.cpu_count(),
            }
        except Exception as e:
            logger.error(f"Error collecting CPU metrics: {e}")
            return {}
    
    def collect_memory_metrics(self) -> Dict[str, float]:
        """Collect memory-related metrics."""
        try:
            mem = psutil.virtual_memory()
            swap = psutil.swap_memory()
            
            return {
                'memory_total': mem.total / (1024 ** 3),  # GB
                'memory_available': mem.available / (1024 ** 3),  # GB
                'memory_used': mem.used / (1024 ** 3),  # GB
                'memory_percent': mem.percent,
                'swap_total': swap.total / (1024 ** 3),  # GB
                'swap_used': swap.used / (1024 ** 3),  # GB
                'swap_percent': swap.percent,
            }
        except Exception as e:
            logger.error(f"Error collecting memory metrics: {e}")
            return {}
    
    def collect_disk_metrics(self) -> Dict[str, float]:
        """Collect disk I/O metrics."""
        try:
            disk_io = psutil.disk_io_counters()
            
            return {
                'disk_read_bytes': disk_io.read_bytes / (1024 ** 2),  # MB
                'disk_write_bytes': disk_io.write_bytes / (1024 ** 2),  # MB
                'disk_read_count': disk_io.read_count,
                'disk_write_count': disk_io.write_count,
                'disk_read_time': disk_io.read_time,
                'disk_write_time': disk_io.write_time,
            }
        except Exception as e:
            logger.error(f"Error collecting disk metrics: {e}")
            return {}
    
    def collect_network_metrics(self) -> Dict[str, float]:
        """Collect network I/O metrics."""
        try:
            net_io = psutil.net_io_counters()
            
            return {
                'network_bytes_sent': net_io.bytes_sent / (1024 ** 2),  # MB
                'network_bytes_recv': net_io.bytes_recv / (1024 ** 2),  # MB
                'network_packets_sent': net_io.packets_sent,
                'network_packets_recv': net_io.packets_recv,
                'network_errors_in': net_io.errin,
                'network_errors_out': net_io.errout,
                'network_drops_in': net_io.dropin,
                'network_drops_out': net_io.dropout,
            }
        except Exception as e:
            logger.error(f"Error collecting network metrics: {e}")
            return {}
    
    def collect_system_metrics(self) -> Dict[str, float]:
        """Collect other system metrics."""
        try:
            boot_time = datetime.fromtimestamp(psutil.boot_time())
            uptime = (datetime.now() - boot_time).total_seconds()
            
            return {
                'uptime_hours': uptime / 3600,
                'process_count': len(psutil.pids()),
                'context_switches': psutil.cpu_stats().ctx_switches,
                'interrupts': psutil.cpu_stats().interrupts,
            }
        except Exception as e:
            logger.error(f"Error collecting system metrics: {e}")
            return {}
    
    def collect_all_metrics(self) -> Dict[str, any]:
        """Collect all system metrics at once."""
        metrics = {
            'timestamp': datetime.now().isoformat(),
        }
        
        # Collect from all sources
        metrics.update(self.collect_cpu_metrics())
        metrics.update(self.collect_memory_metrics())
        metrics.update(self.collect_disk_metrics())
        metrics.update(self.collect_network_metrics())
        metrics.update(self.collect_system_metrics())
        
        logger.debug(f"Collected {len(metrics)} metrics")
        return metrics
    
    def start_collection(self, duration_seconds: int = None) -> List[Dict]:
        """
        Start continuous metric collection.
        
        Args:
            duration_seconds: How long to collect (None for indefinite)
            
        Returns:
            List of collected metrics
        """
        logger.info(f"Starting metrics collection (interval={self.interval}s)")
        start_time = time.time()
        
        try:
            while True:
                metrics = self.collect_all_metrics()
                self.metrics_history.append(metrics)
                
                # Check if duration limit reached
                if duration_seconds and (time.time() - start_time) >= duration_seconds:
                    break
                
                time.sleep(self.interval)
                
        except KeyboardInterrupt:
            logger.info("Collection interrupted by user")
        
        logger.info(f"Collected {len(self.metrics_history)} metric snapshots")
        return self.metrics_history
    
    def get_metrics_history(self) -> List[Dict]:
        """Get the collected metrics history."""
        return self.metrics_history
    
    def clear_history(self):
        """Clear the metrics history."""
        self.metrics_history = []
        logger.debug("Metrics history cleared")
