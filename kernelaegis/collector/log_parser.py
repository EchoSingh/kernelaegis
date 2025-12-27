"""
Log parser module.
Parses system logs for kernel events and anomalies.
"""

import re
import logging
from typing import List, Dict, Pattern
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class LogParser:
    """Parser for Linux system logs."""
    
    # Common kernel event patterns
    DEFAULT_PATTERNS = {
        'oom': r'Out of memory',
        'segfault': r'segfault at',
        'kernel_panic': r'Kernel panic',
        'cpu_stuck': r'CPU.*stuck',
        'hung_task': r'hung_task',
        'io_error': r'I/O error',
        'fs_error': r'(EXT4-fs|XFS|Btrfs).*error',
        'hardware_error': r'Hardware Error',
        'temperature': r'temperature above threshold',
        'disk_error': r'ata.*error',
    }
    
    def __init__(self, log_files: List[str] = None, custom_patterns: Dict[str, str] = None):
        """
        Initialize the log parser.
        
        Args:
            log_files: List of log file paths to monitor
            custom_patterns: Additional regex patterns to match
        """
        self.log_files = log_files or [
            '/var/log/syslog',
            '/var/log/kern.log',
            '/var/log/messages',
        ]
        
        # Compile patterns for efficiency
        self.patterns: Dict[str, Pattern] = {}
        patterns = {**self.DEFAULT_PATTERNS, **(custom_patterns or {})}
        
        for name, pattern in patterns.items():
            try:
                self.patterns[name] = re.compile(pattern, re.IGNORECASE)
            except re.error as e:
                logger.error(f"Invalid regex pattern '{name}': {e}")
        
        self.events: List[Dict] = []
        
    def parse_line(self, line: str, source_file: str = None) -> Dict:
        """
        Parse a single log line for kernel events.
        
        Args:
            line: Log line to parse
            source_file: Source log file
            
        Returns:
            Parsed event dict or None
        """
        # Try to extract timestamp
        timestamp = self._extract_timestamp(line)
        
        # Check against all patterns
        matched_events = []
        for event_type, pattern in self.patterns.items():
            if pattern.search(line):
                matched_events.append(event_type)
        
        if matched_events:
            return {
                'timestamp': timestamp or datetime.now().isoformat(),
                'source_file': source_file,
                'event_types': matched_events,
                'raw_line': line.strip(),
                'severity': self._determine_severity(matched_events),
            }
        
        return None
    
    def _extract_timestamp(self, line: str) -> str:
        """Extract timestamp from log line."""
        # Common syslog format: "Dec 21 10:30:45"
        timestamp_pattern = r'(\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})'
        match = re.search(timestamp_pattern, line)
        
        if match:
            try:
                # Parse and add current year
                ts_str = match.group(1)
                year = datetime.now().year
                ts = datetime.strptime(f"{year} {ts_str}", "%Y %b %d %H:%M:%S")
                return ts.isoformat()
            except ValueError:
                pass
        
        return None
    
    def _determine_severity(self, event_types: List[str]) -> str:
        """Determine severity based on event types."""
        critical_events = ['kernel_panic', 'oom', 'hardware_error']
        high_events = ['segfault', 'cpu_stuck', 'hung_task']
        
        for event_type in event_types:
            if event_type in critical_events:
                return 'critical'
            elif event_type in high_events:
                return 'high'
        
        return 'medium'
    
    def parse_file(self, file_path: str, tail_lines: int = None) -> List[Dict]:
        """
        Parse a log file for kernel events.
        
        Args:
            file_path: Path to log file
            tail_lines: Only parse last N lines (None for all)
            
        Returns:
            List of parsed events
        """
        events = []
        
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                if tail_lines:
                    # Read last N lines efficiently
                    lines = self._tail_file(f, tail_lines)
                else:
                    lines = f.readlines()
                
                for line in lines:
                    event = self.parse_line(line, source_file=file_path)
                    if event:
                        events.append(event)
                        
        except FileNotFoundError:
            logger.warning(f"Log file not found: {file_path}")
        except PermissionError:
            logger.error(f"Permission denied reading: {file_path}")
        except Exception as e:
            logger.error(f"Error parsing file {file_path}: {e}")
        
        return events
    
    def _tail_file(self, file_obj, lines: int = 100) -> List[str]:
        """Read last N lines from file efficiently."""
        BLOCK_SIZE = 1024
        file_obj.seek(0, 2)  # Go to end
        file_size = file_obj.tell()
        
        blocks = []
        lines_found = 0
        block_end = file_size
        
        while block_end > 0 and lines_found < lines:
            block_start = max(0, block_end - BLOCK_SIZE)
            file_obj.seek(block_start)
            block_data = file_obj.read(block_end - block_start)
            blocks.append(block_data)
            
            lines_found += block_data.count('\n')
            block_end = block_start
        
        all_data = ''.join(reversed(blocks))
        return all_data.splitlines()[-lines:]
    
    def parse_all_logs(self, tail_lines: int = 1000) -> List[Dict]:
        """
        Parse all configured log files.
        
        Args:
            tail_lines: Only parse last N lines from each file
            
        Returns:
            Aggregated list of events
        """
        logger.info(f"Parsing {len(self.log_files)} log files")
        all_events = []
        
        for log_file in self.log_files:
            events = self.parse_file(log_file, tail_lines=tail_lines)
            all_events.extend(events)
            logger.debug(f"Found {len(events)} events in {log_file}")
        
        # Sort by timestamp
        all_events.sort(key=lambda x: x['timestamp'])
        
        logger.info(f"Total events found: {len(all_events)}")
        self.events = all_events
        return all_events
    
    def get_events_by_severity(self, severity: str) -> List[Dict]:
        """Filter events by severity level."""
        return [e for e in self.events if e['severity'] == severity]
    
    def get_events_by_type(self, event_type: str) -> List[Dict]:
        """Filter events by type."""
        return [e for e in self.events if event_type in e['event_types']]
    
    def get_event_summary(self) -> Dict[str, int]:
        """Get summary statistics of events."""
        summary = {
            'total_events': len(self.events),
            'by_severity': {},
            'by_type': {},
        }
        
        for event in self.events:
            # Count by severity
            severity = event['severity']
            summary['by_severity'][severity] = summary['by_severity'].get(severity, 0) + 1
            
            # Count by type
            for event_type in event['event_types']:
                summary['by_type'][event_type] = summary['by_type'].get(event_type, 0) + 1
        
        return summary
