"""
Tests for log parser.
"""

import pytest
from kernelaegis.collector.log_parser import LogParser


def test_parser_initialization():
    """Test parser initialization."""
    parser = LogParser()
    assert len(parser.patterns) > 0
    assert 'oom' in parser.patterns
    assert 'segfault' in parser.patterns


def test_parse_line_no_match():
    """Test parsing line with no kernel events."""
    parser = LogParser()
    line = "Dec 21 10:30:45 hostname systemd[1]: Starting some service..."
    
    event = parser.parse_line(line)
    assert event is None


def test_parse_line_with_match():
    """Test parsing line with kernel event."""
    parser = LogParser()
    line = "Dec 21 10:30:45 hostname kernel: Out of memory: Kill process 1234"
    
    event = parser.parse_line(line)
    assert event is not None
    assert 'oom' in event['event_types']
    assert event['severity'] == 'critical'


def test_parse_line_segfault():
    """Test parsing segfault event."""
    parser = LogParser()
    line = "Dec 21 10:30:45 hostname kernel: myapp[1234]: segfault at 0x12345678"
    
    event = parser.parse_line(line)
    assert event is not None
    assert 'segfault' in event['event_types']
    assert event['severity'] == 'high'


def test_determine_severity():
    """Test severity determination."""
    parser = LogParser()
    
    assert parser._determine_severity(['oom']) == 'critical'
    assert parser._determine_severity(['segfault']) == 'high'
    assert parser._determine_severity(['io_error']) == 'medium'


def test_event_summary():
    """Test event summary generation."""
    parser = LogParser()
    parser.events = [
        {'severity': 'critical', 'event_types': ['oom']},
        {'severity': 'high', 'event_types': ['segfault']},
        {'severity': 'high', 'event_types': ['segfault']},
    ]
    
    summary = parser.get_event_summary()
    assert summary['total_events'] == 3
    assert summary['by_severity']['critical'] == 1
    assert summary['by_severity']['high'] == 2
    assert summary['by_type']['segfault'] == 2
