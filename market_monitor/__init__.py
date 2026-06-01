"""Market Monitor — real-time financial market monitoring and regime detection."""

from .core import MarketMonitor
from .regime_detector import RegimeDetector
from .correlation_tracker import CorrelationTracker
from .alert_engine import AlertEngine

__version__ = "0.1.0"
__all__ = [
    "MarketMonitor",
    "RegimeDetector",
    "CorrelationTracker",
    "AlertEngine",
]
