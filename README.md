# Market Monitor

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

**Real-time financial market monitoring, regime detection, anomaly alerts, and cross-asset correlation tracking.**

Market Monitor is a Python framework for tracking financial market conditions across multiple asset classes. It continuously monitors equity indices, sectors, volatility, bonds, commodities, and cryptocurrencies to classify the prevailing market regime, detect anomalous moves, and generate actionable alerts.

---

## Features

### Real-Time Market Monitoring
Track major equity indices including S&P 500, NASDAQ, Dow Jones, Russell 2000, and the VIX volatility index. Monitor all 11 GICS sectors for rotation and relative-strength shifts.

### Market Regime Detection
Classify the market environment into actionable regimes:
- **Risk-On / Risk-Off** — determine whether capital is flowing into or out of risk assets
- **Growth Scare** — detect sharp repricing of growth expectations across rates and equities
- **Volatility Regime** — classify volatility as low, normal, or elevated
- **Trend Strength** — measure momentum persistence using moving-average and ADX-style analysis

### Anomaly Alerts
Generate intelligent alerts when market behavior deviates from statistical norms. Configurable thresholds prevent alert fatigue while ensuring critical moves are never missed.

### Cross-Asset Correlation Tracking
Track rolling correlations between stocks, bonds, commodities, and cryptocurrencies. Receive drift warnings when established correlation relationships break down — often an early warning of regime change.

### Prediction Engine Integration
Designed to feed structured market-state signals into downstream prediction models, enabling context-aware forecasting.

---

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Quick Start

```python
from market_monitor.core import MarketMonitor

monitor = MarketMonitor()
monitor.update_prices({
    "SPY": 450.0,
    "QQQ": 380.0,
    "DIA": 350.0,
    "IWM": 200.0,
    "VIX": 15.0,
})
state = monitor.evaluate()
print(state.regime)
print(state.alerts)
```

---

## Architecture

```
market_monitor/
  __init__.py            # Package init, exports public API
  core.py                # MarketMonitor orchestration engine
  regime_detector.py     # Regime classification logic
  correlation_tracker.py # Rolling correlation + drift detection
  alert_engine.py        # Threshold-based alert generation
examples/
  run_monitor.py         # End-to-end usage example
tests/
  test_core.py           # Unit tests
```

### Modules

| Module | Responsibility |
|---|---|
| `core.py` | Central engine. Coordinates data ingestion, delegates to sub-modules, stores market state. |
| `regime_detector.py` | Classifies risk-on/off, volatility regime, growth scare, trend strength. |
| `correlation_tracker.py` | Maintains rolling correlation windows, emits drift warnings on breakdowns. |
| `alert_engine.py` | Compares current readings against configurable thresholds, generates alerts with severity. |

---

## License

MIT
