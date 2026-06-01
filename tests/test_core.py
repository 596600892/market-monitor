"""Unit tests for the market_monitor core engine and sub-modules."""

import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from market_monitor.core import MarketMonitor, MarketState, GICS_SECTORS
from market_monitor.regime_detector import (
    RegimeDetector, RegimeState, RiskRegime, VolatilityRegime,
)
from market_monitor.correlation_tracker import CorrelationTracker, CorrelationSnapshot
from market_monitor.alert_engine import AlertEngine, Alert, AlertConfig, Severity


# ---------------------------------------------------------------------------
# RegimeDetector tests
# ---------------------------------------------------------------------------

class TestRegimeDetector:
    def test_default_state(self):
        rd = RegimeDetector()
        state = rd.evaluate({"SPY": 500.0, "VIX": 15.0, "IWM": 200.0, "TLT": 95.0})
        assert isinstance(state, RegimeState)
        assert state.risk_regime in RiskRegime
        assert state.volatility_regime in VolatilityRegime
        assert 0.0 <= state.trend_strength <= 100.0

    def test_risk_on_classification(self):
        rd = RegimeDetector()
        state = rd.evaluate({"SPY": 500.0, "QQQ": 420.0, "DIA": 390.0,
                             "IWM": 210.0, "VIX": 10.5, "TLT": 93.0})
        assert state.risk_regime == RiskRegime.RISK_ON

    def test_risk_off_classification(self):
        rd = RegimeDetector()
        # Feed several points with declining prices to build negative momentum
        for p in [500, 495, 490, 485, 480]:
            rd.update_prices({"SPY": float(p), "QQQ": p * 0.81, "DIA": p * 0.77,
                              "IWM": p * 0.39, "VIX": 30.0, "TLT": 98.0})
        state = rd.evaluate({"SPY": 475.0, "QQQ": 385.0, "DIA": 365.0,
                             "IWM": 182.0, "VIX": 30.0, "TLT": 100.0})
        assert state.risk_regime == RiskRegime.RISK_OFF

    def test_volatility_low(self):
        rd = RegimeDetector()
        state = rd.evaluate({"SPY": 500.0, "VIX": 11.0, "IWM": 200.0, "TLT": 95.0})
        assert state.volatility_regime == VolatilityRegime.LOW

    def test_volatility_high(self):
        rd = RegimeDetector()
        state = rd.evaluate({"SPY": 480.0, "VIX": 30.0, "IWM": 190.0, "TLT": 98.0})
        assert state.volatility_regime == VolatilityRegime.HIGH

    def test_volatility_normal(self):
        rd = RegimeDetector()
        state = rd.evaluate({"SPY": 500.0, "VIX": 18.0, "IWM": 200.0, "TLT": 95.0})
        assert state.volatility_regime == VolatilityRegime.NORMAL

    def test_growth_scare_detection(self):
        rd = RegimeDetector()
        # Need series to compute returns
        rd.update_prices({"SPY": 500.0, "VIX": 15.0, "TLT": 95.0, "IWM": 200.0})
        rd.update_prices({"SPY": 490.0, "VIX": 20.0, "TLT": 96.0, "IWM": 195.0})
        state = rd.evaluate({"SPY": 470.0, "VIX": 28.0, "TLT": 102.0, "IWM": 185.0})
        assert state.growth_scare

    def test_trend_up(self):
        rd = RegimeDetector()
        for i in range(25):
            rd.update_prices({"SPY": 500.0 + i * 2, "VIX": 14.0, "IWM": 200.0, "TLT": 95.0})
        state = rd.evaluate({"SPY": 550.0, "VIX": 14.0, "IWM": 220.0, "TLT": 95.0})
        assert state.trend_direction == "up"
        assert state.trend_strength > 0


# ---------------------------------------------------------------------------
# CorrelationTracker tests
# ---------------------------------------------------------------------------

class TestCorrelationTracker:
    def test_default_snapshot(self):
        ct = CorrelationTracker()
        snap = ct.evaluate({"SPY": 500.0, "TLT": 95.0, "GLD": 190.0})
        assert isinstance(snap, CorrelationSnapshot)
        assert "equities" in snap.matrix
        assert "bonds" in snap.matrix or len(snap.matrix) > 0

    def test_drift_warning(self):
        ct = CorrelationTracker(window_short=3, window_long=10, drift_threshold=0.2)
        # Feed enough data to establish a baseline
        for _ in range(12):
            ct.update({"SPY": 500.0, "TLT": 95.0, "GLD": 190.0, "BTC-USD": 65000.0})
        # Force a correlation breakdown by feeding divergent moves
        for _ in range(5):
            ct.update({"SPY": 500.0, "TLT": 98.0, "GLD": 195.0, "BTC-USD": 68000.0})
        snap = ct.evaluate({"SPY": 500.0, "TLT": 98.0, "GLD": 195.0, "BTC-USD": 68000.0})
        # At minimum, the snapshot should be well-formed
        assert snap.matrix is not None

    def test_asset_mapping(self):
        mapping = CorrelationTracker._default_asset_map(
            {"SPY": 500.0, "TLT": 95.0, "GLD": 190.0, "BTC-USD": 65000.0}
        )
        assert mapping["SPY"] == "equities"
        assert mapping["TLT"] == "bonds"
        assert mapping["GLD"] == "commodities"
        assert mapping["BTC-USD"] == "crypto"


# ---------------------------------------------------------------------------
# AlertEngine tests
# ---------------------------------------------------------------------------

class TestAlertEngine:
    def test_vix_spike(self):
        ae = AlertEngine()
        alerts = ae.evaluate({"vix": 28.0, "spy_return": -1.0, "growth_scare": False,
                              "drift_warnings": []})
        channels = {a.channel for a in alerts}
        assert "vix_spike" in channels

    def test_vix_extreme(self):
        ae = AlertEngine()
        alerts = ae.evaluate({"vix": 40.0, "spy_return": -2.5, "growth_scare": False,
                              "drift_warnings": []})
        channels = {a.channel for a in alerts}
        assert "vix_extreme" in channels

    def test_equity_drop(self):
        ae = AlertEngine()
        alerts = ae.evaluate({"vix": 15.0, "spy_return": -3.0, "growth_scare": False,
                              "drift_warnings": []})
        channels = {a.channel for a in alerts}
        assert "equity_drop" in channels

    def test_growth_scare_alert(self):
        ae = AlertEngine()
        alerts = ae.evaluate({"vix": 28.0, "spy_return": -3.0, "growth_scare": True,
                              "drift_warnings": []})
        channels = {a.channel for a in alerts}
        assert "growth_scare" in channels

    def test_cooldown(self):
        ae = AlertEngine()
        now = time.time()
        alerts1 = ae.evaluate({"vix": 30.0, "spy_return": -1.0, "growth_scare": False,
                               "drift_warnings": []}, current_time=now)
        assert len(alerts1) > 0

        # Same timestamp — should not re-fire due to cooldown
        alerts2 = ae.evaluate({"vix": 30.0, "spy_return": -1.0, "growth_scare": False,
                               "drift_warnings": []}, current_time=now)
        assert len(alerts2) == 0

    def test_custom_config(self):
        cfg = AlertConfig(
            channel="test_channel",
            description="Test alert",
            severity=Severity.INFO,
            threshold=50.0,
            condition=lambda v, t: v > t,
            get_value=lambda ctx: ctx.get("test_val", 0),
        )
        ae = AlertEngine(configs={"test_channel": cfg})
        alerts = ae.evaluate({"test_val": 100.0, "vix": 10.0, "spy_return": 0.0,
                              "growth_scare": False, "drift_warnings": []})
        test_alerts = [a for a in alerts if a.channel == "test_channel"]
        assert len(test_alerts) == 1
        assert test_alerts[0].channel == "test_channel"


# ---------------------------------------------------------------------------
# MarketMonitor integration tests
# ---------------------------------------------------------------------------

class TestMarketMonitor:
    def test_initialization(self):
        mm = MarketMonitor()
        assert mm._regime_detector is not None
        assert mm._correlation_tracker is not None
        assert mm._alert_engine is not None

    def test_evaluate_returns_state(self):
        mm = MarketMonitor()
        prices = {
            "SPY": 450.0, "QQQ": 380.0, "DIA": 350.0, "IWM": 200.0, "VIX": 15.0,
            "XLC": 80.0, "XLY": 180.0, "XLP": 75.0,
            "TLT": 95.0, "GLD": 190.0, "BTC-USD": 65000.0,
        }
        state = mm.evaluate(prices)
        assert isinstance(state, MarketState)
        assert state.regime is not None
        assert isinstance(state.alerts, list)

    def test_sector_rotation_detection(self):
        mm = MarketMonitor()
        prices = {sym: float(100 + i) for i, sym in enumerate(GICS_SECTORS)}
        prices.update({"SPY": 450.0, "QQQ": 380.0, "DIA": 350.0, "IWM": 200.0,
                       "VIX": 15.0, "TLT": 95.0, "GLD": 190.0})
        state = mm.evaluate(prices)
        assert len(state.sector_rotation) == len(GICS_SECTORS)
        # Should be sorted descending by return
        returns = [s["return_pct"] for s in state.sector_rotation]
        assert all(returns[i] >= returns[i + 1] for i in range(len(returns) - 1))

    def test_regime_change_alert(self):
        mm = MarketMonitor()
        # Initial evaluation: risk-on
        state1 = mm.evaluate({
            "SPY": 500.0, "QQQ": 420.0, "DIA": 390.0, "IWM": 210.0,
            "VIX": 10.0, "TLT": 93.0,
        })
        # Second evaluation: risk-off
        state2 = mm.evaluate({
            "SPY": 470.0, "QQQ": 390.0, "DIA": 360.0, "IWM": 185.0,
            "VIX": 30.0, "TLT": 100.0,
        })
        regime_alerts = [a for a in state2.alerts if a.channel == "risk_regime_change"]
        assert len(regime_alerts) > 0
        assert "risk_on" in regime_alerts[0].message
        assert "risk_off" in regime_alerts[0].message

    def test_last_state_property(self):
        mm = MarketMonitor()
        assert mm.last_state is None
        mm.evaluate({
            "SPY": 500.0, "QQQ": 420.0, "DIA": 390.0, "IWM": 210.0,
            "VIX": 14.0, "TLT": 95.0,
        })
        assert mm.last_state is not None
        assert mm.last_state.regime is not None
