"""End-to-end example of running the Market Monitor.

Demonstrates:
  - Initializing the monitor
  - Feeding simulated price data
  - Evaluating market state
  - Inspecting regime, correlations, alerts, and sector rotation
"""

import time
import sys
from pathlib import Path

# Ensure the package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from market_monitor.core import MarketMonitor


def simulate_price_feed():
    """Yield simulated daily price snapshots for demonstration."""
    snapshots = [
        # Risk-on environment
        {
            "SPY": 450.0, "QQQ": 380.0, "DIA": 350.0, "IWM": 200.0, "VIX": 12.5,
            "XLC": 80.0, "XLY": 180.0, "XLP": 75.0, "XLE": 70.0,
            "XLF": 95.0, "XLV": 130.0, "XLI": 105.0, "XLB": 85.0,
            "XLRE": 72.0, "XLK": 200.0, "XLU": 65.0,
            "TLT": 95.0, "IEF": 100.0, "GLD": 190.0, "USO": 75.0,
            "BTC-USD": 65000.0,
        },
        # Slight volatility increase
        {
            "SPY": 448.0, "QQQ": 377.0, "DIA": 349.0, "IWM": 198.0, "VIX": 14.0,
            "XLC": 79.5, "XLY": 179.0, "XLP": 75.5, "XLE": 71.0,
            "XLF": 94.5, "XLV": 130.5, "XLI": 104.5, "XLB": 84.5,
            "XLRE": 71.5, "XLK": 199.0, "XLU": 65.5,
            "TLT": 96.0, "IEF": 100.5, "GLD": 191.0, "USO": 74.0,
            "BTC-USD": 64000.0,
        },
        # Market sell-off / volatility spike
        {
            "SPY": 435.0, "QQQ": 365.0, "DIA": 340.0, "IWM": 190.0, "VIX": 22.0,
            "XLC": 77.0, "XLY": 173.0, "XLP": 77.0, "XLE": 68.0,
            "XLF": 91.0, "XLV": 128.0, "XLI": 101.0, "XLB": 82.0,
            "XLRE": 69.0, "XLK": 192.0, "XLU": 67.0,
            "TLT": 98.0, "IEF": 101.5, "GLD": 193.0, "USO": 72.0,
            "BTC-USD": 61000.0,
        },
        # Growth scare scenario
        {
            "SPY": 420.0, "QQQ": 350.0, "DIA": 330.0, "IWM": 180.0, "VIX": 28.0,
            "XLC": 74.0, "XLY": 167.0, "XLP": 79.0, "XLE": 65.0,
            "XLF": 87.0, "XLV": 125.0, "XLI": 97.0, "XLB": 79.0,
            "XLRE": 66.0, "XLK": 185.0, "XLU": 69.0,
            "TLT": 102.0, "IEF": 103.0, "GLD": 196.0, "USO": 68.0,
            "BTC-USD": 58000.0,
        },
    ]
    for snap in snapshots:
        yield snap


def main():
    print("=" * 64)
    print("  Market Monitor — Demo Run")
    print("=" * 64)

    monitor = MarketMonitor()

    for i, prices in enumerate(simulate_price_feed()):
        print(f"\n--- Snapshot {i + 1} ---")

        state = monitor.evaluate(prices)

        # Regime
        r = state.regime
        print(f"  Risk Regime:       {r.risk_regime.value}")
        print(f"  Volatility Regime: {r.volatility_regime.value}")
        print(f"  Growth Scare:      {r.growth_scare}")
        print(f"  Trend:             {r.trend_direction} (strength={r.trend_strength:.1f})")
        print(f"  Risk Score:        {r.risk_score:.3f}")

        # Sector rotation (top/bottom 3)
        if state.sector_rotation:
            top3 = state.sector_rotation[:3]
            bot3 = state.sector_rotation[-3:]
            top_str = ", ".join(f"{s['name']}({s['return_pct']:+.1f}%)" for s in top3)
            bot_str = ", ".join(f"{s['name']}({s['return_pct']:+.1f}%)" for s in bot3)
            print(f"  Sector Leaders:    {top_str}")
            print(f"  Sector Laggards:   {bot_str}")

        # Correlations
        if state.correlations and state.correlations.matrix:
            for cls_i, row in state.correlations.matrix.items():
                for cls_j, val in row.items():
                    if cls_i < cls_j:
                        print(f"  Corr {cls_i}-{cls_j}:     {val:.3f}")

        # Drift warnings
        if state.correlations and state.correlations.drift_warnings:
            for w in state.correlations.drift_warnings:
                print(f"  DRIFT: {w['pair']} (curr={w['current']:.3f}, base={w['baseline']:.3f}) [{w['severity']}]")

        # Alerts
        if state.alerts:
            for alert in state.alerts:
                print(f"  ALERT [{alert.severity.value.upper()}] {alert.channel}: "
                      f"{alert.message} (value={alert.value}, threshold={alert.threshold})")

        time.sleep(0.5)

    print("\n" + "=" * 64)
    print("  Demo complete.")
    print("=" * 64)


if __name__ == "__main__":
    main()
