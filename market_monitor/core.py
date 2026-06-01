"""Core market monitoring engine.

Orchestrates data ingestion, regime detection, correlation tracking, and
alert generation. Maintains a snapshot of current market state and delegates
to specialized sub-modules for classification and analysis.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import time

from .regime_detector import RegimeDetector, RegimeState
from .correlation_tracker import CorrelationTracker, CorrelationSnapshot
from .alert_engine import AlertEngine, Alert, AlertConfig, Severity


# GICS sector ETF symbols
GICS_SECTORS: Dict[str, str] = {
    "XLC": "Communication Services",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLE": "Energy",
    "XLF": "Financials",
    "XLV": "Health Care",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLK": "Technology",
    "XLU": "Utilities",
}

# Primary index tracking symbols
PRIMARY_INDICES: Dict[str, str] = {
    "SPY": "S&P 500",
    "QQQ": "NASDAQ 100",
    "DIA": "Dow Jones Industrial Average",
    "IWM": "Russell 2000",
    "VIX": "CBOE Volatility Index",
}

# Cross-asset symbols
CROSS_ASSET_SYMBOLS: Dict[str, str] = {
    "TLT": "20+ Year Treasury Bonds",
    "IEF": "7-10 Year Treasury Bonds",
    "GLD": "Gold",
    "USO": "Crude Oil",
    "BTC-USD": "Bitcoin",
}


@dataclass
class MarketState:
    """Complete snapshot of current market conditions."""
    indices: Dict[str, float] = field(default_factory=dict)
    sectors: Dict[str, float] = field(default_factory=dict)
    cross_asset: Dict[str, float] = field(default_factory=dict)
    regime: Optional[RegimeState] = None
    correlations: Optional[CorrelationSnapshot] = None
    alerts: List[Alert] = field(default_factory=list)
    sector_rotation: List[Dict] = field(default_factory=list)
    timestamp: float = 0.0


class MarketMonitor:
    """Central orchestrator for market monitoring, regime detection, and alerts.

    Usage:
        monitor = MarketMonitor()
        monitor.update_prices({
            "SPY": 450.0, "QQQ": 380.0, "DIA": 350.0,
            "IWM": 200.0, "VIX": 15.0,
            "XLC": 80.0, "XLY": 180.0, "XLP": 75.0,
            "TLT": 95.0, "GLD": 190.0,
        })
        state = monitor.evaluate()
        print(state.regime.risk_regime)
        print(state.alerts)
    """

    def __init__(
        self,
        regime_lookback: int = 20,
        corr_window_short: int = 20,
        corr_window_long: int = 60,
        corr_drift_threshold: float = 0.40,
        alert_configs: Optional[Dict[str, AlertConfig]] = None,
    ):
        """
        Args:
            regime_lookback: Periods for regime detector trend calculations.
            corr_window_short: Short window for correlation signal.
            corr_window_long: Long window for correlation baseline.
            corr_drift_threshold: Threshold for correlation drift warnings.
            alert_configs: Optional custom alert configurations.
        """
        self._regime_detector = RegimeDetector(lookback=regime_lookback)
        self._correlation_tracker = CorrelationTracker(
            window_short=corr_window_short,
            window_long=corr_window_long,
            drift_threshold=corr_drift_threshold,
        )
        self._alert_engine = AlertEngine(configs=alert_configs)

        self._last_state: Optional[MarketState] = None
        self._prev_regime_label: Optional[str] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_prices(self, prices: Dict[str, float]) -> None:
        """Feed the latest price snapshot to all sub-modules.

        Args:
            prices: Dict of symbol -> latest price. Can include indices,
                    sector ETFs, and cross-asset instruments.
        """
        self._regime_detector.evaluate(prices)
        self._correlation_tracker.update(prices)

    def evaluate(self, prices: Optional[Dict[str, float]] = None) -> MarketState:
        """Run the full evaluation pipeline and return the current market state.

        Steps:
            1. Update prices (if provided)
            2. Detect market regime
            3. Track correlations
            4. Detect sector rotation
            5. Generate alerts
            6. Package into MarketState

        Args:
            prices: Optional price snapshot. If omitted, uses last known prices.

        Returns:
            A MarketState dataclass with all analysis results.
        """
        if prices is not None:
            self.update_prices(prices)
        elif self._last_state is None:
            raise ValueError(
                "No prices provided and no prior state available. "
                "Call evaluate(prices=...) with initial data."
            )

        ctx = prices or (self._last_state.indices if self._last_state else {})

        # 1. Regime detection
        regime = self._regime_detector.evaluate(ctx)

        # 2. Correlation tracking
        correlations = self._correlation_tracker.evaluate(ctx)

        # 3. Sector rotation
        sector_rotation = self._detect_sector_rotation(ctx)

        # 4. Alert generation
        alert_context = self._build_alert_context(regime, correlations, ctx)
        alerts = self._alert_engine.evaluate(
            alert_context, current_time=time.time()
        )

        # 5. Regime change alert (side-channel)
        regime_change_alert = self._check_regime_change(regime)
        if regime_change_alert:
            alerts.append(regime_change_alert)

        # Partition prices into categories
        indices, sectors, cross_asset = self._categorize_prices(ctx)

        state = MarketState(
            indices=indices,
            sectors=sectors,
            cross_asset=cross_asset,
            regime=regime,
            correlations=correlations,
            alerts=alerts,
            sector_rotation=sector_rotation,
            timestamp=time.time(),
        )

        self._last_state = state
        self._prev_regime_label = regime.risk_regime.value
        return state

    @property
    def last_state(self) -> Optional[MarketState]:
        """The most recently evaluated market state."""
        return self._last_state

    # ------------------------------------------------------------------
    # Sector rotation
    # ------------------------------------------------------------------

    def _detect_sector_rotation(self, prices: Dict[str, float]) -> List[Dict]:
        """Detect sector rotation by computing period returns for each sector.

        Returns a list of dicts sorted by performance (best first), with
        relative-strength classification.
        """
        results = []
        for sym, name in GICS_SECTORS.items():
            price = prices.get(sym)
            if price is None:
                continue
            # Use regime detector's internal price history for return calc
            hist = self._regime_detector._price_history.get(sym, [price])
            ret = self._regime_detector._period_return(hist)
            results.append({
                "symbol": sym,
                "name": name,
                "return_pct": round(ret, 2),
                "price": price,
            })

        results.sort(key=lambda r: r["return_pct"], reverse=True)

        # Tag leaders and laggards
        if len(results) >= 5:
            top_return = results[0]["return_pct"]
            for r in results:
                spread = r["return_pct"] - top_return
                if spread >= -1.0:
                    r["relative_strength"] = "leader"
                elif spread <= -5.0:
                    r["relative_strength"] = "laggard"
                else:
                    r["relative_strength"] = "neutral"

        return results

    # ------------------------------------------------------------------
    # Alert context builder
    # ------------------------------------------------------------------

    def _build_alert_context(
        self,
        regime: RegimeState,
        correlations: CorrelationSnapshot,
        prices: Dict[str, float],
    ) -> Dict:
        """Assemble a flat context dict consumed by AlertEngine."""
        return {
            "vix": prices.get("VIX", 15.0),
            "spy_return": regime.details.get("spx_return_pct", 0.0),
            "growth_scare": regime.growth_scare,
            "risk_regime": regime.risk_regime.value,
            "volatility_regime": regime.volatility_regime.value,
            "drift_warnings": correlations.drift_warnings,
            "num_drift_warnings": len(correlations.drift_warnings),
            "trend_strength": regime.trend_strength,
            "trend_direction": regime.trend_direction,
        }

    def _check_regime_change(self, regime: RegimeState) -> Optional[Alert]:
        """Detect a change in risk regime and return an alert if so."""
        if self._prev_regime_label is None:
            return None
        current = regime.risk_regime.value
        if current != self._prev_regime_label:
            return Alert(
                channel="risk_regime_change",
                message=f"Risk regime shifted: {self._prev_regime_label} -> {current}",
                severity=Severity.INFO,
                value=0.0,
                threshold=0.0,
                timestamp=time.time(),
            )
        return None

    # ------------------------------------------------------------------
    # Price categorization
    # ------------------------------------------------------------------

    @staticmethod
    def _categorize_prices(prices: Dict[str, float]) -> Tuple[Dict, Dict, Dict]:
        """Partition a price dict into indices, sectors, and cross-asset."""
        indices = {}
        sectors = {}
        cross_asset = {}
        for sym, price in prices.items():
            if sym in PRIMARY_INDICES:
                indices[sym] = price
            elif sym in GICS_SECTORS:
                sectors[sym] = price
            else:
                cross_asset[sym] = price
        return indices, sectors, cross_asset
