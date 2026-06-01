"""Market regime detection module.

Provides classification of the current market environment across multiple
dimensions: risk appetite, volatility, growth expectations, and trend strength.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum

import numpy as np


class RiskRegime(Enum):
    RISK_ON = "risk_on"
    RISK_OFF = "risk_off"
    NEUTRAL = "neutral"


class VolatilityRegime(Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


@dataclass
class RegimeState:
    """Snapshot of the current market regime across all dimensions."""
    risk_regime: RiskRegime = RiskRegime.NEUTRAL
    volatility_regime: VolatilityRegime = VolatilityRegime.NORMAL
    growth_scare: bool = False
    trend_strength: float = 0.0          # 0–100 scale
    trend_direction: str = "flat"        # up / down / flat
    risk_score: float = 0.0              # -1 (risk-off) to +1 (risk-on)
    volatility_score: float = 0.0        # 0 (low) to 1 (high)
    details: Dict[str, float] = field(default_factory=dict)


class RegimeDetector:
    """Detects and classifies market regimes from price and volatility data.

    Uses a combination of momentum, volatility percentile, and cross-asset
    relationships to classify the current environment.
    """

    # VIX thresholds for volatility regime classification (VIX price levels)
    VIX_LOW_CAP: float = 13.0
    VIX_HIGH_CAP: float = 25.0

    # Growth scare: VIX spike relative to 10Y yield compression
    GROWTH_SCARE_VIX_THRESHOLD: float = 22.0
    GROWTH_SCARE_YIELD_DROP: float = -0.15  # 15 bps drop in 10Y

    # Trend strength thresholds (scaled 0–100)
    TREND_WEAK: float = 25.0
    TREND_MODERATE: float = 50.0
    TREND_STRONG: float = 75.0

    def __init__(self, lookback: int = 20):
        """
        Args:
            lookback: Number of periods for trend and volatility calculations.
        """
        self.lookback = lookback
        self._price_history: Dict[str, np.ndarray] = {}

    def update_prices(self, prices: Dict[str, float]) -> None:
        """Feed the latest price snapshot into the detector.

        Args:
            prices: Dict of symbol -> latest price.
        """
        for symbol, price in prices.items():
            if symbol not in self._price_history:
                self._price_history[symbol] = np.array([])
            self._price_history[symbol] = np.append(
                self._price_history[symbol], price
            )[-self.lookback * 2:]  # keep a buffer

    def evaluate(self, prices: Dict[str, float]) -> RegimeState:
        """Run all detection logic and return the current regime state.

        Args:
            prices: Current price snapshot (symbol -> price).

        Returns:
            A RegimeState dataclass with all regime classifications.
        """
        self.update_prices(prices)
        vix = prices.get("VIX", 15.0)
        spx = prices.get("SPY", 500.0)
        spy_hist = self._price_history.get("SPY", np.array([spx]))
        vix_hist = self._price_history.get("VIX", np.array([vix]))

        risk_score = self._compute_risk_score(prices)
        vol_score = self._compute_volatility_score(vix, vix_hist)
        trend_strength, trend_dir = self._compute_trend(spy_hist)
        growth_scare = self._detect_growth_scare(prices)

        return RegimeState(
            risk_regime=self._classify_risk(risk_score),
            volatility_regime=self._classify_volatility(vix),
            growth_scare=growth_scare,
            trend_strength=trend_strength,
            trend_direction=trend_dir,
            risk_score=round(risk_score, 4),
            volatility_score=round(vol_score, 4),
            details={
                "vix": vix,
                "spx_return_pct": self._period_return(spy_hist),
                "vix_percentile": self._percentile_rank(vix, vix_hist),
                "trend_strength": round(trend_strength, 2),
            },
        )

    # ------------------------------------------------------------------
    # Internal detection logic
    # ------------------------------------------------------------------

    def _compute_risk_score(self, prices: Dict[str, float]) -> float:
        """Compute a composite risk score from -1 (risk-off) to +1 (risk-on).

        Combines VIX level, equity momentum, and relative performance.
        """
        vix = prices.get("VIX", 15.0)
        spy = prices.get("SPY", 500.0)
        spy_hist = self._price_history.get("SPY", np.array([spy]))
        iwm = prices.get("IWM", 200.0)
        iwm_hist = self._price_history.get("IWM", np.array([iwm]))

        # VIX contribution: low VIX => risk-on, high VIX => risk-off
        vix_score = np.clip(1.0 - (vix - 10.0) / 20.0, -1.0, 1.0)

        # Equity momentum contribution
        spy_ret = self._period_return(spy_hist)
        mom_score = np.clip(spy_ret / 5.0, -1.0, 1.0)

        # Small-cap relative performance (risk-on signal)
        iwm_ret = self._period_return(iwm_hist)
        rel_score = np.clip((iwm_ret - spy_ret) / 3.0, -1.0, 1.0)

        return 0.5 * vix_score + 0.35 * mom_score + 0.15 * rel_score

    def _compute_volatility_score(self, vix: float, history: np.ndarray) -> float:
        """Score volatility on a 0 (low) to 1 (high) scale."""
        pctl = self._percentile_rank(vix, history)
        return float(np.clip(pctl, 0.0, 1.0))

    def _compute_trend(self, prices: np.ndarray) -> tuple:
        """Calculate trend strength (0–100) and direction.

        Uses a simplified ADX-style approach comparing short and long
        moving-average separation.
        """
        if len(prices) < 10:
            return 0.0, "flat"

        short_ma = np.mean(prices[-min(5, len(prices)):])
        long_ma = np.mean(prices[-min(20, len(prices)):])

        if long_ma == 0:
            return 0.0, "flat"

        diff_pct = (short_ma - long_ma) / long_ma * 100.0
        strength = min(abs(diff_pct) * 10.0, 100.0)
        direction = "up" if diff_pct > 0.5 else ("down" if diff_pct < -0.5 else "flat")
        return strength, direction

    def _detect_growth_scare(self, prices: Dict[str, float]) -> bool:
        """Detect a growth scare: sharp VIX spike + falling yields.

        A growth scare occurs when markets abruptly reprice growth
        expectations downward — equities fall, volatility spikes, and
        long-term yields drop on rate-cut expectations.
        """
        vix = prices.get("VIX", 15.0)
        tlt = prices.get("TLT", 90.0)
        spy = prices.get("SPY", 500.0)

        tlt_hist = self._price_history.get("TLT", np.array([tlt]))
        spy_hist = self._price_history.get("SPY", np.array([spy]))

        vix_elevated = vix >= self.GROWTH_SCARE_VIX_THRESHOLD

        tlt_return = self._period_return(tlt_hist)
        bonds_rallying = tlt_return > 2.0  # yields dropping

        spy_decline = self._period_return(spy_hist) < -2.0

        return vix_elevated and bonds_rallying and spy_decline

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_risk(score: float) -> RiskRegime:
        if score > 0.3:
            return RiskRegime.RISK_ON
        elif score < -0.3:
            return RiskRegime.RISK_OFF
        return RiskRegime.NEUTRAL

    @staticmethod
    def _classify_volatility(vix: float) -> VolatilityRegime:
        if vix < 13.0:
            return VolatilityRegime.LOW
        elif vix > 25.0:
            return VolatilityRegime.HIGH
        return VolatilityRegime.NORMAL

    @staticmethod
    def _period_return(series: np.ndarray) -> float:
        if len(series) < 2:
            return 0.0
        return (series[-1] / series[0] - 1.0) * 100.0

    @staticmethod
    def _percentile_rank(value: float, history: np.ndarray) -> float:
        if len(history) < 2:
            return 0.5
        return float(np.mean(history <= value))
