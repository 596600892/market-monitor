"""Cross-asset correlation tracking with drift warnings.

Maintains rolling correlation estimates between pairs of asset classes
and emits warnings when correlations deviate significantly from their
historical baselines — an early signal of regime change.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from collections import defaultdict


@dataclass
class CorrelationSnapshot:
    """Correlation matrix and drift warnings for a point in time."""
    matrix: Dict[str, Dict[str, float]] = field(default_factory=dict)
    baseline: Dict[str, Dict[str, float]] = field(default_factory=dict)
    drift_warnings: List[Dict] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)


class CorrelationTracker:
    """Tracks rolling pairwise correlations between assets.

    Maintains both a short-window rolling correlation (signal) and a
    long-window baseline. When the two diverge beyond a configurable
    threshold, a drift warning is generated.

    Assets are grouped into classes: equities, bonds, commodities, crypto.
    """

    DEFAULT_WINDOW_SHORT: int = 20
    DEFAULT_WINDOW_LONG: int = 60
    DEFAULT_DRIFT_THRESHOLD: float = 0.40

    # Typical baseline correlations (risk-on environment)
    # Used as fallback when long-window history is insufficient.
    DEFAULT_BASELINE: Dict[str, Dict[str, float]] = {
        "equities": {"equities": 1.00, "bonds": -0.30, "commodities": 0.20, "crypto": 0.35},
        "bonds": {"equities": -0.30, "bonds": 1.00, "commodities": -0.10, "crypto": -0.15},
        "commodities": {"equities": 0.20, "bonds": -0.10, "commodities": 1.00, "crypto": 0.15},
        "crypto": {"equities": 0.35, "bonds": -0.15, "commodities": 0.15, "crypto": 1.00},
    }

    def __init__(
        self,
        window_short: int = DEFAULT_WINDOW_SHORT,
        window_long: int = DEFAULT_WINDOW_LONG,
        drift_threshold: float = DEFAULT_DRIFT_THRESHOLD,
    ):
        """
        Args:
            window_short: Rolling window for the live correlation signal.
            window_long: Rolling window for the correlation baseline.
            drift_threshold: Absolute z-score / delta threshold for drift warnings.
        """
        self.window_short = window_short
        self.window_long = window_long
        self.drift_threshold = drift_threshold
        self._history: Dict[str, np.ndarray] = {}

    def update(self, prices: Dict[str, float]) -> None:
        """Append the latest price snapshot to internal history.

        Args:
            prices: Symbol -> price mapping.
        """
        for symbol, price in prices.items():
            if symbol not in self._history:
                self._history[symbol] = np.array([])
            self._history[symbol] = np.append(self._history[symbol], price)

    def evaluate(
        self, prices: Dict[str, float], asset_map: Optional[Dict[str, str]] = None
    ) -> CorrelationSnapshot:
        """Compute current correlation matrix and check for drift.

        Args:
            prices: Current price snapshot.
            asset_map: Optional mapping of symbol -> asset class
                       (e.g. {'SPY': 'equities', 'TLT': 'bonds'}).
                       If omitted, symbols are classified by heuristic.

        Returns:
            CorrelationSnapshot with matrix, baseline, and drift warnings.
        """
        self.update(prices)

        if asset_map is None:
            asset_map = self._default_asset_map(prices)

        # Get returns data grouped by asset class
        class_returns, class_labels = self._class_returns(asset_map)

        short_corr = self._compute_correlation_matrix(class_returns, self.window_short)
        long_corr = self._compute_correlation_matrix(class_returns, self.window_long)

        # Fall back to default baseline if long-window data is insufficient
        if long_corr is None:
            baseline = dict(self.DEFAULT_BASELINE)
        else:
            baseline = long_corr

        if short_corr is None:
            short_corr = baseline

        drift_warnings = self._detect_drift(short_corr, baseline)

        return CorrelationSnapshot(
            matrix=short_corr,
            baseline=baseline,
            drift_warnings=drift_warnings,
            metadata={
                "window_short": self.window_short,
                "window_long": self.window_long,
                "num_observations": min(len(v) for v in self._history.values()) if self._history else 0,
            },
        )

    # ------------------------------------------------------------------
    # Internal correlation math
    # ------------------------------------------------------------------

    def _class_returns(self, asset_map: Dict[str, str]) -> Tuple[Dict[str, np.ndarray], List[str]]:
        """Aggregate per-symbol histories into asset-class return series.

        Returns:
            Tuple of (class_returns dict, class_labels list).
        """
        class_series: Dict[str, np.ndarray] = {}
        for symbol, cls in asset_map.items():
            hist = self._history.get(symbol, np.array([]))
            if len(hist) < 2:
                continue
            # Daily returns (pct change)
            returns = np.diff(hist) / hist[:-1]
            if cls not in class_series:
                class_series[cls] = returns
            else:
                # Average returns within class
                min_len = min(len(class_series[cls]), len(returns))
                if min_len > 0:
                    class_series[cls] = (
                        class_series[cls][-min_len:] + returns[-min_len:]
                    ) / 2.0

        labels = list(class_series.keys())
        return class_series, labels

    def _compute_correlation_matrix(
        self, class_returns: Dict[str, np.ndarray], window: int
    ) -> Optional[Dict[str, Dict[str, float]]]:
        """Compute pairwise rolling correlation matrix for asset classes.

        Uses the last `window` observations of each return series.
        """
        labels = list(class_returns.keys())
        if len(labels) < 2:
            return None

        # Align series to common length
        aligned = []
        for lbl in labels:
            series = class_returns[lbl]
            if len(series) < window:
                return None
            aligned.append(series[-window:])

        data = np.column_stack(aligned)
        corr_matrix = np.corrcoef(data.T)
        corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

        result: Dict[str, Dict[str, float]] = {}
        for i, lbl_i in enumerate(labels):
            result[lbl_i] = {}
            for j, lbl_j in enumerate(labels):
                result[lbl_i][lbl_j] = round(float(corr_matrix[i, j]), 4)

        return result

    def _detect_drift(
        self, current: Dict[str, Dict[str, float]], baseline: Dict[str, Dict[str, float]]
    ) -> List[Dict]:
        """Compare current correlation matrix against baseline and flag drifts.

        Returns:
            List of dicts, each with pair, current, baseline, and delta.
        """
        warnings = []
        for cls_i in current:
            for cls_j in current[cls_i]:
                if cls_i >= cls_j:
                    continue
                curr_val = current[cls_i][cls_j]
                base_val = baseline.get(cls_i, {}).get(cls_j, curr_val)
                delta = abs(curr_val - base_val)
                if delta > self.drift_threshold:
                    warnings.append({
                        "pair": f"{cls_i}-{cls_j}",
                        "current": curr_val,
                        "baseline": base_val,
                        "delta": round(delta, 4),
                        "severity": "high" if delta > self.drift_threshold * 1.5 else "medium",
                    })
        return warnings

    @staticmethod
    def _default_asset_map(prices: Dict[str, float]) -> Dict[str, str]:
        """Heuristic classification of symbols into asset classes."""
        equity_keywords = ["SPY", "QQQ", "DIA", "IWM", "XLV", "XLF", "XLK",
                           "XLI", "XLE", "XLB", "XLP", "XLY", "XLU", "XLC", "XLRE"]
        bond_keywords = ["TLT", "IEF", "SHY", "AGG", "BND", "LQD", "HYG"]
        commodity_keywords = ["GLD", "SLV", "USO", "UNG", "DBC", "GSG"]
        crypto_keywords = ["BTC", "ETH", "SOL", "BTC-USD", "ETH-USD"]

        mapping = {}
        for sym in prices:
            sym_upper = sym.upper()
            if sym_upper in equity_keywords:
                mapping[sym] = "equities"
            elif sym_upper in bond_keywords:
                mapping[sym] = "bonds"
            elif sym_upper in commodity_keywords:
                mapping[sym] = "commodities"
            elif sym_upper in crypto_keywords:
                mapping[sym] = "crypto"
            elif any(kw in sym_upper for kw in ["BTC", "ETH", "SOL", "XRP"]):
                mapping[sym] = "crypto"
            elif any(kw in sym_upper for kw in ["GLD", "SLV", "USO", "NG", "HG"]):
                mapping[sym] = "commodities"
            else:
                mapping[sym] = "equities"  # default
        return mapping
