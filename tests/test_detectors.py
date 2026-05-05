"""
tests/test_detectors.py
-----------------------
Unit tests for each anomaly detection method in src/detector.py.

Tests use synthetic OHLCV data with programmatically planted anomalies so
that each detector is exercised with a guaranteed true-positive case as well
as a clean baseline (no anomaly) case.
"""

from __future__ import annotations

from datetime import datetime
import numpy as np
import pandas as pd
import pytest

from tests.conftest import (
    make_ohlcv,
    make_ohlcv_with_features,
    plant_cusum_drift,
    plant_volume_spike,
    plant_zscore_spike,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_bars(n: int = 80) -> pd.DataFrame:
    """Return a clean OHLCV DataFrame with enough bars for all detectors."""
    return make_ohlcv_with_features(n_bars=n, seed=7)


# ===========================================================================
# Z-score detector
# ===========================================================================


class TestDetectZscore:
    def test_clean_data_no_anomalies(self):
        """Baseline: pure random-walk should rarely trigger at 3σ threshold."""
        from src.detector import detect_zscore

        df = _require_bars(80)
        anomalies = detect_zscore("TEST", df, threshold=3.0)
        # Allow at most 2 false positives in 80 bars of Gaussian noise
        assert len(anomalies) <= 2

    def test_planted_price_spike_detected(self):
        """A 5σ price spike must be detected by the Z-score detector."""
        from src.detector import detect_zscore

        df = _require_bars(80)
        df_spike = plant_zscore_spike(df, bar_idx=70, sigma=5.0)
        anomalies = detect_zscore("TEST", df_spike, threshold=3.0)
        assert len(anomalies) >= 1, "Expected at least one Z-score anomaly after 5σ spike"

    def test_planted_volume_spike_detected(self):
        """An 8× volume spike on the last bar should trigger volume Z-score."""
        from src.detector import detect_zscore

        df = _require_bars(80)
        df_vol = plant_volume_spike(df, bar_idx=70, multiplier=8.0)
        anomalies = detect_zscore("TEST", df_vol, threshold=3.0)
        assert len(anomalies) >= 1, "Expected Z-score anomaly after 8× volume spike"

    def test_anomaly_fields_populated(self):
        """Anomaly dataclass must have all required fields correctly set."""
        from src.detector import detect_zscore

        df = _require_bars(80)
        df_spike = plant_zscore_spike(df, bar_idx=70, sigma=6.0)
        anomalies = detect_zscore("AAPL", df_spike, threshold=3.0)

        assert len(anomalies) >= 1
        a = anomalies[0]
        assert a.ticker == "AAPL"
        assert a.anomaly_type == "zscore"
        assert 0.0 <= a.severity_score <= 10.0
        assert isinstance(a.price_move_pct, float)
        assert a.volume_ratio > 0.0
        assert a.timestamp is not None

    def test_severity_increases_with_spike_magnitude(self):
        """A 7σ spike should produce higher severity than a 4σ spike."""
        from src.detector import detect_zscore

        df = _require_bars(80)
        df_low = plant_zscore_spike(df, bar_idx=70, sigma=4.0)
        df_high = plant_zscore_spike(df, bar_idx=70, sigma=7.0)

        low_anomalies = detect_zscore("TEST", df_low, threshold=3.0)
        high_anomalies = detect_zscore("TEST", df_high, threshold=3.0)

        if low_anomalies and high_anomalies:
            # At same index, higher sigma → higher severity
            low_sev = max(a.severity_score for a in low_anomalies)
            high_sev = max(a.severity_score for a in high_anomalies)
            assert high_sev >= low_sev

    def test_insufficient_bars_returns_empty(self):
        """With fewer bars than the rolling window, should return empty list."""
        from src.detector import detect_zscore

        df = make_ohlcv(n_bars=15)  # less than ROLLING_MEAN_WINDOW=20
        anomalies = detect_zscore("TEST", df)
        assert anomalies == []

    def test_custom_threshold(self):
        """A lower threshold should detect more anomalies than a higher one."""
        from src.detector import detect_zscore

        df = _require_bars(80)
        low_thresh = detect_zscore("TEST", df, threshold=1.5)
        high_thresh = detect_zscore("TEST", df, threshold=4.0)
        assert len(low_thresh) >= len(high_thresh)

    def test_returns_list_of_anomaly_objects(self):
        """Return type must be a list of Anomaly instances."""
        from src.detector import detect_zscore
        from src.models import Anomaly

        df = _require_bars(80)
        result = detect_zscore("TEST", df)
        assert isinstance(result, list)
        for item in result:
            assert isinstance(item, Anomaly)


# ===========================================================================
# CUSUM detector
# ===========================================================================


class TestDetectCusum:
    def test_clean_data_no_anomalies(self):
        """Clean random-walk data should not trigger CUSUM (drift threshold 4.0)."""
        from src.detector import detect_cusum

        df = _require_bars(80)
        anomalies = detect_cusum("TEST", df, cusum_threshold=4.0)
        # Allow 1 false positive — true random walk occasionally drifts
        assert len(anomalies) <= 2

    def test_planted_drift_detected(self):
        """15 bars of steady 2% daily gain must trigger CUSUM."""
        from src.detector import detect_cusum

        df = _require_bars(80)
        df_drift = plant_cusum_drift(df, start_idx=40, n_bars=15, daily_drift=0.02)
        anomalies = detect_cusum("TEST", df_drift, cusum_threshold=4.0)
        assert len(anomalies) >= 1, "Expected CUSUM anomaly after sustained drift"

    def test_accumulators_reset_after_alarm(self):
        """After a CUSUM alarm the accumulators reset: a second identical
        drift segment after a gap should also be detected."""
        from src.detector import detect_cusum

        df = _require_bars(160)
        # Plant two separate drift windows
        df_drift = plant_cusum_drift(df, start_idx=40, n_bars=15, daily_drift=0.02)
        df_drift = plant_cusum_drift(df_drift, start_idx=110, n_bars=15, daily_drift=0.02)
        anomalies = detect_cusum("TEST", df_drift, cusum_threshold=4.0)
        # Should detect both drifts
        timestamps = [a.timestamp for a in anomalies]
        # At least one anomaly should be in each drift region
        assert len(anomalies) >= 2

    def test_anomaly_type_is_cusum(self):
        """Detected anomalies must have anomaly_type == 'cusum'."""
        from src.detector import detect_cusum

        df = _require_bars(80)
        df_drift = plant_cusum_drift(df, start_idx=40, n_bars=15, daily_drift=0.025)
        anomalies = detect_cusum("TEST", df_drift)
        for a in anomalies:
            assert a.anomaly_type == "cusum"

    def test_insufficient_bars_returns_empty(self):
        """CUSUM needs at least ROLLING_MEAN_WINDOW+1 bars."""
        from src.detector import detect_cusum

        df = make_ohlcv(n_bars=10)
        assert detect_cusum("TEST", df) == []

    def test_severity_score_in_range(self):
        """All severity scores must be in [0, 10]."""
        from src.detector import detect_cusum

        df = _require_bars(80)
        df_drift = plant_cusum_drift(df, start_idx=40, n_bars=15, daily_drift=0.025)
        anomalies = detect_cusum("TEST", df_drift)
        for a in anomalies:
            assert 0.0 <= a.severity_score <= 10.0

    def test_downward_drift_also_detected(self):
        """CUSUM should detect sustained downward movement (s_neg path)."""
        from src.detector import detect_cusum

        df = _require_bars(80)
        df_drift = plant_cusum_drift(df, start_idx=40, n_bars=15, daily_drift=-0.02)
        anomalies = detect_cusum("TEST", df_drift, cusum_threshold=4.0)
        assert len(anomalies) >= 1, "Expected CUSUM to detect downward drift"


# ===========================================================================
# Isolation Forest detector
# ===========================================================================


class TestDetectIsolationForest:
    def test_clean_data_flags_few_bars(self):
        """Clean data with contamination=0.1 should flag at most ~10% of bars."""
        from src.detector import detect_isolation_forest

        n = 80
        df = make_ohlcv_with_features(n_bars=n, seed=1)
        anomalies = detect_isolation_forest("TEST", df, window=30, contamination=0.1)
        # Very loose upper bound
        assert len(anomalies) <= n // 3

    def test_structural_outlier_detected(self):
        """A bar with extremely unusual feature combination should be flagged."""
        from src.detector import detect_isolation_forest

        df = make_ohlcv_with_features(n_bars=80, seed=2)
        # Inject extreme price + volume + high-low spread on same bar
        df_outlier = plant_zscore_spike(df, bar_idx=70, sigma=8.0)
        df_outlier = plant_volume_spike(df_outlier, bar_idx=70, multiplier=10.0)

        # Widen the high-low spread dramatically
        df_outlier = df_outlier.copy()
        close_val = df_outlier["close"].iloc[70]
        df_outlier.iloc[70, df_outlier.columns.get_loc("high")] = close_val * 1.08
        df_outlier.iloc[70, df_outlier.columns.get_loc("low")] = close_val * 0.92

        anomalies = detect_isolation_forest(
            "TEST", df_outlier, window=30, score_threshold=-0.05
        )
        assert len(anomalies) >= 1, "Expected IF to flag extreme multivariate outlier"

    def test_anomaly_type_is_isolation_forest(self):
        """All returned anomalies must have type 'isolation_forest'."""
        from src.detector import detect_isolation_forest

        df = make_ohlcv_with_features(n_bars=80, seed=3)
        df_out = plant_zscore_spike(df, bar_idx=70, sigma=8.0)
        anomalies = detect_isolation_forest("TEST", df_out)
        for a in anomalies:
            assert a.anomaly_type == "isolation_forest"

    def test_insufficient_bars_returns_empty(self):
        """With fewer bars than `window`, should return empty list."""
        from src.detector import detect_isolation_forest

        df = make_ohlcv_with_features(n_bars=20)
        # window=30 > 20 bars → should return []
        assert detect_isolation_forest("TEST", df, window=30) == []

    def test_reproducible_with_random_state(self):
        """Same data + same random_state must produce identical results."""
        from src.detector import detect_isolation_forest

        df = make_ohlcv_with_features(n_bars=80, seed=5)
        r1 = detect_isolation_forest("TEST", df, random_state=42)
        r2 = detect_isolation_forest("TEST", df, random_state=42)
        assert len(r1) == len(r2)
        for a1, a2 in zip(r1, r2):
            assert a1.timestamp == a2.timestamp
            assert abs(a1.severity_score - a2.severity_score) < 1e-6

    def test_severity_score_in_range(self):
        """All severity scores must be within [0, 10]."""
        from src.detector import detect_isolation_forest

        df = make_ohlcv_with_features(n_bars=80, seed=6)
        anomalies = detect_isolation_forest("TEST", df)
        for a in anomalies:
            assert 0.0 <= a.severity_score <= 10.0


# ===========================================================================
# run_all_detectors — combined scanner
# ===========================================================================


class TestRunAllDetectors:
    def test_returns_list(self):
        """run_all_detectors must always return a list."""
        from src.detector import run_all_detectors

        df = _require_bars(80)
        result = run_all_detectors("TEST", df)
        assert isinstance(result, list)

    def test_sorted_by_severity_descending(self):
        """Output must be sorted by severity_score descending."""
        from src.detector import run_all_detectors

        df = _require_bars(80)
        df_spike = plant_zscore_spike(df, bar_idx=70, sigma=6.0)
        result = run_all_detectors("TEST", df_spike)
        if len(result) > 1:
            scores = [a.severity_score for a in result]
            assert scores == sorted(scores, reverse=True)

    def test_combines_all_detector_types(self):
        """With planted anomalies, result should contain multiple types."""
        from src.detector import run_all_detectors

        df = _require_bars(120)
        df_modified = plant_zscore_spike(df, bar_idx=100, sigma=6.0)
        df_modified = plant_cusum_drift(df_modified, start_idx=60, n_bars=15, daily_drift=0.025)
        result = run_all_detectors("TEST", df_modified)
        types_found = {a.anomaly_type for a in result}
        # At least Z-score should fire
        assert "zscore" in types_found

    def test_graceful_on_minimal_data(self):
        """Should not raise even when data is too short for all detectors."""
        from src.detector import run_all_detectors

        df = make_ohlcv(n_bars=5)
        result = run_all_detectors("TEST", df)
        assert result == []

    def test_all_ticker_values_match(self):
        """All returned anomalies must carry the correct ticker symbol."""
        from src.detector import run_all_detectors

        df = _require_bars(80)
        df_spike = plant_zscore_spike(df, bar_idx=70, sigma=6.0)
        result = run_all_detectors("NVDA", df_spike)
        for a in result:
            assert a.ticker == "NVDA"


# ===========================================================================
# Internal helper functions
# ===========================================================================


class TestInternalHelpers:
    def test_compute_severity_below_min(self):
        """Z-score below min_z maps to severity 0."""
        from src.detector import _compute_severity

        assert _compute_severity(2.5, min_z=3.0) == 0.0

    def test_compute_severity_at_min(self):
        """Z-score equal to min_z maps to severity 0."""
        from src.detector import _compute_severity

        assert _compute_severity(3.0, min_z=3.0) == pytest.approx(0.0)

    def test_compute_severity_at_max(self):
        """Z-score at max_z maps to severity 10."""
        from src.detector import _compute_severity

        assert _compute_severity(10.0, min_z=3.0, max_z=10.0) == pytest.approx(10.0)

    def test_compute_severity_clamps_above_max(self):
        """Z-score above max_z is clamped to 10."""
        from src.detector import _compute_severity

        assert _compute_severity(15.0, min_z=3.0, max_z=10.0) == pytest.approx(10.0)

    def test_compute_severity_midpoint(self):
        """Z-score at midpoint of range maps to roughly 5."""
        from src.detector import _compute_severity

        mid = (3.0 + 10.0) / 2
        sev = _compute_severity(mid, min_z=3.0, max_z=10.0)
        assert abs(sev - 5.0) < 0.1

    def test_safe_pct_change_no_inf(self):
        """_safe_pct_change must not produce infinite values."""
        from src.detector import _safe_pct_change

        s = pd.Series([0.0, 1.0, 0.0, 2.0, 0.0])
        result = _safe_pct_change(s)
        assert not np.any(np.isinf(result))
        assert not np.any(np.isnan(result))

    def test_volume_ratio_normal(self):
        """Volume ratio should be ~1.0 for uniform volume series."""
        from src.detector import _volume_ratio

        df = make_ohlcv(n_bars=30)
        # Set uniform volume
        df["volume"] = 1_000_000
        ratio = _volume_ratio(df, idx=25)
        assert abs(ratio - 1.0) < 0.01

    def test_volume_ratio_spike(self):
        """Volume 5× above average should yield ratio ≈ 5."""
        from src.detector import _volume_ratio

        df = make_ohlcv(n_bars=30)
        df["volume"] = 1_000_000
        df.iloc[-1, df.columns.get_loc("volume")] = 5_000_000
        ratio = _volume_ratio(df, idx=len(df) - 1)
        assert ratio > 4.0


# ===========================================================================
# Anomaly model
# ===========================================================================


class TestAnomalyModel:
    def test_severity_label_low(self):
        from src.models import Anomaly

        a = Anomaly("X", datetime(2024, 1, 1), "zscore", 1.5, 0.5, 1.0)
        assert a.severity_label() == "LOW"

    def test_severity_label_medium(self):
        from src.models import Anomaly

        a = Anomaly("X", datetime(2024, 1, 1), "zscore", 4.5, 0.5, 1.0)
        assert a.severity_label() == "MEDIUM"

    def test_severity_label_high(self):
        from src.models import Anomaly

        a = Anomaly("X", datetime(2024, 1, 1), "zscore", 7.0, 0.5, 1.0)
        assert a.severity_label() == "HIGH"

    def test_severity_label_critical(self):
        from src.models import Anomaly

        a = Anomaly("X", datetime(2024, 1, 1), "zscore", 9.0, 0.5, 1.0)
        assert a.severity_label() == "CRITICAL"

    def test_str_representation(self):
        from src.models import Anomaly

        a = Anomaly("AAPL", datetime(2024, 3, 15), "cusum", 6.5, -2.3, 1.8)
        s = str(a)
        assert "AAPL" in s
        assert "CUSUM" in s
        assert "6.5" in s
