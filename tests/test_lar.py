import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from lar import LARResult, LiftAreaRatio


def test_public_exports():
    assert LiftAreaRatio is not None
    assert LARResult is not None


def test_perfect_model_achieves_lar_one():
    rng = np.random.default_rng(0)
    n = 1000
    y = rng.binomial(1, 0.15, n)
    # Strictly higher scores for all positives than negatives, all distinct
    scores = np.where(y == 1, rng.uniform(50, 100, n), rng.uniform(0, 49, n))

    result = LiftAreaRatio(n_percentiles=100).fit(scores, y)

    assert isinstance(result, LARResult)
    assert result.lar == pytest.approx(1.0, abs=1e-4)
    assert result.area_model == pytest.approx(result.area_oracle, abs=1e-4)
    assert result.N == n
    assert result.B == int(y.sum())
    assert result.event_rate == pytest.approx(y.mean(), abs=1e-4)


def test_good_model_beats_weak_model():
    rng = np.random.default_rng(42)
    n = 2000
    y = rng.binomial(1, 0.10, n)

    scores_good = np.clip(
        y * rng.uniform(50, 100, n) + (1 - y) * rng.uniform(0, 70, n), 0, 100
    )
    scores_weak = np.clip(
        y * rng.uniform(40, 90, n) + (1 - y) * rng.uniform(10, 85, n), 0, 100
    )

    metric = LiftAreaRatio(n_percentiles=100)
    res_good = metric.fit(scores_good, y)
    res_weak = metric.fit(scores_weak, y)

    assert 0 < res_weak.lar < res_good.lar < 1.0


def test_constant_scores_give_zero_lar_with_warning():
    y = [1, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    scores = [0.5] * len(y)

    with pytest.warns(UserWarning, match="Duplicate edges detected"):
        result = LiftAreaRatio(n_percentiles=10).fit(scores, y)

    assert result.lar == 0.0
    assert result.area_model == 0.0
    assert result.area_oracle > 0.0


def test_n_percentiles_controls_bin_count():
    rng = np.random.default_rng(7)
    n = 1000
    y = rng.binomial(1, 0.2, n)
    scores = rng.uniform(0, 1, n)

    res_10 = LiftAreaRatio(n_percentiles=10).fit(scores, y)
    res_50 = LiftAreaRatio(n_percentiles=50).fit(scores, y)

    # origin row + n_percentiles bin rows
    assert len(res_10.lift_model) == 11
    assert len(res_10.lift_oracle) == 11
    assert len(res_50.lift_model) == 51
    assert len(res_50.lift_oracle) == 51
    assert res_10.lift_model["percentile"].iloc[0] == 0.0
    assert res_10.lift_model["percentile"].iloc[-1] == 100.0


def test_misaligned_series_indices_are_aligned_positionally():
    scores = pd.Series([0.9, 0.8, 0.7, 0.6, 0.2, 0.1], index=[10, 20, 30, 40, 50, 60])
    labels = pd.Series([1, 1, 1, 0, 0, 0], index=[0, 1, 2, 3, 4, 5])

    result = LiftAreaRatio(n_percentiles=6).fit(scores, labels)
    assert result.lar == pytest.approx(1.0, abs=1e-4)


def test_duplicate_edges_emit_warning():
    scores = [0.1] * 80 + [0.9] * 20
    labels = [0] * 80 + [1] * 20

    with pytest.warns(UserWarning, match="Duplicate edges detected"):
        result = LiftAreaRatio(n_percentiles=10).fit(scores, labels)

    assert result.lar > 0


@pytest.mark.parametrize("bad_n", [0, 1, -5, 10.5, True, "10"])
def test_invalid_n_percentiles(bad_n):
    with pytest.raises(ValueError, match="n_percentiles"):
        LiftAreaRatio(n_percentiles=bad_n)


def test_validation_errors():
    metric = LiftAreaRatio(n_percentiles=10)

    with pytest.raises(ValueError, match="same length"):
        metric.fit([0.1, 0.2], [0])

    with pytest.raises(ValueError, match="empty"):
        metric.fit([], [])

    with pytest.raises(ValueError, match="NaN"):
        metric.fit([0.1, np.nan, 0.3], [0, 1, 0])

    with pytest.raises(ValueError, match="NaN"):
        metric.fit([0.1, 0.2, 0.3], [0, np.nan, 1])

    with pytest.raises(ValueError, match="finite"):
        metric.fit([0.1, np.inf, 0.3], [0, 1, 0])

    with pytest.raises(ValueError, match="binary"):
        metric.fit([0.1, 0.2, 0.3], [0, 1, 2])

    with pytest.raises(ValueError, match="both positive"):
        metric.fit([0.1, 0.2, 0.3], [0, 0, 0])

    with pytest.raises(ValueError, match="both positive"):
        metric.fit([0.1, 0.2, 0.3], [1, 1, 1])


def test_summary_output(capsys):
    scores = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
    labels = [1, 1, 0, 0, 0, 0]
    metric = LiftAreaRatio(n_percentiles=3)
    result = metric.fit(scores, labels)

    metric.summary(result)
    out = capsys.readouterr().out

    assert "Lift Area Ratio" in out
    assert "N (observations) : 6" in out
    assert "B (positives)    : 2" in out
    assert f"LAR  = A / O     : {result.lar}" in out


def test_plot_save_and_validation(tmp_path):
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.2, 200)
    scores = y * 0.6 + rng.uniform(0, 0.4, 200)

    metric = LiftAreaRatio(n_percentiles=20)
    result = metric.fit(scores, y)

    with pytest.raises(ValueError, match="file_name"):
        metric.plot(result, save=True, show=False)

    out_file = tmp_path / "lar_plot.png"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metric.plot(result, save=True, file_name=str(out_file), show=False)

    assert out_file.exists()
    assert out_file.stat().st_size > 0
