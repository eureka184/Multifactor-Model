from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from factorlab.composite import _daily_joint_betas, _daily_statistics, _expanding_weights, compose_factors
from factorlab.config import Config


def setup_inputs():
    dates = pd.bdate_range("2023-12-11", periods=26)
    config = replace(Config(), research_end="2023-12-29", horizons=[1])
    rng = np.random.default_rng(21)
    opens = pd.DataFrame(np.exp(rng.normal(0, .02, (26, 8)).cumsum(axis=0)), index=dates)
    signals = {name: pd.DataFrame(rng.normal(size=opens.shape), index=dates)
               for name in ["fast", "slow"]}
    return config, opens, signals


def test_signed_regression_and_correlations():
    x = pd.DataFrame([[1., 2., 3., 100.]])
    y = pd.DataFrame([[.07, .05, .03, np.nan]])
    stats = _daily_statistics(x, y, min_stocks=3).iloc[0]
    assert stats.tolist() == pytest.approx([-.02, -1., -1.])
    assert _daily_statistics(x, y, min_stocks=4).isna().all().all()


def test_joint_regression_recovers_partial_slopes_and_skips_unidentified_days():
    _, _, inputs = setup_inputs()
    # 让两个因子相关；带截距的联合回归仍应恢复各自的系数及其符号。
    inputs["slow"] += inputs["fast"]
    forward = .15 - .02 * inputs["fast"] + .01 * inputs["slow"]
    inputs["fast"].iloc[0, 0] = np.nan
    forward.iloc[0, 1] = np.nan
    forward.iloc[1, 2:] = np.nan
    inputs["slow"].iloc[2] = inputs["fast"].iloc[2]
    inputs["slow"].iloc[3] = 1.
    betas = _daily_joint_betas(inputs, forward, 5)
    assert list(betas) == ["fast", "slow"]
    np.testing.assert_allclose(betas.iloc[0], [-.02, .01])
    assert betas.iloc[1:4].isna().all().all()
    np.testing.assert_allclose(betas.iloc[4], [-.02, .01])


@pytest.mark.parametrize("delay,horizon", [(1, 1), (2, 3)])
def test_only_settled_information_changes_weights(delay, horizon):
    config, opens, inputs = setup_inputs()
    config = replace(config, delay=delay, horizons=[horizon])
    args = dict(min_periods=2, min_stocks=3)
    before, weights, stats = compose_factors(opens, inputs.items(), config, **args)
    expected = {"等权相加", "收益率加权_扩展均值", "IC加权_扩展均值", "多元回归加权_扩展均值"}
    assert set(weights) == expected
    assert set(before) == expected | {"排序加权_相加"}
    # 修改在决策收盘之后才会出现的开盘价，含当日入场开盘。
    entry = 21
    changed = opens.copy()
    changed.iloc[entry-delay+1:] *= np.arange(1, opens.shape[1]+1)
    after, new_weights, _ = compose_factors(changed, inputs.items(), config, **args)
    for key in weights:
        pd.testing.assert_frame_equal(weights[key].iloc[:entry+1], new_weights[key].iloc[:entry+1])
    for key in before:
        pd.testing.assert_frame_equal(before[key].iloc[:entry+1], after[key].iloc[:entry+1])
    cutoff = entry - delay - horizon
    known = stats["IC"].iloc[:cutoff+1].mean()
    np.testing.assert_allclose(weights["IC加权_扩展均值"].iloc[entry], known / known.abs().sum())
    beta = stats["多元回归"].iloc[:cutoff+1].mean()
    w = beta / beta.abs().sum()
    np.testing.assert_allclose(weights["多元回归加权_扩展均值"].iloc[entry], w)
    combined = sum(inputs[name].iloc[entry] * w[name] for name in inputs)
    np.testing.assert_allclose(before["多元回归加权_扩展均值"].iloc[entry],
                               (combined - combined.mean()) / combined.std())


def test_sort_formulas_ties_and_incomplete_stocks():
    config, opens, signals = setup_inputs()
    signals["fast"].iloc[-1, :2] = 0.5
    signals["slow"].iloc[-1, -1] = np.nan
    scores, _, _ = compose_factors(opens, signals.items(), config, min_periods=2,
                                   min_stocks=3)
    common = pd.DataFrame({k: v.iloc[-1] for k, v in signals.items()}).dropna()
    ranks = common.rank()
    raw = ranks.sum(axis=1)
    expected = (raw - raw.mean()) / raw.std()
    result = scores["排序加权_相加"].iloc[-1]
    assert np.isnan(result.iloc[-1])
    np.testing.assert_allclose(result.dropna(), expected)


def test_equal_weights_average_scores_even_without_return_history():
    config, opens, signals = setup_inputs()
    signals["third"] = signals["fast"].pow(2)
    signals["third"].iloc[0, -1] = np.nan
    scores, weights, _ = compose_factors(opens, signals.items(), config)
    pd.testing.assert_frame_equal(weights["等权相加"],
                                  pd.DataFrame(1 / 3, index=opens.index, columns=list(signals)))
    # 首个入场日就可评分；对缺失成分不重新分配权重。
    section = pd.DataFrame({name: frame.iloc[0] for name, frame in signals.items()})
    average = section.mean(axis=1, skipna=False)
    expected = (average - average.mean()) / average.std()
    np.testing.assert_allclose(scores["等权相加"].iloc[0], expected, equal_nan=True)


def test_zero_or_incomplete_weight_vector_stays_missing():
    config, opens, _ = setup_inputs()
    for value in (0., np.nan):
        stat = pd.DataFrame({"a": np.full(len(opens), value), "b": 0.}, index=opens.index)
        assert _expanding_weights(stat, config, 2).isna().all().all()


def test_requested_composites_match_full_run():
    config, opens, inputs = setup_inputs()
    options = dict(min_periods=2, min_stocks=3)
    requested = {"等权相加", "排序加权_相加", "IC加权_扩展均值"}
    full, full_weights, _ = compose_factors(opens, inputs.items(), config, **options)
    scores, weights, _ = compose_factors(opens, inputs.items(), config, methods=requested, **options)
    assert set(scores) == requested
    assert set(weights) == requested - {"排序加权_相加"}
    for key in scores:
        pd.testing.assert_frame_equal(scores[key], full[key])
    for key in weights:
        pd.testing.assert_frame_equal(weights[key], full_weights[key])
