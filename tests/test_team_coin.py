import numpy as np
import pandas as pd

from factorlab.factors import TEAM_COIN_FAMILIES, team_coin_family


def test_six_negative_components_match_daily_reference():
    # 切换成分股，以区分“对滞后值求今天的市场均值”和“滞后昨天的市场均值”。
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2020-01-01", periods=15)
    close = pd.DataFrame(np.exp(rng.normal(0, .02, (15, 5))).cumprod(axis=0), index=dates)
    op = close * (1 + rng.normal(0, .01, close.shape))
    turn = pd.DataFrame(rng.uniform(1, 10, close.shape), index=dates)
    turn.iloc[8, 2] = np.nan
    pool = pd.DataFrame(True, index=dates, columns=close.columns)
    pool.iloc[:6, 3] = False
    pool.iloc[6:, 4] = False
    pool.iloc[5] = False
    close_ret = close / close.shift(1) - 1
    intra = close / op - 1
    overnight = op / close.shift(1)
    gap = turn - turn.shift(1)
    night_dist = overnight.copy()
    prior_dist = gap.copy()
    for i in range(len(dates)):
        night_dist.iloc[i] = (overnight.iloc[i] - overnight.iloc[i][pool.iloc[i]].mean()).abs()
        prior = gap.shift(1).iloc[i]
        prior_dist.iloc[i] = (prior - prior[pool.iloc[i]].mean()).abs()

    def original_flip(value, driver):
        # 直接照截图构造正号版本，仅在最后对整个因子取负号。
        market = driver.where(pool).mean(axis=1)
        flipped = value.mask(driver.lt(market, axis=0), -value)
        return flipped.where(driver.notna()).where(market.notna(), axis=0)

    for window in (3, 5):
        for name, values, driver in [
            ("d1_std_rev", close_ret, None), ("d1_tnv_rev", close_ret, gap),
            ("d0_std_rev", intra, None), ("d0_tnv_rev", intra, gap),
            ("night_std_rev", night_dist, None), ("night_tnv_rev", night_dist, prior_dist),
        ]:
            if driver is None:
                history = values.rolling(window)
                expected = -original_flip(history.mean(), history.std())
            else:
                expected = -original_flip(values, driver).rolling(window).mean()
            actual = dict(team_coin_family(name, close, op, turn, pool, [window]))
            pd.testing.assert_frame_equal(actual[f"{name}_{window}"], expected.where(pool))
    assert len(TEAM_COIN_FAMILIES) == 6
