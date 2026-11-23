import numpy as np
import pandas as pd
import pytest
from factorlab.collinearity import univariate_slope, cross_sectional_correlations, vif_snapshot, pairwise_counts


def test_ols_slope_with_intercept_and_missing_values():
    x=pd.Series([1.,2.,3.,4.,np.nan])
    beta,n=univariate_slope(x, 7+2*x)
    assert beta == pytest.approx(2)
    assert n == 4
    assert np.isnan(univariate_slope(pd.Series([1.,1.,1.]),pd.Series([1.,2.,3.]))[0])


def test_daily_correlation_is_not_pooled_and_preserves_missing_counts():
    dates=pd.date_range('2020-01-01',periods=2)
    a=pd.DataFrame([[1.,2.,3.,4.],[101.,102.,103.,104.]],index=dates,columns=list('abcd'))
    b=pd.DataFrame([[104.,103.,102.,101.],[4.,3.,2.,np.nan]],index=dates,columns=list('abcd'))
    pairs=cross_sectional_correlations({'a':a,'b':b},dates,list('abcd'),min_stocks=3)
    assert pairs.pearson.tolist() == pytest.approx([-1.,-1.])
    assert pairs.n_stocks.tolist() == [4,3]
    too_strict=cross_sectional_correlations({'a':a,'b':b},dates,list('abcd'),min_stocks=4)
    assert np.isnan(too_strict.pearson.iloc[1])


def test_vif_detects_exact_dependence_and_insufficient_sample():
    rng=np.random.default_rng(1)
    a,b=rng.normal(size=(2,80))
    frame=pd.DataFrame({'a':a,'b':b,'c':a+b})
    vif,n,condition,status=vif_snapshot(frame)
    assert all(np.isinf(x) for x in vif.values())
    assert n==80 and condition>1e10 and status=='ok'
    vif,n,_,status=vif_snapshot(frame.head(3))
    assert status=='insufficient_common_sample' and all(np.isnan(x) for x in vif.values())


def test_pairwise_counts_use_shared_dates():
    frame=pd.DataFrame({'a':[1.,np.nan,3.],'b':[1.,2.,np.nan]})
    counts=pairwise_counts(frame)
    assert counts.loc['a','b']==1
    assert counts.loc['a','a']==2
