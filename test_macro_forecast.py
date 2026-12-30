import numpy as np
import pandas as pd
import pytest

import macro_forecast as mf


@pytest.fixture(scope='module')
def data():
    return mf.load_macro()


def test_benchmarks_on_a_linear_trend():
    y = 0.5 * np.arange(40.0)
    for h in (1, 6, 12):
        assert mf.no_change(y, h) == 0
        for f in (mf.drift, mf.last_12_months, mf.same_month_last_year):
            assert f(y, h) == pytest.approx(0.5 * h)


def test_seasonal_forecast_repeats_last_year():
    season = np.array([0, 1, 3, 2, 5, 4, 6, 8, 7, 9, 11, 10.0])
    y = np.tile(season, 4)
    assert mf.same_month_last_year(y[:30], 1) == pytest.approx(y[30] - y[29])
    assert mf.same_month_last_year(y[:30], 3) == pytest.approx(y[32] - y[29])


def test_ar_recovers_known_process():
    rng = np.random.default_rng(1)
    d = np.zeros(20000)
    for t in range(1, len(d)):
        d[t] = 0.1 + 0.6 * d[t - 1] + rng.normal()
    y = np.concatenate([[0], np.cumsum(d)])
    one = 0.1 + 0.6 * d[-1]
    two = one + 0.1 + 0.6 * one
    assert mf.autoregression(y, 1) == pytest.approx(one, abs=0.05)
    assert mf.autoregression(y, 2) == pytest.approx(two, abs=0.1)


def test_tax_effect_is_used_in_the_future_only_when_announced():
    rng = np.random.default_rng(2)
    x = np.zeros(200)
    x[50] = 3.0
    y = np.cumsum(rng.normal(0, 0.01, 200) + 0.7 * x)
    with_tax = mf.autoregression(y, 1, x, [2.0])
    without = mf.autoregression(y, 1, x, [0.0])
    assert with_tax - without == pytest.approx(1.4, abs=0.05)


@pytest.mark.parametrize('name', ['CPI', 'Unemployment'])
def test_forecasts_do_not_use_the_future(data, name):
    """Replacing every value after the origin must not change any forecast."""
    t, h = 90, 12
    changed = data.copy()
    changed.iloc[t + 1:] = 999.0
    a, b = mf.macro_forecasters(data, name, h), mf.macro_forecasters(changed, name, h)
    for model in a:
        assert a[model](t) == pytest.approx(b[model](t)), model


def test_errors_and_dates(data):
    e = mf.evaluate(data['CPI'], {'No change': lambda t: 0.0}, 12, '2018-12-01')
    assert (e.index[0], e.index[-1], len(e)) == (pd.Timestamp('2018-12-01'), pd.Timestamp('2023-04-01'), 53)
    y = data['CPI']
    assert e.iloc[0, 0] == pytest.approx(-(y['2018-12-01'] - y['2017-12-01']))


def test_diebold_mariano():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(2, 2000)) ** 2
    stat, p = mf.diebold_mariano(a, b, 1)
    d = a - b
    assert stat == pytest.approx(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))
    assert mf.diebold_mariano(b, a, 1)[0] == pytest.approx(-stat)
    assert mf.diebold_mariano(a, a + 1 + 0.1 * b, 1)[1] < 1e-6


def test_random_walk_cannot_be_beaten():
    """On a simulated random walk the AR model must not look much better than no change."""
    y = pd.Series(np.cumsum(np.random.default_rng(4).normal(size=400)),
                  index=pd.date_range('1990-01-01', periods=400, freq='MS'))
    v = y.to_numpy()
    e = mf.evaluate(y, {'No change': lambda t: 0.0,
                        'AR': lambda t: mf.autoregression(v[:t + 1], 1)}, 1, '2005-01-01')
    assert mf.summary(e, 'No change', 1).loc['AR', 'Relative RMSE'] > 0.99


def test_bond_yield_column_is_real():
    """Real yield + 12-month inflation gives a plausible nominal 10-year JGB yield."""
    df = pd.read_excel(mf.HERE / 'economics.xlsx', index_col=0)
    nominal = df['Japan_gvt_10y'] + 100 * df['CPI'].pct_change(12)
    assert df['Japan_gvt_10y'].min() < -3
    assert nominal.dropna().between(-0.5, 1.0).all()
