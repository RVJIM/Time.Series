"""
Out-of-sample forecast comparison for Japanese macro data and share prices.

    python macro_forecast.py

Every month the models are re-estimated on past data only and forecast the change
over the next h months. A model is useful only if it beats simple benchmarks that
need no estimation, so accuracy is reported relative to them.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent
OUT = HERE / 'Comparison'
# Consumption tax increases in percentage points. Both were announced in advance.
TAX = {'2014-04-01': 3.0, '2019-10-01': 2.0}


def load_macro():
    df = pd.read_excel(HERE / 'economics.xlsx', index_col=0, parse_dates=True)
    out = pd.DataFrame({'CPI': 100 * np.log(df['CPI']),
                        'Industrial production': 100 * np.log(df['Ind_prod']),
                        'Unemployment': df['unp_rate']}).astype(float)
    return out


def tax_regressor(index):
    return np.array([TAX.get(str(d.date()), 0.0) for d in index])


# ---------------------------------------------------------------- forecasts
# Each function gets y up to the forecast origin and returns the forecast of
# y[t + h] - y[t].

def no_change(y, h):
    """Random walk: the last observed value is the forecast."""
    return 0.0


def drift(y, h):
    """Random walk with drift: the average change so far continues."""
    return h * np.diff(y).mean()


def last_12_months(y, h):
    """Atkeson-Ohanian: the next months repeat the average change of the last 12."""
    return h * (y[-1] - y[-13]) / 12


def same_month_last_year(y, h):
    """Seasonal random walk: the changes of the same months one year earlier."""
    return y[-13 + h] - y[-13]


def two_percent(y, h):
    """Inflation at the Bank of Japan target."""
    return h * 100 * np.log(1.02) / 12


def _ols(X, z):
    beta = np.linalg.lstsq(X, z, rcond=None)[0]
    return beta, np.sum((z - X @ beta) ** 2)


def autoregression(y, h, exog=None, exog_future=None, max_lags=12):
    """AR(p) with constant on monthly changes, p chosen by BIC on a common sample."""
    d = np.diff(y)
    x = None if exog is None else np.asarray(exog)[1:]
    n = len(d)

    def design(p, start):
        cols = [np.ones(n - start)] + [d[start - k:n - k] for k in range(1, p + 1)]
        if x is not None and np.any(x[start:]):
            cols.append(x[start:])
        return np.column_stack(cols)

    def bic(p):
        X = design(p, max_lags)
        _, sse = _ols(X, d[max_lags:])
        return len(X) * np.log(sse / len(X)) + X.shape[1] * np.log(len(X))

    p = min(range(max_lags + 1), key=bic)
    X = design(p, p)
    beta, _ = _ols(X, d[p:])
    gamma = beta[p + 1] if X.shape[1] > p + 1 else 0.0
    path = list(d)
    for k in range(h):
        lags = sum(beta[j] * path[-j] for j in range(1, p + 1))
        path.append(beta[0] + lags + (gamma * exog_future[k] if exog_future is not None else 0.0))
    return float(np.sum(path[-h:]))


def phillips_curve(y, h, unemployment):
    """Direct regression of future inflation on past 12-month inflation and unemployment."""
    t = np.arange(12, len(y) - h)
    X = np.column_stack([np.ones(len(t)), y[t] - y[t - 12], unemployment[t]])
    beta, _ = _ols(X, y[t + h] - y[t])
    return float(beta @ [1.0, y[-1] - y[-13], unemployment[-1]])


def arma_in_levels(y, h):
    """The first version of the project: ARMA(1,1) with a constant mean on the CPI level."""
    from statsmodels.tsa.arima.model import ARIMA
    fit = ARIMA(y, order=(1, 0, 1), trend='c').fit(method_kwargs={'maxiter': 500})
    return float(fit.forecast(h)[-1] - y[-1])


# --------------------------------------------------------------- evaluation
def diebold_mariano(loss_model, loss_benchmark, h):
    """
    Two-sided Diebold-Mariano test with the Harvey-Leybourne-Newbold correction and a
    Newey-West variance with h - 1 lags. Negative statistic: the model is better.
    """
    d = np.asarray(loss_model) - np.asarray(loss_benchmark)
    n = len(d)
    u = d - d.mean()
    var = u @ u / n + 2 * sum((1 - k / h) * (u[k:] @ u[:-k]) / n for k in range(1, h))
    if var <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.t.sf(abs(stat), n - 1)


def evaluate(y, forecasters, h, first_target):
    """Forecast errors for every target date from first_target on."""
    values, index = y.to_numpy(), y.index
    rows, dates = [], []
    for target in range(index.get_indexer([pd.Timestamp(first_target)], method='bfill')[0], len(y)):
        t = target - h  # origin: only values[: t + 1] are used
        actual = values[target] - values[t]
        rows.append({name: f(t) - actual for name, f in forecasters.items()})
        dates.append(index[target])
    return pd.DataFrame(rows, index=dates)


def summary(errors, benchmark, h):
    rmse = np.sqrt((errors ** 2).mean())
    table = pd.DataFrame({'RMSE': rmse, 'Relative RMSE': rmse / rmse[benchmark]})
    table['DM p-value'] = [np.nan if c == benchmark else
                           diebold_mariano(errors[c] ** 2, errors[benchmark] ** 2, h)[1]
                           for c in errors]
    return table.sort_values('RMSE')


def macro_forecasters(data, name, h):
    y = data[name].to_numpy()
    u = data['Unemployment'].to_numpy()
    tax = tax_regressor(data.index)
    f = {'No change': lambda t: no_change(y[:t + 1], h),
         'Drift': lambda t: drift(y[:t + 1], h),
         'Last 12 months': lambda t: last_12_months(y[:t + 1], h)}
    if h < 12:
        f['Same month last year'] = lambda t: same_month_last_year(y[:t + 1], h)
    f['AR (BIC)'] = lambda t: autoregression(y[:t + 1], h)
    if name == 'CPI':
        f['2% target'] = lambda t: two_percent(y[:t + 1], h)
        f['AR (BIC) + tax'] = lambda t: autoregression(
            y[:t + 1], h, tax[:t + 1], tax[t + 1:t + 1 + h])
        f['Phillips curve'] = lambda t: phillips_curve(y[:t + 1], h, u[:t + 1])
        f['ARMA(1,1) in levels'] = lambda t: arma_in_levels(y[:t + 1], h)
    return f


BENCHMARK = {'CPI': 'Last 12 months', 'Industrial production': 'No change',
             'Unemployment': 'No change'}


def run_macro():
    data = load_macro()
    tables, errors = [], {}
    for name in data:
        for h, first in ((1, '2018-01-01'), (12, '2018-12-01')):
            e = evaluate(data[name], macro_forecasters(data, name, h), h, first)
            errors[name, h] = e
            t = summary(e, BENCHMARK[name], h)
            t.insert(0, 'Forecasts', len(e))
            t.insert(0, 'Horizon', h)
            t.insert(0, 'Series', name)
            tables.append(t.rename_axis('Model').reset_index())
    return data, pd.concat(tables, ignore_index=True), errors


def run_equities():
    """One-step forecasts of log prices: does an AR model beat the random walk?"""
    rows = []
    for sheet, n_test in (('equities_d', 500), ('equities_m', 60)):
        prices = pd.read_excel(HERE / 'equities.xlsx', sheet_name=sheet, index_col=0, parse_dates=True)
        for name in prices:
            y = 100 * np.log(prices[name].astype(float))
            v = y.to_numpy()
            f = {'No change': lambda t: 0.0, 'Drift': lambda t: drift(v[:t + 1], 1),
                 'AR (BIC)': lambda t: autoregression(v[:t + 1], 1)}
            t = summary(evaluate(y, f, 1, y.index[-n_test]), 'No change', 1)
            for m in ('Drift', 'AR (BIC)'):
                rows.append({'Frequency': 'daily' if sheet[-1] == 'd' else 'monthly', 'Series': name,
                             'Model': m, 'Relative RMSE': t.loc[m, 'Relative RMSE'],
                             'DM p-value': t.loc[m, 'DM p-value']})
    return pd.DataFrame(rows)


def plot_cpi(data, errors):
    e = errors['CPI', 12]
    y = data['CPI']
    actual = (y - y.shift(12)).loc[e.index]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(actual, color='black', lw=2.2, label='Actual')
    for name, color in (('Last 12 months', '#1f77b4'), ('AR (BIC) + tax', '#d62728'),
                        ('2% target', '#7f7f7f'), ('ARMA(1,1) in levels', '#ff7f0e')):
        ax.plot(actual + e[name], color=color, lw=1.4, label=name)
    ax.axhline(0, color='black', lw=0.5)
    ax.set_ylabel('12-month change, %')
    ax.set_title('Japanese inflation and forecasts made 12 months earlier')
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / 'cpi_12_months.png', dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    data, table, errors = run_macro()
    equities = run_equities()
    e = errors['CPI', 12]
    periods = pd.DataFrame({'2018-12 to 2021-12': np.sqrt((e[:'2021-12'] ** 2).mean()),
                            '2022-01 to 2023-04': np.sqrt((e['2022-01':] ** 2).mean())})
    table.to_csv(OUT / 'macro.csv', index=False, float_format='%.4f')
    equities.to_csv(OUT / 'equities.csv', index=False, float_format='%.4f')
    periods.rename_axis('Model').to_csv(OUT / 'cpi_12_months_by_period.csv', float_format='%.4f')
    plot_cpi(data, errors)
    with pd.option_context('display.width', 140):
        print(table.round(3).to_string(index=False))
        print('\nCPI, 12 months ahead, RMSE by period\n', periods.round(2).to_string())
        print('\nShare prices, relative to no change\n', equities.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
