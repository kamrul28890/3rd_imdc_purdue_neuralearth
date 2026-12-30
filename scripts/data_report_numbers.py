"""Print every number quoted in reports/data_findings_report_v2.tex that the notebooks do not show.

Usage: python scripts/data_report_numbers.py
"""
import numpy as np
import pandas as pd

from imdc.data.aggregate import aggregate_cases_to_state, population_weighted_national_climate
from imdc.data.loaders import (load_access_afya, load_cases, load_climate, load_environ_vars, load_forecasting_climate,
                               load_ocean_indices, load_population)


def lagged_corr(a, b, lag):
    """corr(a[t], b[t-lag]): a positive lag means that b leads a."""
    return a.reset_index(drop=True).corr(b.reset_index(drop=True).shift(lag))


assert np.isclose(lagged_corr(pd.Series([0, 0, 1, 5, 2, 0, 3]), pd.Series([1, 5, 2, 0, 3, 9, 9]), 2), 1)

dengue, pop = load_cases("dengue"), load_population()
geo_uf = dengue[["geocode", "uf"]].drop_duplicates()
state = {"dengue": aggregate_cases_to_state(dengue), "chikungunya": aggregate_cases_to_state(load_cases("chikungunya"))}
for name, s in state.items():
    nat = s.groupby("date").casos.sum()
    year = nat.groupby(nat.index.year)
    print(f"\n{name}: annual total, highest week\n", pd.DataFrame({"total": year.sum(), "peak": year.max(), "on": year.idxmax()}))
nat = state["dengue"].groupby("date", as_index=False).casos.sum()
annual = state["dengue"].assign(year=lambda d: d.date.dt.year).query("2011 <= year <= 2025").groupby(["uf", "year"]).casos.sum()
total = annual.groupby("uf").sum().sort_values(ascending=False)
print("\nmedian annual total", annual.groupby("year").sum().median(), "\ntop six states\n", total.head(6), total.head(6).sum() / total.sum())
state_pop = pop.merge(geo_uf).groupby(["uf", "year"]).population.sum()
print("\nincidence per 100,000\n", (annual / state_pop * 1e5).dropna().unstack().loc[["RS", "SC", "PR"]].round(1).T)
chik = state["chikungunya"].assign(year=lambda d: d.date.dt.year).groupby(["uf", "year"]).casos.sum()
both = pd.concat([annual, chik], axis=1, keys=["d", "c"]).dropna().query("d > 0 and c > 0")
print("\ndengue against chikungunya, log-log r", np.log1p(both).corr().iloc[0, 1], "n", len(both))

climate = population_weighted_national_climate(load_climate(), pop, geo_uf)
m = nat.merge(climate, on="date").sort_values("date")
week, y = m.date.dt.isocalendar().week, np.log1p(m.casos)
for v in ["temp_med", "precip_med", "rel_humid_med"]:
    for label, f in [("raw", lambda s: s), ("week-of-year mean removed", lambda s: s - s.groupby(week).transform("mean"))]:
        r = pd.Series({lag: lagged_corr(f(y), f(m[v]), lag) for lag in range(21)})
        print(v, label, "lag", r.abs().idxmax(), "r", round(r[r.abs().idxmax()], 2))
enso = load_ocean_indices().assign(year=lambda d: d.date.dt.year).groupby("year").enso.mean()
print("annual cases against ENSO r", annual.groupby("year").sum().corr(enso))

access = load_access_afya().set_index("access_date").access_count.resample("W-SUN").sum().rename_axis("date").reset_index()
m = nat.merge(access, on="date").sort_values("date")
print("weeks with no recorded search", m.date[m.access_count == 0].dt.date.tolist())
filled = m.access_count.replace(0, np.nan).interpolate()
print("access r at lags -1, 0, 1", [round(lagged_corr(np.log1p(m.casos), np.log1p(filled), lag), 2) for lag in (-1, 0, 1)])

muni = dengue.assign(year=dengue.date.dt.year).query("2011 <= year <= 2025").groupby(["geocode", "year"], as_index=False).casos.sum()
muni = muni.merge(pop[pop.year == 2024][["geocode", "population"]]).merge(load_environ_vars()[["geocode", "koppen"]])
muni["incidence"] = muni.casos / muni.population * 1e5
print(muni.groupby("koppen").agg(incidence=("incidence", "median"), municipalities=("geocode", "nunique")).sort_values("incidence", ascending=False).round(1))
fc = load_forecasting_climate()
print("ECMWF issue months", fc.reference_month.min().date(), fc.reference_month.max().date())
