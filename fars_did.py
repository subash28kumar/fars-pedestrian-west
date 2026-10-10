"""
Step 4 of the FARS paper: did pedestrian death rates rise more in the West, and in which kinds of crashes?

Model (state-year panel, 50 states + DC):
    deaths ~ state + year + West x POST,  offset = log(population),  Poisson,
    standard errors clustered by state.
exp(West x POST) = how much more the West's death rate rose than the rest of the U.S.
(1.10 = the West's rise was 10% larger). PRE = 2016-19, POST = 2022-24 (2020-21 left out).

The same model is run for each crash type (dark, 45+ mph roads, SUV/pickup, ...),
to see where the West's extra rise came from.

Needs: fars_peds.parquet, census_pop_2010_2019.csv, census_pop_2020_2024.csv
Run:   python fars_did.py
Output: did_results.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

BASE = Path(__file__).resolve().parent
WEST = {2, 4, 6, 8, 15, 16, 30, 32, 35, 41, 49, 53, 56}
PRE, POST = range(2016, 2020), range(2022, 2025)


def load_pop():
    parts = []
    for fname, years in [("census_pop_2010_2019.csv", range(2016, 2020)),
                         ("census_pop_2020_2024.csv", range(2020, 2025))]:
        p = pd.read_csv(BASE / fname, encoding="latin-1")
        p = p[pd.to_numeric(p["SUMLEV"], errors="coerce") == 40]
        long = p.melt(id_vars=["STATE", "NAME"], value_vars=[f"POPESTIMATE{y}" for y in years],
                      var_name="YEAR", value_name="POP")
        long["YEAR"] = long["YEAR"].str[-4:].astype(int)
        long["STATE"] = pd.to_numeric(long["STATE"])
        parts.append(long)
    pop = pd.concat(parts, ignore_index=True)
    return pop[pop["STATE"] <= 56]          # 50 states + DC (drops Puerto Rico)


df = pd.read_parquet(BASE / "fars_peds.parquet")
df = df[df["YEAR"].isin(list(PRE) + list(POST))]

spd = df["VSPD_LIM"].where(df["VSPD_LIM"].between(5, 90))
bt = df["BODY_TYP"].where(df["BODY_TYP"] < 98)
lg = df["LGT_COND"]
suv_pu = bt.isin([14, 15, 16, 19]) | bt.between(30, 39)

CATS = {
    "All pedestrian deaths": pd.Series(True, index=df.index),
    "Dark": lg.isin([2, 3, 6]),
    "Daylight, dawn or dusk": lg.isin([1, 4, 5]),
    "Speed limit 45+ mph": spd >= 45,
    "Speed limit under 45 mph": spd < 45,
    "Dark AND 45+ mph": lg.isin([2, 3, 6]) & (spd >= 45),
    "Struck by SUV or pickup": suv_pu & bt.notna(),
    "Struck by other vehicle": ~suv_pu & bt.notna(),
    "Hit-and-run": df["HIT_RUN"] == 1,
    "Urban": df["RUR_URB"] == 2,
    "Rural": df["RUR_URB"] == 1,
}

pop = load_pop()
panel_base = pop[pop["YEAR"].isin(list(PRE) + list(POST))].copy()
panel_base["WEST"] = panel_base["STATE"].isin(WEST).astype(int)
panel_base["POSTP"] = panel_base["YEAR"].isin(POST).astype(int)
panel_base["WEST_POST"] = panel_base["WEST"] * panel_base["POSTP"]
panel_base["LOGPOP"] = np.log(panel_base["POP"])

rows = []
for name, mask in CATS.items():
    counts = df[mask.fillna(False)].groupby(["STATE", "YEAR"]).size().rename("DEATHS")
    panel = panel_base.merge(counts.reset_index(), on=["STATE", "YEAR"], how="left").fillna({"DEATHS": 0})

    # Rates per 100,000 (annual average) by region and period
    agg = panel.groupby(["WEST", "POSTP"])[["DEATHS", "POP"]].sum()
    rate = (agg["DEATHS"] / agg["POP"] * 1e5)

    fit = smf.glm("DEATHS ~ C(STATE) + C(YEAR) + WEST_POST", data=panel,
                  family=sm.families.Poisson(), offset=panel["LOGPOP"]).fit(
        cov_type="cluster", cov_kwds={"groups": panel["STATE"]})
    b, se = fit.params["WEST_POST"], fit.bse["WEST_POST"]
    rows.append({
        "Crash type": name,
        "Deaths PRE+POST": int(panel["DEATHS"].sum()),
        "West PRE": rate[(1, 0)], "West POST": rate[(1, 1)],
        "Rest PRE": rate[(0, 0)], "Rest POST": rate[(0, 1)],
        "West change %": (rate[(1, 1)] / rate[(1, 0)] - 1) * 100,
        "Rest change %": (rate[(0, 1)] / rate[(0, 0)] - 1) * 100,
        "Extra West rise (ratio)": np.exp(b),
        "95% CI low": np.exp(b - 1.96 * se),
        "95% CI high": np.exp(b + 1.96 * se),
        "p": fit.pvalues["WEST_POST"],
    })

res = pd.DataFrame(rows)
res.to_csv(BASE / "did_results.csv", index=False)
pd.set_option("display.width", 200)
out = res.copy()
for c in ["West PRE", "West POST", "Rest PRE", "Rest POST"]:
    out[c] = out[c].round(3)
for c in ["West change %", "Rest change %"]:
    out[c] = out[c].round(1)
for c in ["Extra West rise (ratio)", "95% CI low", "95% CI high"]:
    out[c] = out[c].round(2)
out["p"] = out["p"].round(3)
print("\nDeaths per 100,000 people per year; 'Extra West rise' = ratio of rate ratios (West vs rest, POST vs PRE)\n")
print(out.to_string(index=False))
print("\nSaved did_results.csv")
