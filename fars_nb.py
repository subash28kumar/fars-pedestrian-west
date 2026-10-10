"""
Step 8 of the FARS paper: negative binomial check with the dispersion ESTIMATED from the data
(the earlier check fixed it at 0.05). Reviewers expect this version.

Model: deaths ~ state + year + West x POST, offset = log(population), standard errors clustered by state.
PRE = 2016-19, POST = 2022-24.

Needs: fars_peds.parquet, census_pop_2010_2019.csv, census_pop_2020_2024.csv
Run:   python fars_nb.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
WEST = {2, 4, 6, 8, 15, 16, 30, 32, 35, 41, 49, 53, 56}
PRE, POST = range(2016, 2020), range(2022, 2025)
KEEP = list(PRE) + list(POST)


def load_pop():
    parts = []
    for fname, years in [("census_pop_2010_2019.csv", range(2016, 2020)),
                         ("census_pop_2020_2024.csv", range(2020, 2025))]:
        p = pd.read_csv(BASE / fname, encoding="latin-1")
        p = p[pd.to_numeric(p["SUMLEV"], errors="coerce") == 40]
        long = p.melt(id_vars=["STATE"], value_vars=[f"POPESTIMATE{y}" for y in years],
                      var_name="YEAR", value_name="POP")
        long["YEAR"] = long["YEAR"].str[-4:].astype(int)
        long["STATE"] = pd.to_numeric(long["STATE"])
        parts.append(long)
    pop = pd.concat(parts, ignore_index=True)
    return pop[(pop["STATE"] <= 56) & pop["YEAR"].isin(KEEP)]


df = pd.read_parquet(BASE / "fars_peds.parquet")
df = df[df["YEAR"].isin(KEEP)]
spd = df["VSPD_LIM"].where(df["VSPD_LIM"].between(5, 90))
dark = df["LGT_COND"].isin([2, 3, 6])
OUTCOMES = {
    "All pedestrian deaths": pd.Series(True, index=df.index),
    "Speed limit 45+ mph": (spd >= 45).fillna(False),
    "Dark": dark,
    "Dark AND 45+ mph": dark & (spd >= 45).fillna(False),
}

base = load_pop()
base["WEST_POST"] = base["STATE"].isin(WEST).astype(int) * base["YEAR"].isin(POST).astype(int)
base["LOGPOP"] = np.log(base["POP"])

rows = []
for name, mask in OUTCOMES.items():
    c = df[mask].groupby(["STATE", "YEAR"]).size().rename("DEATHS").reset_index()
    panel = base.merge(c, on=["STATE", "YEAR"], how="left").fillna({"DEATHS": 0})
    f = "DEATHS ~ C(STATE) + C(YEAR) + WEST_POST"
    # Start from the Poisson fit, then estimate the dispersion (alpha) by maximum likelihood
    pois = smf.poisson(f, data=panel, offset=panel["LOGPOP"]).fit(disp=0, maxiter=200)
    m = smf.negativebinomial(f, data=panel, offset=panel["LOGPOP"])
    start = np.append(pois.params.values, 0.01)
    for method in ["newton", "bfgs", "nm"]:
        r = m.fit(start_params=start, method=method, maxiter=5000, disp=0,
                  cov_type="cluster", cov_kwds={"groups": panel["STATE"]})
        b, se = r.params["WEST_POST"], r.bse["WEST_POST"]
        if np.isfinite(se) and r.mle_retvals.get("converged", False):
            break
    rows.append({"Deaths": name,
                 "Estimated dispersion (alpha)": round(r.params["alpha"], 4),
                 "Extra West rise": f"{np.exp(b):.2f} ({np.exp(b - 1.96 * se):.2f}-{np.exp(b + 1.96 * se):.2f})",
                 "p": round(r.pvalues["WEST_POST"], 3),
                 "Converged": r.mle_retvals.get("converged")})

res = pd.DataFrame(rows)
res.to_csv(BASE / "nb_results.csv", index=False)
pd.set_option("display.width", 200)
print("\nNegative binomial with estimated dispersion (ratio of rate ratios, 95% CI)\n")
print(res.to_string(index=False))
print("\nSaved nb_results.csv")
