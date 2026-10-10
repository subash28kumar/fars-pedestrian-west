"""
Step 5 of the FARS paper: robustness checks for the West's extra rise.

  A. Year-by-year (event-study) estimates: was the West already rising faster before 2020?
     West x year interactions, 2019 = reference, all years 2016-2024 included.
  B. Leave-one-state-out: does any single Western state drive the result?
  C. Other model choices: negative binomial; transition years 2020-21 included.

Each check is run for all pedestrian deaths and for deaths on 45+ mph roads.

Needs: fars_peds.parquet, census_pop_2010_2019.csv, census_pop_2020_2024.csv
Run:   python fars_robust.py
Output: robust_eventstudy.csv, robust_checks.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

BASE = Path(__file__).resolve().parent
WEST = {2, 4, 6, 8, 15, 16, 30, 32, 35, 41, 49, 53, 56}
NAMES = {2: "Alaska", 4: "Arizona", 6: "California", 8: "Colorado", 15: "Hawaii", 16: "Idaho",
         30: "Montana", 32: "Nevada", 35: "New Mexico", 41: "Oregon", 49: "Utah",
         53: "Washington", 56: "Wyoming"}
PRE, POST = range(2016, 2020), range(2022, 2025)
YEARS = range(2016, 2025)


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
    return pop[pop["STATE"] <= 56]


df = pd.read_parquet(BASE / "fars_peds.parquet")
spd = df["VSPD_LIM"].where(df["VSPD_LIM"].between(5, 90))
OUTCOMES = {"All pedestrian deaths": pd.Series(True, index=df.index),
            "Speed limit 45+ mph": (spd >= 45).fillna(False)}

pop = load_pop()
base = pop.copy()
base["WEST"] = base["STATE"].isin(WEST).astype(int)
base["POSTP"] = base["YEAR"].isin(POST).astype(int)
base["TRANS"] = base["YEAR"].isin([2020, 2021]).astype(int)
base["WEST_POST"] = base["WEST"] * base["POSTP"]
base["WEST_TRANS"] = base["WEST"] * base["TRANS"]
base["LOGPOP"] = np.log(base["POP"])


def panel_for(mask):
    c = df[mask].groupby(["STATE", "YEAR"]).size().rename("DEATHS").reset_index()
    return base.merge(c, on=["STATE", "YEAR"], how="left").fillna({"DEATHS": 0})


def fit(formula, data, family=None):
    family = family or sm.families.Poisson()
    return smf.glm(formula, data=data, family=family, offset=data["LOGPOP"]).fit(
        cov_type="cluster", cov_kwds={"groups": data["STATE"]})


def ratio(res, term):
    b, se = res.params[term], res.bse[term]
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), res.pvalues[term]


es_rows, chk_rows = [], []
for oname, mask in OUTCOMES.items():
    panel = panel_for(mask)

    # ---- A. event study (2019 = reference) ----
    for y in YEARS:
        if y != 2019:
            panel[f"W{y}"] = panel["WEST"] * (panel["YEAR"] == y)
    terms = " + ".join(f"W{y}" for y in YEARS if y != 2019)
    r = fit(f"DEATHS ~ C(STATE) + C(YEAR) + {terms}", panel)
    for y in YEARS:
        if y == 2019:
            es_rows.append({"Outcome": oname, "Year": y, "Ratio": 1.0, "CI low": 1.0, "CI high": 1.0, "p": np.nan})
        else:
            rr, lo, hi, p = ratio(r, f"W{y}")
            es_rows.append({"Outcome": oname, "Year": y, "Ratio": rr, "CI low": lo, "CI high": hi, "p": p})

    main = panel[panel["YEAR"].isin(list(PRE) + list(POST))]

    # Main estimate (same as fars_did.py)
    rr, lo, hi, p = ratio(fit("DEATHS ~ C(STATE) + C(YEAR) + WEST_POST", main), "WEST_POST")
    chk_rows.append({"Outcome": oname, "Check": "Main model (Poisson, 2020-21 excluded)",
                     "Ratio": rr, "CI low": lo, "CI high": hi, "p": p})

    # ---- C. other model choices ----
    rr, lo, hi, p = ratio(fit("DEATHS ~ C(STATE) + C(YEAR) + WEST_POST", main,
                              sm.families.NegativeBinomial(alpha=0.05)), "WEST_POST")
    chk_rows.append({"Outcome": oname, "Check": "Negative binomial", "Ratio": rr, "CI low": lo, "CI high": hi, "p": p})
    rr, lo, hi, p = ratio(fit("DEATHS ~ C(STATE) + C(YEAR) + WEST_POST + WEST_TRANS", panel), "WEST_POST")
    chk_rows.append({"Outcome": oname, "Check": "All years incl. 2020-21 (separate transition term)",
                     "Ratio": rr, "CI low": lo, "CI high": hi, "p": p})

    # ---- B. leave one Western state out ----
    for s in sorted(WEST):
        sub = main[main["STATE"] != s]
        rr, lo, hi, p = ratio(fit("DEATHS ~ C(STATE) + C(YEAR) + WEST_POST", sub), "WEST_POST")
        chk_rows.append({"Outcome": oname, "Check": f"Without {NAMES[s]}",
                         "Ratio": rr, "CI low": lo, "CI high": hi, "p": p})

es = pd.DataFrame(es_rows)
chk = pd.DataFrame(chk_rows)
es.to_csv(BASE / "robust_eventstudy.csv", index=False)
chk.to_csv(BASE / "robust_checks.csv", index=False)

pd.set_option("display.width", 200)
print("\nA. Year-by-year West vs rest (ratio relative to 2019; 1.00 = same change as rest of U.S.)\n")
wide = es.assign(txt=es.apply(lambda r: f"{r['Ratio']:.2f} ({r['CI low']:.2f}-{r['CI high']:.2f})", axis=1))
print(wide.pivot(index="Year", columns="Outcome", values="txt").to_string())

print("\nB/C. Robustness of the extra West rise (ratio, 95% CI, p)\n")
chk["Result"] = chk.apply(lambda r: f"{r['Ratio']:.2f} ({r['CI low']:.2f}-{r['CI high']:.2f}), p={r['p']:.3f}", axis=1)
print(chk.pivot(index="Check", columns="Outcome", values="Result")
      .reindex(chk["Check"].drop_duplicates()).to_string())
print("\nSaved robust_eventstudy.csv and robust_checks.csv")
