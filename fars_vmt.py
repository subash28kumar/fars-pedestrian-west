"""
Step 7 of the FARS paper: the "more driving" check.

Repeats the West x POST model with vehicle-miles traveled (VMT) as the exposure instead of
population, and checks whether driving itself rebounded more in the West.

  1. How much did VMT change in the West vs the rest of the U.S.?
  2. Extra West rise in deaths per VMT (all deaths, 45+ mph, dark, dark and 45+ mph)
  3. Exposure-matched: deaths on arterial roads per arterial-road VMT

Needs: fars_peds.parquet, census_pop_2010_2019.csv, census_pop_2020_2024.csv, fhwa_vmt.csv
Run:   python fars_vmt.py
Output: vmt_results.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

BASE = Path(__file__).resolve().parent
WEST = {2, 4, 6, 8, 15, 16, 30, 32, 35, 41, 49, 53, 56}
PRE, POST = range(2016, 2020), range(2022, 2025)
KEEP = list(PRE) + list(POST)
# FHWA functional classes that match FARS FUNC_SYS 2-4 (non-Interstate arterials)
ARTERIAL_FCLASS = {"Other Freeways and Expressways", "Other Principal Arterial", "Minor Arterial"}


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
    return pop[pop["STATE"] <= 56]


pop = load_pop()
name_to_fips = pop.drop_duplicates("STATE").set_index("NAME")["STATE"].to_dict()

vmt = pd.read_csv(BASE / "fhwa_vmt.csv", low_memory=False)
vmt["V"] = pd.to_numeric(vmt["VMT"].astype(str).str.replace(",", ""), errors="coerce")
vmt["STATE"] = vmt["State"].map(name_to_fips)
vmt = vmt[vmt["STATE"].notna() & vmt["Year"].isin(KEEP)]
vmt_all = vmt.groupby(["STATE", "Year"])["V"].sum().rename("VMT")
vmt_art = vmt[vmt["FClass"].isin(ARTERIAL_FCLASS)].groupby(["STATE", "Year"])["V"].sum().rename("VMT_ART")
ex = pd.concat([vmt_all, vmt_art], axis=1).reset_index().rename(columns={"Year": "YEAR"})
ex["STATE"] = ex["STATE"].astype(int)

base = pop[pop["YEAR"].isin(KEEP)].merge(ex, on=["STATE", "YEAR"], how="inner")
base["WEST"] = base["STATE"].isin(WEST).astype(int)
base["POSTP"] = base["YEAR"].isin(POST).astype(int)
base["WEST_POST"] = base["WEST"] * base["POSTP"]
print(f"Panel: {base['STATE'].nunique()} states x {base['YEAR'].nunique()} years "
      f"({min(KEEP)}-2019 vs 2022-{max(KEEP)})")

# ---------- 1. Did driving rebound more in the West? ----------
base["LOGVMT"] = np.log(base["VMT"])
ols = smf.ols("LOGVMT ~ C(STATE) + C(YEAR) + WEST_POST", data=base).fit(
    cov_type="cluster", cov_kwds={"groups": base["STATE"]})
b, se = ols.params["WEST_POST"], ols.bse["WEST_POST"]
agg = base.groupby(["WEST", "POSTP"])["VMT"].sum() / base.groupby(["WEST", "POSTP"])["YEAR"].nunique()
print("\n1. Vehicle-miles traveled (billions per year)")
print(f"   West: {agg[(1, 0)] / 1e9:,.0f} -> {agg[(1, 1)] / 1e9:,.0f}  ({(agg[(1, 1)] / agg[(1, 0)] - 1) * 100:+.1f}%)")
print(f"   Rest: {agg[(0, 0)] / 1e9:,.0f} -> {agg[(0, 1)] / 1e9:,.0f}  ({(agg[(0, 1)] / agg[(0, 0)] - 1) * 100:+.1f}%)")
print(f"   West vs rest, relative VMT change: {(np.exp(b) - 1) * 100:+.1f}% "
      f"(95% CI {(np.exp(b - 1.96 * se) - 1) * 100:+.1f} to {(np.exp(b + 1.96 * se) - 1) * 100:+.1f}%)")

# ---------- 2-3. Deaths per VMT ----------
df = pd.read_parquet(BASE / "fars_peds.parquet")
df = df[df["YEAR"].isin(KEEP)]
spd = df["VSPD_LIM"].where(df["VSPD_LIM"].between(5, 90))
dark = df["LGT_COND"].isin([2, 3, 6])
OUT = [
    ("All pedestrian deaths", pd.Series(True, index=df.index), "POP", "Population"),
    ("All pedestrian deaths", pd.Series(True, index=df.index), "VMT", "All VMT"),
    ("Speed limit 45+ mph", (spd >= 45).fillna(False), "POP", "Population"),
    ("Speed limit 45+ mph", (spd >= 45).fillna(False), "VMT", "All VMT"),
    ("Dark", dark, "VMT", "All VMT"),
    ("Dark AND 45+ mph", dark & (spd >= 45).fillna(False), "VMT", "All VMT"),
    ("Arterial roads (non-Interstate)", df["FUNC_SYS"].isin([2, 3, 4]), "VMT_ART", "Arterial VMT"),
]

rows = []
for name, mask, expo, elabel in OUT:
    c = df[mask].groupby(["STATE", "YEAR"]).size().rename("DEATHS").reset_index()
    panel = base.merge(c, on=["STATE", "YEAR"], how="left").fillna({"DEATHS": 0})
    panel = panel[panel[expo] > 0]
    off = np.log(panel[expo])
    fit = smf.glm("DEATHS ~ C(STATE) + C(YEAR) + WEST_POST", data=panel,
                  family=sm.families.Poisson(), offset=off).fit(
        cov_type="cluster", cov_kwds={"groups": panel["STATE"]})
    b, se = fit.params["WEST_POST"], fit.bse["WEST_POST"]
    a = panel.groupby(["WEST", "POSTP"])[["DEATHS", expo]].sum()
    scale = 1e5 if expo == "POP" else 1e9
    r = a["DEATHS"] / a[expo] * scale
    rows.append({"Deaths": name, "Exposure": elabel,
                 "Rate unit": "per 100,000 people" if expo == "POP" else "per billion VMT",
                 "West PRE": r[(1, 0)], "West POST": r[(1, 1)], "Rest PRE": r[(0, 0)], "Rest POST": r[(0, 1)],
                 "Extra West rise": np.exp(b), "CI low": np.exp(b - 1.96 * se),
                 "CI high": np.exp(b + 1.96 * se), "p": fit.pvalues["WEST_POST"]})

res = pd.DataFrame(rows)
res.to_csv(BASE / "vmt_results.csv", index=False)
pd.set_option("display.width", 220)
show = res.copy()
for c in ["West PRE", "West POST", "Rest PRE", "Rest POST"]:
    show[c] = show[c].round(3)
show["Extra West rise (95% CI)"] = show.apply(
    lambda r: f"{r['Extra West rise']:.2f} ({r['CI low']:.2f}-{r['CI high']:.2f})", axis=1)
show["p"] = show["p"].round(3)
print("\n2-3. Extra West rise with population vs VMT as exposure\n")
print(show[["Deaths", "Exposure", "Rate unit", "West PRE", "West POST", "Rest PRE", "Rest POST",
            "Extra West rise (95% CI)", "p"]].to_string(index=False))
print("\nSaved vmt_results.csv")
