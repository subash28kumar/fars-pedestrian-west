"""
Step 6 of the FARS paper (for the TRR version): extra checks that make the paper stronger.

  A. Data check: did the share of deaths with an UNKNOWN speed limit change differently
     in the West? (If so, the fast-road result could be a coding artifact.)
  B. Why did fast-road deaths rise more in the West? West-vs-rest "extra rise" for:
     speeding-related, driver drinking, pedestrian drinking, dark with/without street lights,
     freeways vs arterials, mid-block vs intersection, older pedestrians.
  C. How many EXTRA deaths per year in the West, and how many of them were on fast roads?

Needs (already in your FARS_2016_2024 folder):
    fars_peds.parquet, census_pop_2010_2019.csv, census_pop_2020_2024.csv
Run:
    python fars_trr_extra.py
Then copy everything it prints and send it to Claude.
Outputs: trr_A_unknowns.csv, trr_B_mechanisms.csv, trr_C_excess.csv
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
        long = p.melt(id_vars=["STATE"], value_vars=[f"POPESTIMATE{y}" for y in years],
                      var_name="YEAR", value_name="POP")
        long["YEAR"] = long["YEAR"].str[-4:].astype(int)
        long["STATE"] = pd.to_numeric(long["STATE"])
        parts.append(long)
    pop = pd.concat(parts, ignore_index=True)
    return pop[pop["STATE"] <= 56]


def period(y):
    return "PRE" if y in PRE else ("POST" if y in POST else "TRANS")


df = pd.read_parquet(BASE / "fars_peds.parquet")
df["PERIOD"] = df["YEAR"].map(period)
df["REGION"] = np.where(df["STATE"].isin(WEST), "West", "Rest")

pop = load_pop()
base = pop[pop["YEAR"].isin(list(PRE) + list(POST))].copy()
base["WEST"] = base["STATE"].isin(WEST).astype(int)
base["POSTP"] = base["YEAR"].isin(POST).astype(int)
base["WEST_POST"] = base["WEST"] * base["POSTP"]
base["LOGPOP"] = np.log(base["POP"])

spd = df["VSPD_LIM"].where(df["VSPD_LIM"].between(5, 90))
fast = (spd >= 45)
lgt, fs, sr = df["LGT_COND"], df["FUNC_SYS"], df["SPEEDREL"]

pd.set_option("display.width", 200)

# ---------------- A. Unknown speed limit and other unknowns ----------------
print("\n=== A. Share of deaths with unknown values (%), by region and period ===")
unk = pd.DataFrame({
    "REGION": df["REGION"], "PERIOD": df["PERIOD"],
    "Speed limit unknown": spd.isna(),
    "Speeding-related unknown": ~sr.isin([0, 2, 3, 4, 5]),
    "Road type (FUNC_SYS) unknown": ~fs.between(1, 7),
    "Light unknown": ~lgt.between(1, 7),
    "Ped. drinking unknown": ~df["DRINKING"].isin([0, 1]),
})
unk = unk[unk["PERIOD"] != "TRANS"]
a = (unk.groupby(["REGION", "PERIOD"]).mean().T * 100).round(1)
a = a[[("West", "PRE"), ("West", "POST"), ("Rest", "PRE"), ("Rest", "POST")]]
a.columns = ["West PRE", "West POST", "Rest PRE", "Rest POST"]
print(a.to_string())
a.to_csv(BASE / "trr_A_unknowns.csv")

# ---------------- B. Mechanisms: West x Post ratio of rate ratios ----------------
groups = {
    "All pedestrian deaths": pd.Series(True, index=df.index),
    "45+ mph": fast,
    "Under 45 mph": (spd < 45),
    "45+ mph, speeding-related": fast & sr.isin([2, 3, 4, 5]),
    "45+ mph, not speeding-related": fast & (sr == 0),
    "Speeding-related (any road)": sr.isin([2, 3, 4, 5]),
    "Driver drinking": df["DR_DRINK"] == 1,
    "Pedestrian drinking": df["DRINKING"] == 1,
    "Dark, street lights": lgt == 3,
    "Dark, no street lights": lgt == 2,
    "45+ mph, dark, street lights": fast & (lgt == 3),
    "45+ mph, dark, no street lights": fast & (lgt == 2),
    "Interstate / freeway (FUNC_SYS 1-2)": fs.isin([1, 2]),
    "Arterial (FUNC_SYS 3-4)": fs.isin([3, 4]),
    "Collector / local (FUNC_SYS 5-7)": fs.isin([5, 6, 7]),
    "45+ mph arterial": fast & fs.isin([3, 4]),
    "At intersection (RELJCT2 2-3)": df["RELJCT2"].isin([2, 3]),
    "Not at intersection (RELJCT2 1)": df["RELJCT2"] == 1,
    "Pedestrian age 65+": df["AGE"].between(65, 120),
    "Pedestrian age 18-64": df["AGE"].between(18, 64),
}


def panel_for(mask):
    c = df[mask.fillna(False)].groupby(["STATE", "YEAR"]).size().rename("D").reset_index()
    return base.merge(c, on=["STATE", "YEAR"], how="left").fillna({"D": 0})


rows = []
for name, mask in groups.items():
    p = panel_for(mask)
    sub = df[mask.fillna(False) & (df["PERIOD"] != "TRANS")]
    cnt = sub.groupby(["REGION", "PERIOD"]).size()
    popsum = p.groupby(["WEST", "POSTP"])["POP"].sum()
    dsum = p.groupby(["WEST", "POSTP"])["D"].sum()
    rate = dsum / popsum * 1e5
    w_chg = (rate[(1, 1)] / rate[(1, 0)] - 1) * 100
    r_chg = (rate[(0, 1)] / rate[(0, 0)] - 1) * 100
    try:
        res = smf.glm("D ~ C(STATE) + C(YEAR) + WEST_POST", data=p,
                      family=sm.families.Poisson(), offset=p["LOGPOP"]).fit(
            cov_type="cluster", cov_kwds={"groups": p["STATE"]})
        b, se = res.params["WEST_POST"], res.bse["WEST_POST"]
        rr, lo, hi, pv = np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), res.pvalues["WEST_POST"]
    except Exception as e:  # small groups can fail
        rr = lo = hi = pv = np.nan
    rows.append({"Group": name,
                 "West deaths/yr PRE": round(cnt.get(("West", "PRE"), 0) / 4),
                 "West deaths/yr POST": round(cnt.get(("West", "POST"), 0) / 3),
                 "West change %": round(w_chg, 1), "Rest change %": round(r_chg, 1),
                 "Ratio": round(rr, 2), "CI low": round(lo, 2), "CI high": round(hi, 2),
                 "p": round(pv, 4)})

b_tab = pd.DataFrame(rows)
print("\n=== B. Extra rise in the West vs rest (ratio of rate ratios, per population) ===")
print(b_tab.to_string(index=False))
b_tab.to_csv(BASE / "trr_B_mechanisms.csv", index=False)

# ---------------- C. Extra deaths per year in the West ----------------
# Expected West POST deaths if the West had followed the rest's trend:
#   expected = West POST population x West PRE rate x (rest POST rate / rest PRE rate)
print("\n=== C. Extra West deaths per year (observed minus expected from the rest's trend) ===")
c_rows = []
for name in ["All pedestrian deaths", "45+ mph", "Under 45 mph",
             "45+ mph, speeding-related", "45+ mph, not speeding-related",
             "Interstate / freeway (FUNC_SYS 1-2)", "Arterial (FUNC_SYS 3-4)",
             "Collector / local (FUNC_SYS 5-7)",
             "Dark, street lights", "Dark, no street lights"]:
    p = panel_for(groups[name])
    g = p.groupby(["WEST", "POSTP"])[["D", "POP"]].sum()
    rate = g["D"] / g["POP"]
    expected = g.loc[(1, 1), "POP"] * rate[(1, 0)] * rate[(0, 1)] / rate[(0, 0)]
    observed = g.loc[(1, 1), "D"]
    c_rows.append({"Group": name, "Observed West deaths/yr": round(observed / 3),
                   "Expected/yr": round(expected / 3),
                   "Extra deaths/yr": round((observed - expected) / 3)})
c_tab = pd.DataFrame(c_rows)
print(c_tab.to_string(index=False))
c_tab.to_csv(BASE / "trr_C_excess.csv", index=False)
print("\nDone. Please copy everything above and send it to Claude.")
