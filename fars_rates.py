"""
Step 3 of the FARS paper: pedestrian death RATES by state, and what changed.

Uses fars_peds.parquet (from fars_build.py) plus U.S. Census state population
estimates (downloaded once, then saved next to this script).

Periods match the first paper: PRE = 2016-2019, POST = 2022-2024 (2020-21 = transition).

Run from your FARS_2016_2024 folder:
    python fars_rates.py

Outputs:
  state_rates.csv          deaths and rate per 100,000 people, by state and period
  region_composition.csv   crash characteristics, West vs rest, PRE vs POST
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
WEST = {2, 4, 6, 8, 15, 16, 30, 32, 35, 41, 49, 53, 56}
PRE, POST = range(2016, 2020), range(2022, 2025)

CENSUS = [
    ("https://www2.census.gov/programs-surveys/popest/datasets/2010-2019/national/totals/nst-est2019-alldata.csv",
     "census_pop_2010_2019.csv", range(2016, 2020)),
    ("https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/state/totals/NST-EST2024-alldata.csv",
     "census_pop_2020_2024.csv", range(2020, 2025)),
]


def load_pop():
    parts = []
    for url, fname, years in CENSUS:
        cache = BASE / fname
        if cache.exists():
            p = pd.read_csv(cache, encoding="latin-1")
        else:
            print(f"Downloading Census population: {fname}")
            p = pd.read_csv(url, encoding="latin-1")
            p.to_csv(cache, index=False)
        p = p[pd.to_numeric(p["SUMLEV"], errors="coerce") == 40]
        long = p.melt(id_vars=["STATE", "NAME"],
                      value_vars=[f"POPESTIMATE{y}" for y in years],
                      var_name="YEAR", value_name="POP")
        long["YEAR"] = long["YEAR"].str[-4:].astype(int)
        long["STATE"] = pd.to_numeric(long["STATE"])
        parts.append(long)
    return pd.concat(parts, ignore_index=True)


def period(y):
    return "PRE" if y in PRE else ("POST" if y in POST else "TRANSITION")


df = pd.read_parquet(BASE / "fars_peds.parquet")
df["PERIOD"] = df["YEAR"].map(period)
df["REGION"] = np.where(df["STATE"].isin(WEST), "West", "Rest of U.S.")
pop = load_pop()

# ---------- 1. Rates by state ----------
deaths = df.groupby(["STATE", "YEAR"]).size().rename("DEATHS").reset_index()
yr = pop.merge(deaths, on=["STATE", "YEAR"], how="left").fillna({"DEATHS": 0})
yr["PERIOD"] = yr["YEAR"].map(period)
yr["REGION"] = np.where(yr["STATE"].isin(WEST), "West", "Rest of U.S.")

st = (yr[yr["PERIOD"] != "TRANSITION"]
      .groupby(["STATE", "NAME", "REGION", "PERIOD"])[["DEATHS", "POP"]].sum()
      .unstack("PERIOD"))
st.columns = [f"{a}_{b}" for a, b in st.columns]
st = st.reset_index()
st["RATE_PRE"] = st["DEATHS_PRE"] / st["POP_PRE"] * 1e5
st["RATE_POST"] = st["DEATHS_POST"] / st["POP_POST"] * 1e5
st["RATE_CHANGE"] = st["RATE_POST"] - st["RATE_PRE"]
st["PCT_CHANGE"] = st["RATE_CHANGE"] / st["RATE_PRE"] * 100
st["DEATHS_PER_YR_PRE"] = st["DEATHS_PRE"] / len(PRE)
st["DEATHS_PER_YR_POST"] = st["DEATHS_POST"] / len(POST)
st = st.sort_values("RATE_CHANGE", ascending=False)
st.to_csv(BASE / "state_rates.csv", index=False)

show = ["NAME", "REGION", "DEATHS_PER_YR_PRE", "DEATHS_PER_YR_POST", "RATE_PRE", "RATE_POST", "RATE_CHANGE", "PCT_CHANGE"]
fmt = st[show].round({"DEATHS_PER_YR_PRE": 0, "DEATHS_PER_YR_POST": 0, "RATE_PRE": 2,
                      "RATE_POST": 2, "RATE_CHANGE": 2, "PCT_CHANGE": 1})
print("\nPedestrian deaths per 100,000 people (annual average), PRE 2016-19 vs POST 2022-24")
print("\nLargest increases:")
print(fmt.head(12).to_string(index=False))
print("\nDecreases or smallest increases:")
print(fmt.tail(8).to_string(index=False))

reg = (yr[yr["PERIOD"] != "TRANSITION"].groupby(["REGION", "PERIOD"])[["DEATHS", "POP"]].sum())
reg["RATE"] = reg["DEATHS"] / reg["POP"] * 1e5
reg = reg["RATE"].unstack("PERIOD")[["PRE", "POST"]]
reg["CHANGE"] = reg["POST"] - reg["PRE"]
reg["PCT_CHANGE"] = reg["CHANGE"] / reg["PRE"] * 100
print("\nRegion rates per 100,000:")
print(reg.round(2).to_string())
is_w = st["REGION"] == "West"
up = st["RATE_CHANGE"] > 0
print(f"\nWest states with a rate increase: {(up & is_w).sum()} of {is_w.sum()};  "
      f"rest: {(up & ~is_w).sum()} of {(~is_w).sum()}")

# ---------- 2. What changed in the crashes, West vs rest ----------
spd = df["VSPD_LIM"].where(df["VSPD_LIM"].between(5, 90))
bt = df["BODY_TYP"]
sr = df["SPEEDREL"]
flags = pd.DataFrame({
    "REGION": df["REGION"], "PERIOD": df["PERIOD"],
    "Dark (%)": df["LGT_COND"].isin([2, 3, 6]).astype(float).where(df["LGT_COND"].between(1, 7)),
    "Speed limit 40+ mph (%)": (spd >= 40).astype(float).where(spd.notna()),
    "Speed limit 45+ mph (%)": (spd >= 45).astype(float).where(spd.notna()),
    "SUV or pickup (%)": (bt.isin([14, 15, 16, 19]) | bt.between(30, 39)).astype(float).where(bt.notna() & (bt < 98)),
    "Speeding-related (%)": sr.isin([2, 3, 4, 5]).astype(float).where(sr.isin([0, 2, 3, 4, 5])),
    "Hit-and-run (%)": (df["HIT_RUN"] == 1).astype(float).where(df["HIT_RUN"].isin([0, 1])),
    "Urban (%)": (df["RUR_URB"] == 2).astype(float).where(df["RUR_URB"].isin([1, 2])),
    "Arterial road (%)": df["FUNC_SYS"].isin([3, 4]).astype(float).where(df["FUNC_SYS"].between(1, 7)),
    "Age 65+ (%)": (df["AGE"] >= 65).astype(float).where(df["AGE"].between(0, 120)),
})
flags = flags[flags["PERIOD"] != "TRANSITION"]
comp = flags.groupby(["REGION", "PERIOD"]).mean().T * 100
comp = comp[[("West", "PRE"), ("West", "POST"), ("Rest of U.S.", "PRE"), ("Rest of U.S.", "POST")]]
comp.columns = ["West PRE", "West POST", "Rest PRE", "Rest POST"]
comp["West change"] = comp["West POST"] - comp["West PRE"]
comp["Rest change"] = comp["Rest POST"] - comp["Rest PRE"]
comp.round(1).to_csv(BASE / "region_composition.csv")
print("\nCrash characteristics of pedestrian deaths (percentage points):")
print(comp.round(1).to_string())
print("\nSaved state_rates.csv and region_composition.csv")
