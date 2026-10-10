"""
Step 2 of the FARS paper: build one pedestrian-fatality dataset for 2016-2024.

For every pedestrian killed in a FARS crash, this script joins:
  - crash details (state, light, road type, junction, time)   from accident.csv
  - the striking vehicle (body type, model year, speed limit,
    speeding-related, travel speed, hit-and-run)               from vehicle.csv
  - pedestrian crash type and location                        from pbtype.csv

Put this script in your FARS_2016_2024 folder (after running fars_unzip.py) and run:
    python fars_build.py

Output: fars_peds.parquet (one row per pedestrian killed) and a short summary.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
YEARS = range(2016, 2025)

PERSON_COLS = ["ST_CASE", "VEH_NO", "PER_NO", "STR_VEH", "AGE", "SEX", "PER_TYP",
               "INJ_SEV", "LOCATION", "DRINKING", "HISPANIC"]
ACCIDENT_COLS = ["ST_CASE", "STATE", "MONTH", "DAY_WEEK", "HOUR", "RUR_URB", "FUNC_SYS",
                 "LGT_COND", "WEATHER", "RELJCT2", "TYP_INT", "VE_TOTAL", "LATITUDE", "LONGITUD"]
VEHICLE_COLS = ["ST_CASE", "VEH_NO", "BODY_TYP", "VPICBODYCLASS", "MOD_YEAR", "VSPD_LIM",
                "SPEEDREL", "TRAV_SP", "HIT_RUN", "DR_DRINK", "GVWR", "GVWR_FROM"]
PBTYPE_COLS = ["ST_CASE", "PER_NO", "PEDCTYPE", "PEDLOC", "PEDPOS"]

# Census West region (state FIPS codes): AK AZ CA CO HI ID MT NV NM OR UT WA WY
WEST = {2, 4, 6, 8, 15, 16, 30, 32, 35, 41, 49, 53, 56}


def find_csv(year, table):
    folder = BASE / f"FARS{year}NationalCSV"
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() == ".csv" and p.stem.lower() == table:
            return p
    raise FileNotFoundError(f"{table}.csv not found for {year}")


def norm(col):
    # Some years start the file with a hidden byte-order mark, which hides the first column name
    return col.replace("\ufeff", "").replace("\u00ef\u00bb\u00bf", "").strip().upper()


def read(year, table, wanted):
    path = find_csv(year, table)
    wanted_up = {c.upper() for c in wanted}
    df = pd.read_csv(path, encoding="latin-1", low_memory=False,
                     usecols=lambda c: norm(c) in wanted_up)
    df.columns = [norm(c) for c in df.columns]
    for c in wanted:
        if c not in df.columns:
            df[c] = np.nan
    return df[wanted]


frames = []
for year in YEARS:
    per = read(year, "person", PERSON_COLS)
    peds = per[(per["PER_TYP"] == 5) & (per["INJ_SEV"] == 4)].copy()
    acc = read(year, "accident", ACCIDENT_COLS)
    veh = read(year, "vehicle", VEHICLE_COLS)
    pbt = read(year, "pbtype", PBTYPE_COLS).drop_duplicates(["ST_CASE", "PER_NO"])

    # Striking vehicle: STR_VEH if recorded; otherwise the only vehicle in a one-vehicle crash
    single = veh.groupby("ST_CASE")["VEH_NO"].agg(["count", "min"])
    one_veh = single.loc[single["count"] == 1, "min"]
    peds["STRIKE_NO"] = peds["STR_VEH"]
    miss = peds["STRIKE_NO"].isna() | (peds["STRIKE_NO"] <= 0)
    peds.loc[miss, "STRIKE_NO"] = peds.loc[miss, "ST_CASE"].map(one_veh)

    peds = peds.drop(columns=["VEH_NO"])
    peds = peds.merge(acc, on="ST_CASE", how="left")
    peds = peds.merge(veh.rename(columns={"VEH_NO": "STRIKE_NO"}),
                      on=["ST_CASE", "STRIKE_NO"], how="left")
    peds = peds.merge(pbt, on=["ST_CASE", "PER_NO"], how="left")
    peds["YEAR"] = year
    frames.append(peds)
    print(f"{year}: {len(peds):,} pedestrians killed; state found for "
          f"{peds['STATE'].notna().mean():.1%}; striking vehicle found for "
          f"{peds['BODY_TYP'].notna().mean():.1%}")

df = pd.concat(frames, ignore_index=True)
df["WEST"] = df["STATE"].isin(WEST).astype(int)
df.to_parquet(BASE / "fars_peds.parquet", index=False)

# ---------- quick summary ----------
df["DARK"] = df["LGT_COND"].isin([2, 3, 6])
spd = df["VSPD_LIM"].where(df["VSPD_LIM"].between(5, 90))
df["SPD40"] = (spd >= 40).astype(float).where(spd.notna())
bt = df["BODY_TYP"]
df["SUV_PICKUP"] = (bt.isin([14, 15, 16, 19]) | bt.between(30, 39)).astype(float).where(bt.notna())
sr = df["SPEEDREL"]
df["SPEEDING"] = sr.isin([2, 3, 4, 5]).astype(float).where(sr.isin([0, 2, 3, 4, 5]))

summ = df.groupby("YEAR").agg(
    deaths=("ST_CASE", "size"),
    west=("WEST", "sum"),
    dark_pct=("DARK", "mean"),
    speed40_pct=("SPD40", "mean"),
    suv_pickup_pct=("SUV_PICKUP", "mean"),
    speeding_pct=("SPEEDING", "mean"),
)
summ["rest"] = summ["deaths"] - summ["west"]
for c in ["dark_pct", "speed40_pct", "suv_pickup_pct", "speeding_pct"]:
    summ[c] = (summ[c] * 100).round(1)
print("\n", summ[["deaths", "west", "rest", "dark_pct", "speed40_pct",
                  "suv_pickup_pct", "speeding_pct"]].to_string())
print(f"\nSaved {len(df):,} rows to fars_peds.parquet")
