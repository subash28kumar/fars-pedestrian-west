"""
Step 1 of the FARS paper: unzip all FARS national CSV files and show what is inside.

Put this script in your FARS_2016_2024 folder and run:
    python fars_unzip.py

It creates one folder per year (FARS2016NationalCSV, FARS2017NationalCSV, ...),
then prints the files in each year and the row counts of the three main tables.
"""
import zipfile
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
YEARS = range(2016, 2025)
MAIN_TABLES = ["accident", "person", "vehicle"]

for year in YEARS:
    zpath = BASE / f"FARS{year}NationalCSV.zip"
    out = BASE / f"FARS{year}NationalCSV"
    if not zpath.exists():
        print(f"{year}: zip not found ({zpath.name})")
        continue
    if not out.exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(out)
    files = sorted(p for p in out.rglob("*") if p.is_file())
    names = {p.stem.lower(): p for p in files if p.suffix.lower() == ".csv"}
    print(f"\n=== {year}: {len(files)} files ===")
    print("  CSV tables:", ", ".join(sorted(names)))
    for t in MAIN_TABLES:
        if t in names:
            n = sum(1 for _ in open(names[t], encoding="latin-1")) - 1
            print(f"  {t:9s} {n:>8,} rows")
        else:
            print(f"  {t:9s} NOT FOUND")

# Show the columns of the 2024 person table, to plan the pedestrian dataset
p24 = next((BASE / "FARS2024NationalCSV").rglob("[pP][eE][rR][sS][oO][nN].[cC][sS][vV]"), None)
if p24:
    cols = pd.read_csv(p24, nrows=5, encoding="latin-1", low_memory=False).columns.tolist()
    print(f"\n2024 person table has {len(cols)} columns:")
    print(", ".join(cols))
print("\nDone.")
