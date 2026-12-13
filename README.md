# Post-Pandemic Pedestrian Deaths on High-Speed Roads in the Western U.S.

Code for the study *"Post-pandemic pedestrian deaths in the Western United States rose most on high-speed roads: a state-level analysis of FARS, 2016–2024"* (manuscript in preparation for the *Journal of Safety Research*).

**Author:** Subash Kumar ([ORCID 0009-0003-6661-3424](https://orcid.org/0009-0003-6661-3424))

## Key findings

- Pedestrian death rates rose **21%** in the West after the pandemic, vs **12%** in other states (2016–2019 vs 2022–2024).
- All of the West's extra rise was on roads with speed limits of **45 mph (72 km/h) or more**, mostly at night (ratio of rate ratios **1.21, 95% CI 1.12–1.31**).
- The gap began in 2021, kept growing through 2024, and held when any one Western state was removed.
- People in the West drove slightly less, so more driving does not explain it. Deaths involving SUVs and pickups rose about equally in all regions.

## Data (public, not included here)

1. **FARS** national CSV files, 2016–2024, from NHTSA: https://www.nhtsa.gov/file-downloads?p=nhtsa/downloads/FARS/ (one `FARS{YEAR}NationalCSV.zip` per year)
2. **State population**, U.S. Census Bureau: `nst-est2019-alldata.csv` (saved as `census_pop_2010_2019.csv`) and `NST-EST2025-ALLDATA.csv` (saved as `census_pop_2020_2024.csv`)
3. **Vehicle-miles traveled**, FHWA table VM-2: https://catalog.data.gov/dataset/vehicle-miles-of-travel-by-functional-system-and-state-1980-2023-vm-2 (saved as `fhwa_vmt.csv`)

Put all files and scripts in one folder and run the scripts from there.

## Requirements

Python 3.10+. Install the packages with `pip install pandas pyarrow numpy statsmodels matplotlib`

## How to run (in order)

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `fars_unzip.py` | Unzips the FARS files and lists their tables |
| 2 | `fars_build.py` | Builds one row per pedestrian killed, linked to crash and striking vehicle |
| 3 | `fars_rates.py` | Death rates per 100,000 people by state and region |
| 4 | `fars_did.py` | West vs rest of U.S. models, overall and by crash type |
| 5 | `fars_robust.py` | Year-by-year estimates, leave-one-state-out, other models |
| 6 | `fars_nb.py` | Negative binomial check with estimated dispersion |
| 7 | `fars_vmt.py` | Same models with vehicle-miles traveled as exposure |
| 8 | `fars_figures.py` | Figures 1–3 (TIFF, PDF, PNG) |

## Use of AI tools

AI-assisted coding tools were used to help write parts of the analysis code and documentation. The author designed the study, ran all analyses and verified all results.

## License

MIT. See `LICENSE`.
