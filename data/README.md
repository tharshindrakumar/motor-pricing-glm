# Data

Raw and processed data are git-ignored. To reproduce the analysis:

1. From the repo root, run `python -m src.download_data`. It downloads two Parquet files from OpenML into `data/raw/fremtpl2/`:
   - `freMTPL2freq.pq`: [OpenML 41214](https://www.openml.org/d/41214), 678,013 policies × 12 columns (policy ID, claim count, exposure in years, and rating factors)
   - `freMTPL2sev.pq`: [OpenML 41215](https://www.openml.org/d/41215), 26,639 individual claims × 2 columns (policy ID, claim amount)
2. Run `notebooks/01_explore.ipynb`, which cleans and joins the two tables and writes `data/processed/policies.parquet`.
3. Run `notebooks/02_model.ipynb`.

## Source and licence

freMTPL2 is French motor third-party liability data from the R package [CASdatasets](https://github.com/dutangc/CASdatasets) (Dutang & Charpentier), which accompanies *Computational Actuarial Science with R* (Charpentier, ed., CRC, 2014). OpenML lists both tables under a CC0 licence; the CASdatasets package itself is GPL (≥ 2). The data is used here for non-commercial education.

Alternative download in R: `install.packages("CASdatasets", repos = "https://dutangc.perso.math.cnrs.fr/RRepository/")`, then `data(freMTPL2freq); data(freMTPL2sev)`.

## Columns

| Column | Meaning |
| --- | --- |
| IDpol | Policy ID (joins the two tables) |
| ClaimNb | Number of claims in the exposure period |
| Exposure | Years the policy was in force (mostly ≤ 1) |
| Area | Area code of the driver's home, A (rural) to F (urban) |
| VehPower | Vehicle power, ordered 4–15 |
| VehAge | Vehicle age in years |
| DrivAge | Driver age in years (18+ in France) |
| BonusMalus | Bonus-malus level: below 100 is a bonus, above 100 a malus |
| VehBrand | Vehicle brand (anonymised B1–B14) |
| VehGas | Diesel or Regular |
| Density | Inhabitants per km² in the driver's city |
| Region | French region (pre-2016 classification) |
| ClaimAmount | Cost of one claim (severity table) |
