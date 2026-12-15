"""AIM: Compare our characteristics with CPZ's, stock by stock.

INPUTS
  - raw/cpz_panel.parquet
  - Our file and the names of the characteristics, given on the command line

OUTPUTS
  - A printed table: coverage, average rank correlation, and the correlation in weak months

PROCESS
  1. Join both tables by stock and month.
  2. Rank stocks in each month in both tables.
  3. Compute the correlation of the ranks for each month and average it.

PLACE IN THE PAPER
  Step 4 of the data rebuild (check). Uses licensed data (CRSP and Compustat through WRDS). The
  files it creates stay on the local computer and are not in this repository.

DETAILS
Compare our characteristics with CPZ's released values, stock by stock.
Reports the average monthly cross-sectional Spearman correlation and coverage.

The main findings are listed at the end of this file.
"""
import sys
import numpy as np, pandas as pd
from wrds_conn import RAW


def validate(path, cols, start=19670101, end=20161231):
    p = pd.read_parquet(f"{RAW}/cpz_panel.parquet", columns=["date", "permno"] + cols)
    p = p[p.date.between(start, end)]
    p["ym"] = pd.to_datetime(p.date.astype(str)).dt.to_period("M")
    o = pd.read_parquet(path, columns=["permno", "ym"] + cols)
    y = p.merge(o, on=["permno", "ym"], how="left", suffixes=("_cpz", ""))
    rows = []
    for c in cols:
        cov = y[c].notna().mean()
        z = y[[ "ym", c + "_cpz", c]].dropna()
        z["r1"] = z.groupby("ym")[c + "_cpz"].rank(); z["r2"] = z.groupby("ym")[c].rank()
        rho = z.groupby("ym")[["r1", "r2"]].corr().xs("r1", level=1)["r2"]
        rows.append((c, round(cov, 3), round(rho.mean(), 3), round(rho.quantile(0.05), 3)))
    print(pd.DataFrame(rows, columns=["char", "coverage", "mean_rank_corr", "p5_month"]).to_string(index=False))


if __name__ == "__main__":
    validate(sys.argv[1], sys.argv[2].split(","))

# ============================================================================
# FINDINGS AND RESULTS (from the saved results; see the files listed under OUTPUTS)
# ============================================================================
# - 40 of the 46 characteristics have an average rank correlation of at least 0.99; the other
#   six have 0.90 to 0.97.
# - The rebuilt data are therefore nearly the same as CPZ's, which justifies using them for
#   2017-2025.
