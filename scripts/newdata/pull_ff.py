"""AIM: Download the monthly Fama-French factors (market, size, value, momentum and the risk-free
  rate) from WRDS.

INPUTS
  - WRDS table ff.factors_monthly

OUTPUTS
  - raw/ff_factors_monthly.parquet

PROCESS
  1. Open the connection.
  2. Read the whole table and save it.

PLACE IN THE PAPER
  Step 1 of the data rebuild. Uses licensed data (CRSP and Compustat through WRDS). The files it
  creates stay on the local computer and are not in this repository.

The main findings are listed at the end of this file.
"""
import pandas as pd
from wrds_conn import engine, RAW
with engine().connect() as c:
    ff = pd.read_sql("select * from ff.factors_monthly", c)
ff.to_parquet(f"{RAW}/ff_factors_monthly.parquet"); print(ff.columns.tolist(), ff.date.max())

# ============================================================================
# FINDINGS AND RESULTS (from the saved results; see the files listed under OUTPUTS)
# ============================================================================
# - This script prepares data or files. It has no statistical results of its own.
