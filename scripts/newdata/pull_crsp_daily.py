"""AIM: Download daily stock data, one file per year.

INPUTS
  - WRDS tables crsp.dsf (to 2024) and crsp.dsf_v2 (2025)
  - First and last year, given on the command line

OUTPUTS
  - raw/crsp_daily/dsf_<year>.parquet

PROCESS
  1. Skip years that were already downloaded.
  2. Read one year at a time, because the full table is very large.
  3. Give the 2025 columns the names of the older file and save.

PLACE IN THE PAPER
  Step 1 of the data rebuild. The daily data are needed for volatility, beta, spread and volume.
  Uses licensed data (CRSP and Compustat through WRDS). The files it creates stay on the local
  computer and are not in this repository.

DETAILS
Pull CRSP daily stock data year by year (legacy file to 2024, CIZ v2 file for 2025).

The main findings are listed at the end of this file.
"""
import os, sys
import pandas as pd
from wrds_conn import engine, RAW

out = f"{RAW}/crsp_daily"; os.makedirs(out, exist_ok=True)
start, end = int(sys.argv[1]), int(sys.argv[2])
with engine().connect() as c:
    for y in range(start, end + 1):
        f = f"{out}/dsf_{y}.parquet"
        if os.path.exists(f):
            continue
        if y <= 2024:
            q = f"""select permno, date, ret, prc, vol, shrout, bidlo, askhi, bid, ask
                    from crsp.dsf where date between '{y}-01-01' and '{y}-12-31'"""
        else:
            q = f"""select permno, dlycaldt as date, dlyret as ret, dlyprc as prc, dlyvol as vol,
                    shrout, dlylow as bidlo, dlyhigh as askhi, dlybid as bid, dlyask as ask
                    from crsp.dsf_v2 where dlycaldt between '{y}-01-01' and '{y}-12-31'"""
        df = pd.read_sql(q, c)
        df.to_parquet(f)
        print(y, df.shape, flush=True)

# ============================================================================
# FINDINGS AND RESULTS (from the saved results; see the files listed under OUTPUTS)
# ============================================================================
# - This script prepares data or files. It has no statistical results of its own.
