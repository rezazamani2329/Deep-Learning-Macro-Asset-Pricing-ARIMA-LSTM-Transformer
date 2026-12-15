"""AIM: Download monthly stock data in CRSP's older format, which CPZ used.

INPUTS
  - WRDS tables crsp.msf, crsp.msenames and crsp.msedelist

OUTPUTS
  - raw/crsp_msf_legacy.parquet, crsp_msenames.parquet and crsp_msedelist.parquet

PROCESS
  1. Read monthly data, stock names and delistings.
  2. Save the three tables.

PLACE IN THE PAPER
  Step 1 of the data rebuild. CPZ's returns match this file exactly. Uses licensed data (CRSP
  and Compustat through WRDS). The files it creates stay on the local computer and are not in
  this repository.

DETAILS
Pull the legacy CRSP monthly stock file (SIZ format, ends 2024) with names and delistings.
CPZ's returns match this file exactly, so it is used to recover their stock universe.

The main findings are listed at the end of this file.
"""
import pandas as pd
from wrds_conn import engine, RAW

with engine().connect() as c:
    msf = pd.read_sql("""select permno, permco, date, ret, retx, prc, shrout, vol, cfacpr, cfacshr
                         from crsp.msf where date >= '1960-01-01'""", c)
    names = pd.read_sql("select permno, namedt, nameendt, shrcd, exchcd, siccd from crsp.msenames", c)
    dl = pd.read_sql("select permno, dlstdt, dlret, dlstcd from crsp.msedelist", c)
msf.to_parquet(f"{RAW}/crsp_msf_legacy.parquet")
names.to_parquet(f"{RAW}/crsp_msenames.parquet")
dl.to_parquet(f"{RAW}/crsp_msedelist.parquet")
print(msf.shape, msf.date.min(), msf.date.max(), names.shape, dl.shape)

# ============================================================================
# FINDINGS AND RESULTS (from the saved results; see the files listed under OUTPUTS)
# ============================================================================
# - This script prepares data or files. It has no statistical results of its own.
