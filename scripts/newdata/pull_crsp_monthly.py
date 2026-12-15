"""AIM: Download monthly stock data for 1960-2025 from CRSP in the new file format.

INPUTS
  - WRDS table crsp.msf_v2

OUTPUTS
  - raw/crsp_msf_v2.parquet

PROCESS
  1. Select returns, prices, shares, volume and stock type.
  2. Save the table.

PLACE IN THE PAPER
  Step 1 of the data rebuild. This file is used for 2025, which the older file does not cover,
  and for split-adjusted prices. Uses licensed data (CRSP and Compustat through WRDS). The files
  it creates stay on the local computer and are not in this repository.

DETAILS
Pull CRSP monthly stock file (CIZ format) 1960-2025 to a local parquet file.

The main findings are listed at the end of this file.
"""
import pandas as pd
from wrds_conn import engine, RAW

q = """
select m.permno, m.permco, m.mthcaldt as date, m.mthret as ret, m.mthretx as retx,
       m.mthprc as prc, m.shrout, m.mthvol as vol, m.mthcap as mcap,
       m.primaryexch as exch, m.sharetype, m.securitytype, m.securitysubtype,
       m.usincflg, m.issuertype, m.tradingstatusflg as tstat, m.siccd,
       m.mthdelflg as delflg, m.mthcumfacpr as cfacpr
from crsp.msf_v2 m
where m.mthcaldt between '1960-01-01' and '2025-12-31'
"""
with engine().connect() as c:
    df = pd.read_sql(q, c)
df.to_parquet(f"{RAW}/crsp_msf_v2.parquet")
print(df.shape, df.date.min(), df.date.max())

# ============================================================================
# FINDINGS AND RESULTS (from the saved results; see the files listed under OUTPUTS)
# ============================================================================
# - This script prepares data or files. It has no statistical results of its own.
