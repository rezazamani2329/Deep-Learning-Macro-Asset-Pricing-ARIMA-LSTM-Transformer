"""AIM: Download annual accounting data, the link between CRSP and Compustat, and the daily
  Fama-French factors.

INPUTS
  - WRDS tables comp.funda, crsp.ccmxpf_linktable and ff.factors_daily

OUTPUTS
  - raw/comp_funda.parquet, ccm_link.parquet and ff_factors_daily.parquet

PROCESS
  1. Read the accounting items that the 46 characteristics need.
  2. Read the link table and the daily factors.
  3. Save the three tables.

PLACE IN THE PAPER
  Step 1 of the data rebuild. Uses licensed data (CRSP and Compustat through WRDS). The files it
  creates stay on the local computer and are not in this repository.

DETAILS
Pull Compustat annual fundamentals, the CRSP-Compustat link table and daily FF factors.

The main findings are listed at the end of this file.
"""
import pandas as pd
from wrds_conn import engine, RAW

FIELDS = ("gvkey, datadate, fyear, fyr, at, act, che, lct, dlc, txp, sale, revt, cogs, xsga, xrd, xad, xint, "
          "seq, ceq, pstk, pstkrv, pstkl, txditc, lt, ni, ib, dp, wcapch, capx, txdb, ppegt, invt, "
          "dltt, csho, ajex, ivao, mib, oiadp, gp, dvc, prcc_f, prcc_c")
with engine().connect() as c:
    funda = pd.read_sql(f"""select {FIELDS} from comp.funda
        where indfmt='INDL' and datafmt='STD' and popsrc='D' and consol='C' and datadate >= '1955-01-01'""", c)
    link = pd.read_sql("""select gvkey, lpermno as permno, linktype, linkprim, linkdt, linkenddt
        from crsp.ccmxpf_linktable where linktype in ('LU','LC') and linkprim in ('P','C')""", c)
    ffd = pd.read_sql("select date, mktrf, smb, hml, rf from ff.factors_daily", c)
funda.to_parquet(f"{RAW}/comp_funda.parquet"); link.to_parquet(f"{RAW}/ccm_link.parquet"); ffd.to_parquet(f"{RAW}/ff_factors_daily.parquet")
print(funda.shape, funda.datadate.max(), link.shape, ffd.shape, ffd.date.max())

# ============================================================================
# FINDINGS AND RESULTS (from the saved results; see the files listed under OUTPUTS)
# ============================================================================
# - This script prepares data or files. It has no statistical results of its own.
