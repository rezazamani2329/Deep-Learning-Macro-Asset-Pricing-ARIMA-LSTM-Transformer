"""AIM: Put CPZ's released characteristics into one table with CRSP numbers, for comparison with
  ours.

INPUTS
  - CPZ's stock data
  - raw/cpz_permno_map.parquet

OUTPUTS
  - raw/cpz_panel.parquet

PROCESS
  1. Read the three periods and add the CRSP number of each stock.
  2. Drop stocks without a match and double matches.
  3. Save the table.

PLACE IN THE PAPER
  Step 4 of the data rebuild (check). Uses licensed data (CRSP and Compustat through WRDS). The
  files it creates stay on the local computer and are not in this repository.

DETAILS
Long-format panel of CPZ's released characteristics with recovered PERMNOs (for validation).

The main findings are listed at the end of this file.
"""
import numpy as np, pandas as pd
from wrds_conn import RAW

CPZ = "/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets/char"
mp = pd.read_parquet(f"{RAW}/cpz_permno_map.parquet")
frames = []
for split in ["train", "valid", "test"]:
    z = np.load(f"{CPZ}/Char_{split}.npz")
    d, var = z["data"], [str(v) for v in z["variable"]]
    s = mp[mp.split == split]
    vals = d[s.t.values, s.col.values, :]
    f = pd.DataFrame(vals, columns=var)
    f.insert(0, "permno", s.permno.values); f.insert(0, "date", s.date.values)
    frames.append(f)
p = pd.concat(frames, ignore_index=True).dropna(subset=["permno"])
p["permno"] = p.permno.astype(int)
p = p.drop_duplicates(["date", "permno"], keep=False)
p.to_parquet(f"{RAW}/cpz_panel.parquet")
print(p.shape, p.date.min(), p.date.max())
# are r2_1 and ST_REV the same in CPZ?
print("corr(r2_1, ST_REV) =", round(p[["r2_1", "ST_REV"]].corr().iloc[0, 1], 4))

# ============================================================================
# FINDINGS AND RESULTS (from the saved results; see the files listed under OUTPUTS)
# ============================================================================
# - The table covers the 99.3% of CPZ's stock-months that were matched.
