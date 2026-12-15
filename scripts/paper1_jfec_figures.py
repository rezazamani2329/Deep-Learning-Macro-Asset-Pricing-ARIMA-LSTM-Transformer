"""AIM: Draw the figures of the paper that show the main ARIMA specification.

INPUTS
  - results/macro/macro_lstm_input.parquet
  - results/arima_macro_state/models/arima_seed_42.pt
  - results/time_regime/rolling_sharpe.csv
  - NBER recession series (outside the repository)

OUTPUTS
  - paper/paper1_jfec/figures/arima_states.png, rolling_sharpe.png and app_scree.png

PROCESS
  1. Build the four ARIMA states for both specifications.
  2. Check that they equal the states stored in the trained network.
  3. Draw the states with recessions in gray.
  4. Draw the rolling Sharpe ratios.
  5. Draw the share of macro variation explained by each principal component.

PLACE IN THE PAPER
  Figure of the ARIMA states and figure of the rolling Sharpe ratios; one figure of the online
  appendix.

DETAILS
Figures of the Journal of Financial Econometrics version that differ from the working paper.
arima_states.png uses the main ARIMA specification (spec='arima') and shows the first one for state 2.

The main findings are listed at the end of this file.
"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src/models"))
from arima_state import build_arima_states, pca_factors
OUT = ROOT / "paper/paper1_jfec/figures"; OUT.mkdir(parents=True, exist_ok=True)
C = {"ARIMA": "#1b9e77", "LSTM": "#d95f02", "Transformer": "#7570b3", "CPZ published": "#666666"}
m = pd.read_parquet(ROOT / "results/macro/macro_lstm_input.parquet"); X = m[[c for c in m.columns if c != "date"]].to_numpy(float)
d = pd.date_range("1967-01-01", periods=len(X), freq="MS")
new, o = build_arima_states(X, 4, spec="arima"); old, oo = build_arima_states(X, 4, spec="arma"); print(o, oo)
# the stored checkpoint must contain exactly these states
import torch
ck = torch.load(ROOT / "results/arima_macro_state/models/arima_seed_42.pt", map_location="cpu", weights_only=False)
def find(x):
    if torch.is_tensor(x): return
    for k, v in x.items():
        if isinstance(v, dict): yield from find(v)
        elif str(k).endswith("sdf_macro_encoder.states"): yield v
s = next(find(ck), None); print("max diff to trained states:", None if s is None else float(np.abs(s.squeeze(0).numpy() - new).max()))
print("other states equal across specifications:", [bool(np.allclose(new[:, j], old[:, j])) for j in range(4)])
rec = pd.read_csv(ROOT / "results/regime_analysis/tables/monthly_regime_labels.csv", nrows=1).columns.tolist()
u = pd.read_csv(ROOT.parent / "deep_learning1" / "data_for_paper/6_external/usrec_fred.csv"); u.columns = ["date", "r"]; u = u.assign(date=pd.to_datetime(u.date)).set_index("date").r.reindex(d).fillna(0)
fig, ax = plt.subplots(4, 1, figsize=(8, 7), sharex=True)
for j, (a, n) in enumerate(zip(ax, ["1: Real activity", "2: Aggregate\nprofitability", "3: Valuation\nand credit", "4: Aggregate\nvalue ratios"])):
    if j == 1: a.plot(d, old[:, j], color="0.55", lw=0.9, ls="--", label="first specification")
    a.plot(d, new[:, j], color=C["ARIMA"], lw=0.9, label="main specification"); a.set_ylabel(n, fontsize=8); a.set_ylim(-1.08, 1.08)
    a.fill_between(d, -1.08, 1.08, where=u > 0, color="0.88", lw=0, zorder=0, step="mid")
    for t in ("1987-01-01", "1992-01-01"): a.axvline(pd.Timestamp(t), color="k", lw=0.7, ls=":")
    a.spines[["top", "right"]].set_visible(False)
ax[1].legend(frameon=False, fontsize=7, ncol=2, loc="lower right", bbox_to_anchor=(1, .98))
fig.tight_layout(); fig.savefig(OUT / "arima_states.png", dpi=200); plt.close(fig)

r = pd.read_csv(ROOT / "results/time_regime/rolling_sharpe.csv", parse_dates=["date"]).set_index("date")
fig, a = plt.subplots(figsize=(8, 3.4))
for k in C: a.plot(r.index, r[k], color=C[k], lw=1.3, ls="--" if k.startswith("CPZ") else "-", label=k.replace("published", "released"))
a.axhline(0, color="k", lw=.5); a.set_ylabel("Trailing 60-month\nmonthly Sharpe ratio"); a.legend(frameon=False, ncol=4, fontsize=8); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "rolling_sharpe.png", dpi=200); plt.close(fig)

z = X[:240] - X[:240].mean(0); v = np.linalg.svd(z, compute_uv=False) ** 2; v = v / v.sum(); k = np.arange(1, 33); print("cum 4, 32:", v[:4].sum(), v[:32].sum())
fig, a = plt.subplots(figsize=(7, 3.4)); a.bar(k, v[:32], color=C["ARIMA"]); a.plot(k, v[:32].cumsum(), color="0.25"); a.axvline(4.5, color="k", lw=.7, ls=":")
a.set_xlabel("Principal component"); a.set_ylabel("Share of variance"); a.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(OUT / "app_scree.png", dpi=200)

# ============================================================================
# FINDINGS AND RESULTS (from the saved results; see the files listed under OUTPUTS)
# ============================================================================
# - The two ARIMA specifications differ only in state 2; the other three states are the same.
# - State 1 (real activity) moves with recessions.
# - The first four components explain about a third of the variation of the 178 macro series.
