"""AIM: Write the main-text tables of the paper, and one table of its online appendix, from the
  result files.

INPUTS
  - CSV files in results/
  - The stock files, for the table of sample sizes (outside the repository)

OUTPUTS
  - paper/paper1_jfec/tables/*.tex

PROCESS
  1. Read the result files.
  2. Format the numbers and intervals in the same way everywhere.
  3. Write one LaTeX file per table: replication, encoders, differences, the two ARIMA
     specifications, spreads, regimes, new period, alphas, and sample sizes.

PLACE IN THE PAPER
  All main-text tables. Every number is read from the result files; none is typed by hand except
  the values published by CPZ.

DETAILS
Main-text tables of the Journal of Financial Econometrics version of paper 1.
Every number is read from the result files; nothing is typed by hand except the values published by CPZ.
Writes paper/paper1_jfec/tables/*.tex

The main findings are listed at the end of this file.
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"
TAB = ROOT / "paper/paper1_jfec/tables"; TAB.mkdir(parents=True, exist_ok=True)
DATA = ROOT.parent / "deep_learning1" / "project "
ENC = ["ARIMA", "LSTM", "Transformer"]; M4 = ENC + ["CPZ published"]
PN = {"ARIMA": "GAN-ARIMA (full)", "LSTM": "GAN-LSTM (full)", "Transformer": "GAN-Transformer (full)", "CPZ published": "GAN (official)"}
PAIRS = [("ARIMA", "LSTM"), ("ARIMA", "Transformer"), ("LSTM", "Transformer")]

def f(x, d=2):
    s = f"{x:.{d}f}"
    if float(s) == 0: s = s.lstrip("-")
    return s.replace("-", "$-$")
ci = lambda lo, hi, d=2: f"[{f(lo, d)}, {f(hi, d)}]"
rd = lambda p: pd.read_csv(RES / p)
amp = lambda lab, v: lab + " & " + " & ".join(v) + r"\\"

def table(name, caption, spec, body, note, size=r"\small", width="0.95", pos="p"):
    (TAB / f"{name}.tex").write_text("\n".join(
        [rf"\begin{{table}}[{pos}]" + r"\centering\singlespacing" + size + r"\setlength{\tabcolsep}{4pt}", rf"\caption{{{caption}}}\label{{tab:{name}}}",
         rf"\begin{{tabular}}{{{spec}}}\toprule", *body, r"\bottomrule\end{tabular}",
         rf"\par\smallskip\parbox{{{width}\linewidth}}{{\footnotesize \textit{{Notes:}} {note}}}", r"\end{table}"]) + "\n")

# 1. replication
paper = {"FF-3": (.27, -.09, .19), "FF-5": (.48, .40, .22), "LS": (1.80, .58, .42), "EN": (1.37, 1.15, .50), "FFN": (.45, .42, .44), "GAN (LSTM)": (2.68, 1.43, .75)}
ff = rd("tables/final_fama_french_tangency_performance.csv").pivot(index="model", columns="split", values="monthly_sharpe")
rep = rd("tables/final_paper_comparison.csv").pivot(index="model", columns="split", values="replication_sharpe")
ss = rd("encoder_comparison/split_sharpe.csv").set_index("Unnamed: 0")
body = [r" & \multicolumn{2}{c}{Train 1967--86} & \multicolumn{2}{c}{Validation 1987--91} & \multicolumn{2}{c}{Test 1992--2016}\\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Model & Ours & CPZ & Ours & CPZ & Ours & CPZ\\\midrule"]
for m, p in paper.items():
    src = ff.loc[m] if m in ff.index else ss.loc["LSTM"] if m.startswith("GAN") else rep.loc[m]
    body.append(amp(m, [v for i, s in enumerate(["train", "validation", "test"]) for v in (f(src[s]), f(p[i]))]))
table("sharpe", "Monthly Sharpe ratios of SDF factors: reproduction and CPZ", "lcccccc", body,
      "FF-3 and FF-5 are Fama--French tangency portfolios, LS and EN the least-squares and elastic-net SDFs, FFN the return-forecasting network, and GAN the nine-seed ensemble with the LSTM encoder and the authors' full training schedule. ``CPZ'' columns are the published values.")

# 2. encoders
iv = rd("encoder_comparison/sharpe_intervals.csv"); iv12 = iv[iv.block == 12].set_index("model")
sd = rd("time_regime/seed_dispersion.csv").set_index("architecture")
pb = rd("pricing_metrics/pricing_bootstrap.csv").set_index(["model", "metric"])
fa = rd("encoder_comparison/ff5_alphas.csv").set_index("model")
df = rd("encoder_comparison/sharpe_differences.csv"); d12 = df[df.block == 12].set_index(["model_a", "model_b"])
body = [r" & ARIMA & LSTM & Transformer & CPZ released\\\midrule", r"\multicolumn{5}{l}{\emph{Panel A: Monthly Sharpe ratio}}\\"]
for s, l in [("train", "Train 1967--86"), ("validation", "Validation 1987--91"), ("test", "Test 1992--2016")]:
    body.append(amp(l, [f(ss.loc[m, s]) for m in M4]))
body += [amp(r"\quad 95\% interval", [ci(iv12.loc[m, "lo"], iv12.loc[m, "hi"]) for m in M4]),
         amp("Single seeds, test: mean (s.d.)", [f"{f(sd.loc[m,'mean'])} ({f(sd.loc[m,'std'])})" for m in ENC] + ["--"]),
         r"\multicolumn{5}{l}{\emph{Panel B: Pricing of individual stocks, test}}\\"]
for k, l in [("EV", "EV"), ("XS_R2", "XS-$R^2$"), ("XS_R2_weighted", "Weighted XS-$R^2$")]:
    body.append(amp(l, [f(pb.loc[(PN[m], k), "estimate"], 3) for m in M4]))
body += [r"\multicolumn{5}{l}{\emph{Panel C: Relation to other factors, test}}\\",
         amp("FF5 alpha $t$-statistic", [f(fa.loc[m, "alpha_t_nw"], 1) for m in M4]), amp("FF5 $R^2$", [f(fa.loc[m, "r2"]) for m in M4]),
         amp("Correlation with CPZ released", [f(d12.loc[(m, "CPZ published"), "corr"]) for m in ENC] + ["1.00"])]
table("encoders", "Encoders of the macroeconomic state inside the GAN SDF", "lcccc", body,
      "Nine-seed ensembles under the authors' full training schedule; the encoders differ only in how the macroeconomic states are built. The ARIMA column uses the main specification; Table~\\ref{tab:spec} reports both ARIMA specifications. Intervals are basic 95\\% circular block-bootstrap intervals with 12-month blocks. Pricing statistics average two independent five-network loading ensembles. FF5 statistics use Newey--West standard errors with six lags.")

# 3. differences
pd_ = rd("pricing_metrics/pricing_bootstrap_differences.csv").set_index(["model_a", "model_b", "metric"])
g = lambda b, p, c: df[(df.block == b) & (df.model_a == p[0]) & (df.model_b == p[1])].iloc[0][c]
body = [r" & ARIMA $-$ LSTM & ARIMA $-$ Transf. & LSTM $-$ Transf.\\\midrule", amp("Sharpe ratio", [f(g(12, p, "difference")) for p in PAIRS]),
        amp(r"\quad pointwise, 12-month blocks", [ci(g(12, p, "lo"), g(12, p, "hi")) for p in PAIRS]),
        amp(r"\quad simultaneous, 12-month blocks", [ci(g(12, p, "simul_lo"), g(12, p, "simul_hi")) for p in PAIRS]),
        amp(r"\quad pointwise, 6-month blocks", [ci(g(6, p, "lo"), g(6, p, "hi")) for p in PAIRS]),
        amp(r"\quad pointwise, 24-month blocks", [ci(g(24, p, "lo"), g(24, p, "hi")) for p in PAIRS])]
for k, l in [("EV", "EV"), ("XS_R2_weighted", "Weighted XS-$R^2$")]:
    q = [pd_.loc[(PN[a], PN[b], k)] for a, b in PAIRS]
    body += [amp(l, [f(x.difference, 3) for x in q]), amp(r"\quad pointwise", [ci(x.basic_lo, x.basic_hi, 3) for x in q])]
body.append(amp("Correlation of factors", [f(g(12, p, "corr")) for p in PAIRS]))
table("diffs", "Paired differences between encoders, test period 1992--2016", "lccc", body,
      "Basic 95\\% intervals from a paired circular block bootstrap with 12-month blocks unless noted. Simultaneous intervals cover all six pairwise Sharpe-ratio differences among the three encoders and the CPZ released factor. Pricing intervals hold the estimated loadings fixed and resample months, so they exclude estimation noise in the loading network.")

# 4. two ARIMA specifications
def spec(base):
    r = (lambda p: pd.read_csv(RES / "arima_first_specification" / (Path(p).name))) if base else rd
    s = r("encoder_comparison/split_sharpe.csv").set_index("Unnamed: 0").loc["ARIMA"]
    i = r("encoder_comparison/sharpe_intervals.csv"); i = i[i.block == 12].set_index("model").loc["ARIMA"]
    d = r("encoder_comparison/sharpe_differences.csv"); d = d[d.block == 12].set_index(["model_a", "model_b"])
    b = r("pricing_metrics/pricing_bootstrap.csv").set_index(["model", "metric"])["estimate"]
    e = r("pricing_metrics/pricing_bootstrap_differences.csv").set_index(["model_a", "model_b", "metric"])
    a = r("pricing_metrics/decile_alphas.csv"); a = a[(a.model == PN["ARIMA"]) & (a.characteristic == "r12_2") & (a.split == "test")].iloc[0]
    t = r("time_regime/subperiod_sharpe.csv").set_index("model").loc["ARIMA"]
    q = r("time_regime/regime_sharpe.csv").set_index(["regime", "model"])["sharpe"]
    z = r("time_regime/regime_differences.csv").set_index(["regime", "model_a", "model_b"])
    v = r("time_regime/seed_dispersion.csv").set_index("architecture").loc["ARIMA"]
    dd = lambda x, k=2: f"{f(x.difference, k)} {ci(x.basic_lo if 'basic_lo' in x else x.lo, x.basic_hi if 'basic_hi' in x else x.hi, k)}"
    return [f(s.train), f(s.validation), f"{f(s.test)} {ci(i.lo, i.hi)}", f"{f(v['mean'])} ({f(v['std'])})",
            dd(d.loc[("ARIMA", "LSTM")]), dd(d.loc[("ARIMA", "Transformer")]),
            f(b[(PN["ARIMA"], "EV")], 3), f(b[(PN["ARIMA"], "XS_R2_weighted")], 3), dd(e.loc[(PN["ARIMA"], PN["LSTM"], "EV")], 3), dd(e.loc[(PN["ARIMA"], PN["Transformer"], "EV")], 3),
            f"{f(a.alpha*100)} ({f(a.alpha_t, 1)})", f(t.sharpe_2004_2016), f"{f(t['drop'])} {ci(t.drop_lo, t.drop_hi)}",
            f(q[("Recession", "ARIMA")]), dd(z.loc[("Recession", "ARIMA", "Transformer")]), f(q[("High volatility", "ARIMA")]), dd(z.loc[("High volatility", "ARIMA", "Transformer")])]
labs = ["Sharpe ratio, train", "Sharpe ratio, validation", r"Sharpe ratio, test [95\%]", "Single seeds, test: mean (s.d.)", r"Test Sharpe, ARIMA $-$ LSTM", r"Test Sharpe, ARIMA $-$ Transformer",
        "EV", "Weighted XS-$R^2$", r"EV, ARIMA $-$ LSTM", r"EV, ARIMA $-$ Transformer", r"Momentum spread alpha, \% ($t$)", "Sharpe ratio, 2004--2016", r"Decline after 2003 [95\%]",
        "Sharpe ratio, recessions", r"Recessions, ARIMA $-$ Transformer", "Sharpe ratio, high volatility", r"High volatility, ARIMA $-$ Transformer"]
A, B = spec(True), spec(False)
table("spec", "Two specifications of the ARIMA encoder, test period 1992--2016", "lcc",
      [r" & First specification & Main specification\\", r" & (AIC only) & (AIC, redundancy screen)\\\midrule"] + [amp(l, [a, b]) for l, a, b in zip(labs, A, B)],
      "Both specifications select ARIMA$(p,0,q)$ orders with $p,q\\le2$ by AIC on 1967--1986. The main specification also excludes fits in which an autoregressive and a moving-average root nearly coincide, which changes one of the four SDF states and ten of the 32 adversary states. Each column is a separate nine-seed ensemble. Brackets are basic 95\\% block-bootstrap intervals with 12-month blocks.")

# 5. spreads
da = rd("pricing_metrics/decile_alphas.csv"); da = da[da.split == "test"].set_index(["model", "characteristic"])
body = [r"Spread (top $-$ bottom decile) & ARIMA & LSTM & Transformer & CPZ released\\\midrule"]
for k, l in [("st_rev", "Short-term reversal"), ("r12_2", "Momentum"), ("lme", "Size"), ("beme", "Book-to-market"), ("suv", "SUV")]:
    body.append(amp(l, [f"{f(da.loc[(PN[m], k), 'alpha']*100)} ({f(da.loc[(PN[m], k), 'alpha_t'], 1)})" for m in M4]))
table("spreads", "Alphas of characteristic decile spreads against each SDF factor, 1992--2016", "lcccc", body,
      "Intercepts in percent per month from time-series regressions of equal-weighted decile spreads on each SDF factor; $t$-statistics in parentheses. SUV is standardized unexplained volume.")

# 6. regimes
sp = rd("time_regime/subperiod_sharpe.csv").set_index("model"); rg = rd("time_regime/regime_sharpe.csv").set_index(["regime", "model"]); rz = rd("time_regime/regime_differences.csv").set_index(["regime", "model_a", "model_b"])
REG = [("Expansion", "NBER expansion"), ("Recession", "NBER recession"), ("High volatility", "High volatility"), ("Low volatility", "Low volatility")]
body = [r"\multicolumn{6}{l}{\emph{Panel A: Monthly Sharpe ratio}}\\", r" & Months & ARIMA & LSTM & Transformer & CPZ released\\\midrule",
        amp("1992--2003", ["144"] + [f(sp.loc[m, "sharpe_1992_2003"]) for m in M4]), amp("2004--2016", ["156"] + [f(sp.loc[m, "sharpe_2004_2016"]) for m in M4]),
        amp(r"\quad Decline", [""] + [f(sp.loc[m, "drop"]) for m in M4]), amp(r"\quad 95\% interval", [""] + [ci(sp.loc[m, "drop_lo"], sp.loc[m, "drop_hi"]) for m in M4])]
body += [amp(l, [str(int(rg.loc[(k, "ARIMA"), "months"]))] + [f(rg.loc[(k, m), "sharpe"]) for m in M4]) for k, l in REG]
body += [r"\midrule\multicolumn{6}{l}{\emph{Panel B: Differences between encoders (95\% interval)}}\\", r" & Months & ARIMA $-$ LSTM & ARIMA $-$ Transf. & LSTM $-$ Transf. & \\\midrule"]
for k, l in REG:
    body.append(amp(l, [str(int(rg.loc[(k, "ARIMA"), "months"]))] + [f"{f(rz.loc[(k, a, b), 'difference'])} {ci(rz.loc[(k, a, b), 'basic_lo'], rz.loc[(k, a, b), 'basic_hi'])}" for a, b in PAIRS] + [""]))
table("regimes", "Sharpe ratios by subperiod and regime, 1992--2016", "lccccc", body,
      "Basic circular block-bootstrap intervals with 12-month blocks, pointwise and not adjusted for the number of comparisons; for the decline, the two subperiods are resampled independently. Volatility regimes use lagged 12-month market volatility with a threshold equal to the training-period median.", size=r"\footnotesize", width="0.98")

# 7, 8. post-sample
S = rd("frozen_oos_2017_2025/tables/ensemble_sharpe.csv").set_index("period"); F = pd.read_csv(RES / "frozen_oos_2017_2025/factors/ensemble_factors.csv", parse_dates=["date"]).set_index("date")
sr = lambda x: x.mean() / x.std(ddof=0)
ms = rd("frozen_oos_2017_2025/tables/member_summary.csv"); ms = ms[ms.split == "post"].set_index("model")
I = rd("frozen_oos_2017_2025/tables/post_intervals.csv").set_index("pair"); ck = rd("frozen_oos_2017_2025_check_stocks/tables/ensemble_sharpe.csv").set_index("period")
pr = rd("post2016_analysis/regimes.csv").set_index(["period", "regime"])
body = [r" & ARIMA & LSTM & Transformer & Market\\\midrule", r"\multicolumn{5}{l}{\emph{Panel A: Monthly Sharpe ratio of the nine-seed ensemble}}\\"]
for k, l, a, b in [("1992-2016 (test)", "1992--2016, released data", "1992", "2016"), ("2017-2025 (new)", "2017--2025, new data", "2017", "2025"), ("2017-2019", r"\quad 2017--2019", "2017", "2019"), ("2020-2021", r"\quad 2020--2021 (COVID-19)", "2020", "2021"), ("2022-2025", r"\quad 2022--2025", "2022", "2025")]:
    body.append(amp(l, [f(sr(F.loc[a:b, m])) for m in ENC] + [f(S.loc[k, "Market"])]))
x = pr.loc[("2017-2025", "Excluding 2020-2021")]; body.append(amp(r"\quad Without 2020--2021", [f(x[m]) for m in ENC + ["Market"]]))
for k in ("High volatility", "Low volatility"):
    x = pr.loc[("2017-2025", k)]; body.append(amp(rf"\quad {k} ({int(x.months)} months)", [f(x[m]) for m in ENC + ["Market"]]))
body += [amp("2017--2025, seed mean (s.d.)", [f"{f(ms.loc[m,'mean'])} ({f(ms.loc[m,'std'])})" for m in ENC] + [""]),
         amp("1992--2016, rebuilt stock data", [f(ck.loc["1992-2016 (test)", m]) for m in ENC] + [""]),
         r"\midrule\multicolumn{5}{l}{\emph{Panel B: 2017--2025, 95\% block-bootstrap intervals}}\\",
         amp("Sharpe ratio", [ci(I.loc[m + " Sharpe", "lo"], I.loc[m + " Sharpe", "hi"]) for m in ENC] + [""]),
         r"\midrule & ARIMA $-$ LSTM & ARIMA $-$ Transf. & LSTM $-$ Transf. & \\",
         amp("Sharpe difference", [f(I.loc[f"{a} - {b}", "diff"]) for a, b in PAIRS] + [""]), amp(r"\quad interval", [ci(I.loc[f"{a} - {b}", "lo"], I.loc[f"{a} - {b}", "hi"]) for a, b in PAIRS] + [""])]
table("post", "Performance of the frozen SDFs after the original sample, 2017--2025", "lcccc", body,
      "Nine-seed ensembles estimated on 1967--1991 and applied without re-estimation. The 2017--2025 rows use our rebuild of the CPZ data from CRSP, Compustat, FRED-MD and \\citet{welch2008comprehensive}. The row ``rebuilt stock data'' evaluates the same networks over 1992--2016 on the rebuilt stock panel. Market is the Fama--French market excess return. Intervals are basic, with 12-month blocks and 10,000 draws.", size=r"\footnotesize")

fr = rd("post2016_analysis/factor_regressions.csv").set_index(["model", "period"]); pp = rd("post2016_analysis/pricing.csv").set_index(["model", "period"])
PER = [("1992-2016", "1992--2016"), ("2017-2025", "2017--2025"), ("2017-2019", r"\quad 2017--2019"), ("2020-2021", r"\quad 2020--2021 (COVID-19)"), ("2022-2025", r"\quad 2022--2025")]
body = [r" & ARIMA & LSTM & Transformer\\\midrule", r"\multicolumn{4}{l}{\emph{Panel A: Alpha on the Fama--French five factors and momentum, \% per month ($t$)}}\\"]
body += [amp(l, [f"{f(fr.loc[(m, p), 'alpha'])} ({f(fr.loc[(m, p), 'alpha_t'], 1)})" for m in ENC]) for p, l in PER]
body.append(r"\midrule\multicolumn{4}{l}{\emph{Panel B: Pricing of individual stocks}}\\")
for k, l in [("EV", "EV"), ("XS_R2_weighted", "Weighted XS-$R^2$")]:
    body += [amp(f"{l}, {pl}", [f(pp.loc[(m, p), k], 3) for m in ENC]) for p, pl in PER[:2]]
table("postalpha", "Alphas and pricing before and after 2016", "lccc", body,
      "Alphas are intercepts of regressions of the SDF factor return, at unit gross exposure, on the Fama--French five factors and momentum, with Newey--West $t$-statistics (six lags). EV and cross-sectional $R^2$ use one ensemble of five loading networks trained on 1967--1986 and early-stopped on 1987--1991, applied unchanged to both periods; the 1992--2016 values therefore differ from Table~\\ref{tab:encoders}, which averages two such ensembles.")

# online appendix: sample sizes (float32 mask, as in scripts/pricing_metrics.py)
rows, tot = [], [0, 0]
for p, l, per, path in [("train", "Training", "1967--1986", "datasets/char/Char_train.npz"), ("valid", "Validation", "1987--1991", "datasets/char/Char_valid.npz"), ("test", "Test", "1992--2016", "datasets/char/Char_test.npz"), ("new", "New data", "2017--2025", "datasets_new/Char_new_2017_2025.npz")]:
    with np.load(DATA / path, allow_pickle=True) as z: n = (z["data"][:, :, 0].astype(np.float32) != np.float32(-99.99)).sum(1)
    rows.append(amp(l, [per, str(len(n)), f"{n.sum():,}", f"{n.min():,}", f"{n.max():,}", f"{n.mean():,.0f}"])); print(p, len(n), n.sum(), n.min(), n.max(), n.mean())
table("app_sample", "Sample sizes", "llrrrrr", [r"Period & Dates & Months & Stock-months & Min.\ stocks & Max.\ stocks & Mean stocks\\\midrule"] + rows,
      "Stocks enter a month only if the return and all 46 characteristics are available. The first three rows are the data released by CPZ; the last row is our rebuild. The macroeconomic data contain 178 series in every month.", pos="!htbp")

# ============================================================================
# FINDINGS AND RESULTS (from the saved results; see the files listed under OUTPUTS)
# ============================================================================
# - This script computes no new result; it copies saved results into tables.
# - The table of specifications compares the first ARIMA version (AIC only) with the main
#   version (AIC without redundant terms). The main conclusions are the same for both.
# - Run it again after any change in results/ so that the paper and the results agree.
