"""AIM: Give confidence intervals for the pricing measures of pricing_metrics.py and for the
  differences between models.

INPUTS
  - results/pricing_metrics/residuals/*.npz, written by pricing_metrics.py --save-resid (not in
    the repository)

OUTPUTS
  - results/pricing_metrics/pricing_bootstrap.csv (values) and pricing_bootstrap_differences.csv
    (differences)

PROCESS
  1. Load the pricing errors of each model for several loading networks.
  2. Draw blocks of 12 months 2,000 times, with the same months for all models.
  3. Recompute EV, XS-R2 and weighted XS-R2 for each draw and average over the loading networks.
  4. Save the intervals for each model and for each pair of models.

PLACE IN THE PAPER
  Pricing rows in the tables of encoders and of differences.

DETAILS
Paired block bootstrap for pricing metrics (EV, XS-R2, weighted XS-R2), test period.

Reads the test-period residuals written by
    python scripts/pricing_metrics.py --save-resid --beta-seed S --only "..."
for several beta-network seeds S. For every bootstrap draw the same resampled months
(circular blocks) are applied to every model, and each statistic is averaged over the
beta seeds, so the intervals reflect sampling uncertainty in months with beta-estimation
noise averaged out. XS-R2 is a ratio of resampled means and its bootstrap distribution
can be biased, so both basic and percentile intervals are reported. Point estimates are the seed-averaged full-sample values; the
seed-to-seed range is reported separately.

Output: results/pricing_metrics/pricing_bootstrap.csv (levels) and
        results/pricing_metrics/pricing_bootstrap_differences.csv (pairwise differences).

The main findings are listed at the end of this file.
"""
import argparse
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "pricing_metrics"


def load_dense(path):
    """Return month x stock matrices of residuals, returns and observation indicators."""
    z = np.load(path, allow_pickle=True)
    m, s = z["month"].astype(int), z["slot"].astype(int)
    ids, col = np.unique(s, return_inverse=True)
    T, N = m.max() + 1, len(ids)
    E = np.zeros((T, N)); R = np.zeros((T, N)); C = np.zeros((T, N))
    E[m, col] = z["eps"]; R[m, col] = z["r"]; C[m, col] = 1.0
    return str(z["model"]), E, R, C


def stats(W, E, R, C):
    """EV, XS, XSw for month-weight rows W (B x T); W = 1 gives the full-sample values."""
    n_t = C.sum(1)
    ev = 1 - (W @ ((E ** 2).sum(1) / n_t)) / (W @ ((R ** 2).sum(1) / n_t))
    Ti = W @ C                                   # B x N weighted observation counts
    keep = Ti > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        me = np.where(keep, (W @ E) / Ti, 0.0)
        mr = np.where(keep, (W @ R) / Ti, 0.0)
    n = keep.sum(1)
    xs = 1 - (me ** 2).sum(1) / n / ((mr ** 2).sum(1) / n)
    xsw = 1 - (Ti * me ** 2).sum(1) / (Ti * mr ** 2).sum(1)
    return np.column_stack([ev, xs, xsw])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--block", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = sorted((OUT / "residuals").glob("*__seed*.npz"))
    by_model = defaultdict(list)
    for f in files:
        name, E, R, C = load_dense(f)
        by_model[name].append((E, R, C))
    models = sorted(by_model)
    T = next(iter(by_model.values()))[0][0].shape[0]
    print("models:", {m: len(v) for m, v in by_model.items()}, "months:", T)

    rng = np.random.default_rng(args.seed)
    nb = int(np.ceil(T / args.block))
    W = np.zeros((args.draws, T))
    for b in range(args.draws):
        starts = rng.integers(0, T, nb)
        idx = ((starts[:, None] + np.arange(args.block)).ravel() % T)[:T]
        W[b] = np.bincount(idx, minlength=T)
    full = np.ones((1, T))

    point, seed_sd, boot = {}, {}, {}
    for m in models:
        pts = np.stack([stats(full, *x)[0] for x in by_model[m]])          # seeds x 3
        point[m], seed_sd[m] = pts.mean(0), pts.std(0, ddof=1) if len(pts) > 1 else np.zeros(3)
        acc = np.zeros((args.draws, 3))
        for x in by_model[m]:
            for lo in range(0, args.draws, 200):
                acc[lo:lo + 200] += stats(W[lo:lo + 200], *x)
        boot[m] = acc / len(by_model[m])

    names = ["EV", "XS_R2", "XS_R2_weighted"]
    rows = []
    for m in models:
        for k, n in enumerate(names):
            q = np.quantile(boot[m][:, k], [0.025, 0.975])
            rows.append(dict(model=m, metric=n, estimate=point[m][k], beta_seed_sd=seed_sd[m][k],
                             basic_lo=2 * point[m][k] - q[1], basic_hi=2 * point[m][k] - q[0],
                             pct_lo=q[0], pct_hi=q[1]))
    pd.DataFrame(rows).to_csv(OUT / "pricing_bootstrap.csv", index=False)

    drows = []
    for a, b in itertools.combinations(models, 2):
        for k, n in enumerate(names):
            d0 = point[a][k] - point[b][k]
            d = boot[a][:, k] - boot[b][:, k]
            q = np.quantile(d, [0.025, 0.975])
            drows.append(dict(model_a=a, model_b=b, metric=n, difference=d0,
                              basic_lo=2 * d0 - q[1], basic_hi=2 * d0 - q[0], pct_lo=q[0], pct_hi=q[1],
                              share_draws_positive=(d > 0).mean()))
    diff = pd.DataFrame(drows)
    diff.to_csv(OUT / "pricing_bootstrap_differences.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(diff.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

# ============================================================================
# FINDINGS AND RESULTS (from the saved results; see the files listed under OUTPUTS)
# ============================================================================
# - EV with 95% intervals: ARIMA 0.085 [0.066, 0.105], LSTM 0.069 [0.053, 0.085], Transformer
#   0.062 [0.047, 0.076]; CPZ 0.077 and FFN 0.112.
# - The advantage of ARIMA in EV is statistically clear: 0.017 [0.012, 0.021] over the LSTM and
#   0.024 [0.016, 0.030] over the Transformer.
# - XS-R2 is small for all encoders (ARIMA 0.041, LSTM and Transformer 0.034), and its
#   differences are not clear.
# - Weighted XS-R2: ARIMA 0.236, LSTM 0.210, Transformer 0.206.
# - The intervals hold the trained networks fixed. They do not include the uncertainty from
#   training again.
