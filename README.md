# How Should Deep Learning Read the Economy?
### ARIMA, LSTM, and Transformers in Asset Pricing

**Reza Zamani**, Master of Financial Engineering, Haas School of Business, University of California, Berkeley

This repository contains the code, trained models, results and paper for a study of one question: **when a deep-learning model prices stocks, how should it read the state of the economy?** We start from the model of Chen, Pelger and Zhu ([*Deep Learning in Asset Pricing*](https://doi.org/10.1287/mnsc.2023.4695), Management Science, 2024; "CPZ" below), keep everything fixed, and change only the part that reads the macroeconomic data.

**Main finding.** A simple linear summary of the economy (ARIMA) does as well as the original LSTM, and we find no gain from a Transformer. The differences between the three are small compared with the uncertainty around them. On new data for 2017–2025, all three lose most of their Sharpe ratio.

**Read the paper:** [working paper, one PDF](paper/paper1_jfec/ssrn.pdf) · [journal format](paper/paper1_jfec/main.pdf) · [online appendix](paper/paper1_jfec/online_appendix.pdf)

## Contents

1. [Questions and short answers](#1-questions-and-short-answers)
2. [How the model works](#2-how-the-model-works)
3. [Process, step by step](#3-process-step-by-step)
4. [Results](#4-results)
5. [What is robust and what is not](#5-what-is-robust-and-what-is-not)
6. [Explanation of the code](#6-explanation-of-the-code)
7. [How to run it](#7-how-to-run-it)
8. [Data](#8-data)
9. [References](#9-references)

## 1. Questions and short answers

| | Question | Short answer |
|---|---|---|
| Q1 | Can we reproduce the CPZ model? | Yes. Our test Sharpe ratio is 0.76 per month; the published one is 0.75. |
| Q2 | Does a deep encoder of the economy beat a linear one? | We find no evidence of it. ARIMA 0.78, LSTM 0.76, and the difference is not significant. |
| Q3 | Does a Transformer improve on the LSTM? | No. It has the highest Sharpe ratio in training (3.10) and the lowest in the test (0.64). |
| Q4 | Which model explains individual stock returns best? | ARIMA: 8.5% of their variation, against 6.9% (LSTM) and 6.2% (Transformer). |
| Q5 | How certain is the ranking? | Not very. Sampling, random seeds and model specification each matter as much as the choice of encoder. |
| Q6 | Do the models still work after 2016? | Partly. They explain the variation of returns as well as before, but their Sharpe ratios fall to 0.12–0.20. |

## 2. How the model works

A **stochastic discount factor (SDF)** is one portfolio whose returns should explain the average returns of all assets. CPZ learn its weights with two networks that compete:

- the **SDF network** chooses the weight of every stock so that pricing errors are small;
- the **adversary** looks for the situations in which the pricing errors are largest.

Both networks see 46 characteristics of each firm and a short summary of the economy, called the **macroeconomic state**. The state is built from 178 macroeconomic series by an **encoder**. The encoder is the only part that we change.

```mermaid
flowchart LR
    M["178 macro series"] --> E{"Encoder (the only change)"}
    E --> A["ARIMA: principal components and linear forecasts"]
    E --> L["LSTM: recurrent memory (original)"]
    E --> T["Transformer: attention to past months"]
    A --> H["Macroeconomic state"]
    L --> H
    T --> H
    C["46 firm characteristics"] --> S["SDF network: stock weights"]
    C --> D["Adversary: hardest pricing tests"]
    H --> S
    H --> D
    S <--> D
    S --> F["SDF factor return"]
```

| Encoder | How it summarizes the economy | Trained with the model? |
|---|---|---|
| **ARIMA** | Takes principal components of the 178 series and forecasts each one month ahead with a small ARIMA model | No, it is estimated once on 1967–1986 and then fixed |
| **LSTM** | Reads the months in order and keeps a memory | Yes |
| **Transformer** | Looks directly at all past months and learns which ones matter; future months are masked | Yes |

## 3. Process, step by step

| Step | What we do | Where |
|---|---|---|
| 1 | Prepare and explore the CPZ data: 46 characteristics, 178 macro series | notebooks `01`, `02`, `05` |
| 2 | Estimate the benchmarks: linear, elastic net and forecasting network | notebooks `03`, `04` |
| 3 | Build a first GAN replication and compare it with the paper | notebooks `06`, `07` |
| 4 | Train the LSTM and Transformer versions under the authors' full schedule, nine seeds each | notebook `08_full_schedule_comparison` |
| 5 | Train the ARIMA version under the same schedule | `scripts/train_arima_gan.py` |
| 6 | Measure Sharpe ratios, pricing, regimes and uncertainty | `scripts/*_stats.py`, `pricing_*.py`, `time_regime_analysis.py` |
| 7 | Rebuild the data from the original sources and extend them to 2025 | `scripts/newdata/` |
| 8 | Apply the trained models, unchanged, to 2017–2025 | `scripts/frozen_oos_2017_2025.py`, `post2016_analysis.py` |
| 9 | Write the tables, figures and paper from the result files | `scripts/paper1_jfec_*.py`, `paper/paper1_jfec/` |

**Sample**

| Period | Dates | Months | Stock-months | Average stocks per month | Use |
|---|---|---:|---:|---:|---|
| Training | 1967–1986 | 240 | 336,113 | 1,400 | estimate the models |
| Validation | 1987–1991 | 60 | 132,167 | 2,203 | choose the checkpoints |
| Test | 1992–2016 | 300 | 750,275 | 2,501 | compare the models |
| New data | 2017–2025 | 108 | 222,667 | 2,062 | test the trained models again |

Training and checkpoint selection never use the test period. There is one exception to a clean test that we disclose: the final ARIMA specification was adopted after the test results of a first version were known (see [Section 5](#5-what-is-robust-and-what-is-not)).

## 4. Results

All Sharpe ratios are **monthly**. Each model is an average of nine networks trained with different random seeds. Brackets are 95% intervals from a block bootstrap with 12-month blocks.

### 4.1 Reproducing CPZ

Test period, 1992–2016:

| Model | Ours | CPZ published |
|---|---:|---:|
| Fama–French 3 factors | 0.20 | 0.19 |
| Fama–French 5 factors | 0.22 | 0.22 |
| Linear (LS) | 0.41 | 0.42 |
| Elastic net (EN) | 0.41 | 0.50 |
| Forecasting network (FFN) | 0.57 | 0.44 |
| **GAN with LSTM** | **0.76** | **0.75** |

### 4.2 Comparing the three encoders

| | ARIMA | LSTM | Transformer | CPZ released factor |
|---|---:|---:|---:|---:|
| Sharpe, training 1967–86 | 2.03 | 2.93 | 3.10 | 2.68 |
| Sharpe, validation 1987–91 | 1.40 | 1.29 | 1.25 | 1.43 |
| **Sharpe, test 1992–2016** | **0.78** | **0.76** | **0.64** | **0.75** |
| 95% interval, test | [0.56, 0.96] | [0.54, 0.93] | [0.42, 0.82] | [0.45, 0.97] |
| Single networks, test: mean (s.d.) | 0.54 (0.07) | 0.52 (0.10) | 0.44 (0.07) | – |
| Explained variation (EV) | 0.085 | 0.069 | 0.062 | 0.077 |
| Cross-sectional R² | 0.041 | 0.034 | 0.034 | 0.035 |
| Weighted cross-sectional R² | 0.236 | 0.210 | 0.206 | 0.212 |

| Difference, test period | ARIMA − LSTM | ARIMA − Transformer | LSTM − Transformer |
|---|---:|---:|---:|
| Sharpe ratio | 0.02 [−0.12, 0.14] | 0.14 [−0.04, 0.33] | 0.12 [0.01, 0.23] |
| Explained variation | 0.017 [0.012, 0.021] | 0.024 [0.016, 0.030] | 0.007 [0.004, 0.009] |

The more flexible the encoder, the more of its training performance it loses in the test. The LSTM's advantage over the Transformer is significant on its own, but not after adjusting for all pairs compared. The EV intervals leave out the estimation noise of the loading networks, which is of similar size, so the order is better supported than the exact gaps.

![Cumulative returns of the SDF factors, 1992–2016](paper/paper1/figures/cumulative_returns.png)

*Cumulative log returns in the test period. Each factor is scaled to 15% annual volatility.*

### 4.3 What the linear states measure

The ARIMA states can be read, which is not possible with the LSTM and the Transformer. They measure (1) real activity, (2) aggregate profitability, (3) stock-market valuation and credit, and (4) aggregate value ratios.

![The four ARIMA macroeconomic states](paper/paper1_jfec/figures/arima_states.png)

*Grey areas are NBER recessions. The dashed line in the second panel is the first ARIMA specification, whose regular wave was an artifact (see Section 5).*

### 4.4 Over time and across regimes

| Test Sharpe ratio | Months | ARIMA | LSTM | Transformer | CPZ released factor |
|---|---:|---:|---:|---:|---:|
| 1992–2003 | 144 | 1.04 | 1.10 | 0.90 | 1.08 |
| 2004–2016 | 156 | 0.60 | 0.50 | 0.42 | 0.49 |
| Expansions | 274 | 0.78 | 0.80 | 0.70 | 0.84 |
| Recessions | 26 | 0.91 | 0.59 | 0.34 | 0.32 |
| High volatility | 123 | 0.75 | 0.69 | 0.49 | 0.60 |
| Low volatility | 177 | 0.90 | 0.89 | 0.93 | 1.00 |

Every model is weaker after 2003. ARIMA looks better in recessions, but there are only 26 such months, and the result depends on the ARIMA specification.

![Trailing 60-month Sharpe ratio](paper/paper1_jfec/figures/rolling_sharpe.png)

*Sharpe ratio of the previous 60 months.*

### 4.5 New data, 2017–2025

We rebuilt the data from CRSP, Compustat, FRED-MD and Welch–Goyal, and applied the 27 trained networks without changing any parameter.

| Sharpe ratio | ARIMA | LSTM | Transformer | Market |
|---|---:|---:|---:|---:|
| 1992–2016, original data | 0.78 | 0.76 | 0.64 | 0.15 |
| **2017–2025, new data** | **0.12** | **0.14** | **0.20** | **0.23** |
| 2017–2019 | 0.34 | 0.50 | 0.80 | 0.31 |
| 2020–2021 (COVID-19) | −0.25 | −0.36 | −0.11 | 0.34 |
| 2022–2025 | 0.28 | 0.28 | 0.25 | 0.13 |
| *Check:* 1992–2016 on our rebuilt stock data | 0.82 | 0.79 | 0.71 | |

- **The rebuilt stock data do not explain the fall.** On them, the same models do as well in 1992–2016 as on the original data.
- **Explained variation does not fall.** For ARIMA it is 0.081 in 2017–2025 and 0.079 in 1992–2016, measured the same way in both periods.
- **The average returns disappear.** Alphas fall from 0.58–0.75% per month to 0.10–0.14% and are no longer significant.
- **The models can no longer be ranked.** All differences between them are insignificant.

![Cumulative returns of the SDFs and the market, 1992–2025](paper/paper1/figures/post2016_cumulative.png)

*The dotted line marks the start of the new data; the grey area marks the COVID-19 years.*

## 5. What is robust and what is not

We estimated the ARIMA encoder **twice** and report both.

In the first specification, the automatic choice of the ARIMA order picked a redundant model for one state and turned noise into a regular wave. The main specification excludes such models using training data only. We adopted it for this statistical reason and before estimating the new model, but **after** we had seen the test results of the first one.

| Test period | First specification | Main specification |
|---|---:|---:|
| Sharpe ratio | 0.70 [0.46, 0.88] | 0.78 [0.56, 0.96] |
| Sharpe, ARIMA − LSTM | −0.06 [−0.23, 0.07] | 0.02 [−0.12, 0.14] |
| Explained variation | 0.080 | 0.085 |
| EV, ARIMA − LSTM | 0.011 [0.008, 0.013] | 0.017 [0.012, 0.021] |
| Recessions, ARIMA − Transformer | 0.44 [−0.18, 0.87] | 0.57 [0.13, 0.99] |

| Holds under both | Holds only under the main one |
|---|---|
| ARIMA and the LSTM have statistically equal Sharpe ratios | ARIMA has the highest Sharpe ratio |
| ARIMA has the highest explained variation of the three encoders | ARIMA is significantly better than the Transformer in recessions and volatile months |

The conclusion is therefore that a linear encoder is **sufficient**, not that it is superior.

**Limits.** The study covers one model, one country and monthly data. The macroeconomic series are revised data, not the values known at the time. Returns are before trading costs. Only the main ARIMA specification was tested on 2017–2025.

## 6. Explanation of the code

```
src/models/      the models
scripts/         training, evaluation, and tables and figures
scripts/newdata/ rebuild of the data, 1967-2025
notebooks/       replication and earlier experiments, with their outputs
results/         trained networks, factor returns and result tables
paper/           LaTeX sources and PDFs
```

### Models: `src/models/`

| File | What it does |
|---|---|
| [`transformer_gan_paper.py`](src/models/transformer_gan_paper.py) | **The main model.** SDF network, adversary, LSTM and Transformer encoders, the three-stage training loop, and the nine-seed ensemble |
| [`arima_state.py`](src/models/arima_state.py) | **The ARIMA encoder.** Principal components, choice of the ARIMA order, the screen for redundant models, and the one-month-ahead forecasts |
| [`transformer_gan.py`](src/models/transformer_gan.py), [`transformer_gan_full.py`](src/models/transformer_gan_full.py) | Earlier versions, kept for the record |

More about these files: [`src/models/README.md`](src/models/README.md).

### Training and evaluation: `scripts/`

Each script starts with its aim, inputs, outputs and process, and ends with its findings.

| File | What it does | Writes to |
|---|---|---|
| [`train_arima_gan.py`](scripts/train_arima_gan.py) | Trains the ARIMA version with nine seeds. `--spec arima` is the main specification and `--spec arma` the first | `results/arima_macro_state/` |
| [`pricing_metrics.py`](scripts/pricing_metrics.py) | Explained variation, cross-sectional R² and alphas of decile spreads | `results/pricing_metrics/` |
| [`pricing_bootstrap.py`](scripts/pricing_bootstrap.py) | Intervals for the pricing measures | `results/pricing_metrics/` |
| [`encoder_comparison_stats.py`](scripts/encoder_comparison_stats.py) | Sharpe ratios, their differences and intervals, and Fama–French alphas | `results/encoder_comparison/` |
| [`time_regime_analysis.py`](scripts/time_regime_analysis.py) | Subperiods, recessions, volatility regimes and dispersion across seeds | `results/time_regime/` |
| [`arima_state_interpretation.py`](scripts/arima_state_interpretation.py) | Shows which macro series drive each ARIMA state | `results/arima_macro_state/tables/` |
| [`frozen_oos_2017_2025.py`](scripts/frozen_oos_2017_2025.py) | Applies the trained networks to 2017–2025. `CHECK=stocks` runs the check on rebuilt stock data | `results/frozen_oos_2017_2025*/` |
| [`post2016_analysis.py`](scripts/post2016_analysis.py) | Pricing, alphas and regimes in the new period | `results/post2016_analysis/` |
| [`paper1_jfec_tables.py`](scripts/paper1_jfec_tables.py), [`paper1_jfec_figures.py`](scripts/paper1_jfec_figures.py) | Main-text tables and updated figures of the current paper, made from the result files | `paper/paper1_jfec/` |
| [`paper1_figures.py`](scripts/paper1_figures.py), [`paper1_appendix.py`](scripts/paper1_appendix.py), [`paper1_post2016.py`](scripts/paper1_post2016.py) | Remaining figures and appendix tables | `paper/paper1/` |

Four helper scripts (`finish_*_pipeline.py`, `expand_012_results.py`, `export_notebook_figures.py`) only run notebooks or export their outputs.

### New data: `scripts/newdata/`

| Files | What they do |
|---|---|
| `wrds_conn.py`, `pull_*.py` | Connect to WRDS and download CRSP, Compustat and the Fama–French factors. No password is stored in the code |
| `map_cpz_permno.py`, `cpz_panel.py` | Find the CRSP identifier of each stock in the CPZ data by matching returns (99.3% matched) |
| `chars_monthly.py`, `chars_daily.py`, `chars_annual.py` | Build the 46 firm characteristics |
| `validate.py` | Compares each rebuilt characteristic with CPZ's values. 40 of 46 have a rank correlation of at least 0.99; the others are between 0.90 and 0.97 |
| `assemble.py` | Ranks the characteristics and saves the stock panel in CPZ's format |
| `macro_infer.py`, `macro_build.py` | Rebuild the 178 macro series |

### Notebooks

| Notebook | Content |
|---|---|
| `01`, `02`, `05` | Data preparation, exploration and macro inputs |
| `03`, `04` | Linear benchmarks and the forecasting network |
| `06`, `07` | First GAN replication and its comparison with the paper |
| **`08_full_schedule_comparison`** | **The LSTM and Transformer networks used in the paper** |
| `08_reduced_schedule_comparison` | The same comparison with much shorter training |
| `08_transformer_sdf` | First Transformer experiment |
| `09_*`, `11`, `012` | Earlier rolling, summary and bootstrap analyses. The paper uses the scripts above instead |
| `10` | Earlier regime analysis. Its recession and volatility labels are used in the paper |
| [`scripts/`](notebooks/scripts) | Notebook versions of the scripts above, with the code in steps, explanations, and the saved results |

Every notebook starts with its aim, inputs, outputs and process, explains its results as they appear, and ends with "Findings and results". Two saved copies are incomplete: the run in `08_full_schedule_comparison` was interrupted (the results of the completed run are in `results/paper_matched_full_schedule/`), and `09_full_schedule_oos` was never run (use `scripts/time_regime_analysis.py`).

### Results: `results/`

| Folder | Content |
|---|---|
| `paper_matched_full_schedule/` | LSTM and Transformer: 18 trained networks, factors and tables |
| `arima_macro_state/` | ARIMA, main specification: nine trained networks, factors and tables |
| `arima_first_specification/` | ARIMA, first specification: factor returns and summary tables |
| `encoder_comparison/`, `pricing_metrics/`, `time_regime/` | Sections 4.2 to 4.4 |
| `frozen_oos_2017_2025*/`, `post2016_analysis/` | Section 4.5 |
| Other folders | Benchmarks, the reduced schedule and earlier notebook analyses |

### Paper: `paper/`

| Folder | Content |
|---|---|
| `paper1_jfec/` | **Current version.** `main.tex` (journal format), `online_appendix.tex`, and `ssrn.tex` (one PDF). The last two are generated by `build_appendix.py` and `build_ssrn.py` |
| `paper1/` | Earlier draft. It still supplies the references and some figures, but **some of its numbers are out of date; use the current version** |

## 7. How to run it

You need Python 3.11 or later.

```bash
git clone https://github.com/rezazamani2329/Deep-Learning-Macro-Asset-Pricing-ARIMA-LSTM-Transformer.git
cd Deep-Learning-Macro-Asset-Pricing-ARIMA-LSTM-Transformer
pip install -r requirements.txt
```

**1. Get the stock data.** Download the data released by Chen, Pelger and Zhu and place the three files here:

```
datasets/char/Char_train.npz
datasets/char/Char_valid.npz
datasets/char/Char_test.npz
```

**2. Train the models.** To skip this step, use the trained networks in `results/`. The LSTM and Transformer are trained in `notebooks/08_full_schedule_comparison.ipynb`. For ARIMA:

```bash
python scripts/train_arima_gan.py
```

**3. Evaluate.** For the pricing measures, with five loading networks:

```bash
python scripts/pricing_metrics.py --datasets datasets --beta-ensemble 5
```

Sharpe ratios and regimes use the factor returns that are already in `results/`:

```bash
python scripts/time_regime_analysis.py
python scripts/encoder_comparison_stats.py
```

The first one runs in a fresh copy of this repository. The second one also needs the monthly Fama–French five factors, in a file whose location is set by `FF5` at the top of the script.

**4. New data (needs a WRDS account).** Run the files in `scripts/newdata/` in the order of the table above, then `frozen_oos_2017_2025.py` and `post2016_analysis.py`. Download the FRED-MD and Welch–Goyal files yourself first. This step also needs the packages `sqlalchemy` and `psycopg2`.

**Paths to change first.** Some scripts still contain folder paths from the author's computer:

- `scripts/newdata/` (start with `wrds_conn.py` and `assemble.py`), `frozen_oos_2017_2025.py`, `post2016_analysis.py` and `paper1_post2016.py` contain full paths to the data folders.
- `encoder_comparison_stats.py`, `post2016_analysis.py` and the figure and table scripts look for the CPZ data, the Fama–French factors or the NBER recession series in a folder named `deep_learning1` next to this repository.

## 8. Data

| Source | Used for | In this repository? |
|---|---|---|
| Chen, Pelger and Zhu, public release | Stock panel and macro series, 1967–2016 | Stock panel: no. Prepared macro input: yes, in `results/macro/` |
| CRSP and Compustat, through WRDS | Stock panel, 2017–2025 | No, the license does not allow it |
| FRED-MD and Welch–Goyal | Macro series, 2017–2025 | No, both are public |
| Kenneth French's data library, NBER through FRED | Benchmark factors and recessions | No, both are public |

## 9. References

- Chen, L., M. Pelger, and J. Zhu (2024). Deep learning in asset pricing. *Management Science* 70(2), 714–750. [Authors' code](https://github.com/LouisChen1992/Deep_Learning_Asset_Pricing)
- McCracken, M. W., and S. Ng (2016). FRED-MD: A monthly database for macroeconomic research. *Journal of Business & Economic Statistics* 34(4), 574–589.
- Welch, I., and A. Goyal (2008). A comprehensive look at the empirical performance of equity premium prediction. *Review of Financial Studies* 21(4), 1455–1508.

The full list is in the [paper](paper/paper1_jfec/ssrn.pdf).

**To cite this work:** Zamani, R. (2026). *How Should Deep Learning Read the Economy? ARIMA, LSTM, and Transformers in Asset Pricing.* Working paper, University of California, Berkeley.

This is a research project, not investment advice.
