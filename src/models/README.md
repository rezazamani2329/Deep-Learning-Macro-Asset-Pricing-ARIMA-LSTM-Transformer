# The models

**Aim of this folder.** These files contain the networks and the training code. The notebooks and scripts import them.

**Why the explanations are here and not inside the files.** Every saved network is stored with a check sum of the code that trained it. If one character in these files changes, even in a comment, the training code stops with the error "Checkpoint configuration differs" instead of reusing the saved networks. The files are therefore left untouched.

**If you move or copy the repository,** the same error appears when you restart the training, because the full folder path is stored too. Move the saved networks to another folder first if you want to train again. Reading, testing and evaluating the saved networks is not affected.

## Which file is used where

| File | Used by | Role |
|---|---|---|
| [`transformer_gan_paper.py`](transformer_gan_paper.py) | `08_full_schedule_comparison`, `08_reduced_schedule_comparison`, `train_arima_gan.py`, `frozen_oos_2017_2025.py` | **Main model of the paper**, with the LSTM and Transformer encoders |
| [`arima_state.py`](arima_state.py) | `train_arima_gan.py` and the scripts that draw or explain the ARIMA states | **ARIMA encoder** |
| [`transformer_gan.py`](transformer_gan.py) | `08_transformer_sdf` | First, shorter experiment |
| [`transformer_gan_full.py`](transformer_gan_full.py) | Not used for the paper | Earlier version for the full schedule, kept for the record |

## `transformer_gan_paper.py`

**Inputs.** The stock data (returns and 46 characteristics per stock and month) and the 178 standardized macro series.

**Outputs.** Trained networks, stock weights and monthly factor returns.

**Process.**
1. `MacroLSTMEncoder` or `CausalTransformerEncoder` summarizes the macro history in a few numbers per month: 4 for the SDF network and 32 for the adversary. Both use only current and past months.
2. `SDFWeightNetwork` turns the macro state and the 46 characteristics of a stock into its portfolio weight.
3. `ConditionalInstrumentNetwork` is the adversary. It searches for the stocks and times at which the SDF prices worst.
4. `pricing_loss` measures the average squared pricing error of each stock.
5. `train_member` trains one network in three stages: the SDF alone, then the adversary, then the SDF against the adversary. It keeps the checkpoint chosen on the validation period.
6. `raw_scores` and `ensemble_from_raw_scores` average the stock weights of nine networks and scale them so that absolute weights sum to one.
7. `stats` computes the mean, volatility and Sharpe ratio. `fingerprint_files` computes the check sums.

## `arima_state.py`

**Input.** The 178 standardized macro series. **Output.** Fixed macro states with the same size and range as those of the LSTM and the Transformer.

**Process.**
1. `pca_factors` reduces the 178 series to a few principal components. The loadings use 1967–1986 only.
2. `arima_one_step_states` fits an ARIMA(p, 0, q) model to each component on 1967–1986, with p and q up to 2 chosen by AIC. `_redundant` removes models whose AR and MA parts nearly cancel.
3. The state of a month is the forecast of the component for the next month. It uses only data up to that month.
4. `make_gan_factory` puts these states into the GAN in place of the LSTM or Transformer. The encoder has no trained parameters.

## Findings and results

**Monthly Sharpe ratios, nine networks, full training**

| Encoder | Training 1967–1986 | Validation 1987–1991 | Test 1992–2016 |
|---|---|---|---|
| ARIMA | 2.032 | 1.397 | **0.785** |
| LSTM | 2.925 | 1.290 | 0.760 |
| Transformer | 3.102 | 1.255 | 0.644 |

- The more flexible the encoder, the better the training result and the weaker the test result.
- The difference between ARIMA and the LSTM is not statistically significant. A simple linear forecast of the macro data is enough.
- The results are saved in `results/encoder_comparison/`, and `scripts/encoder_comparison_stats.py` explains how they are computed.
