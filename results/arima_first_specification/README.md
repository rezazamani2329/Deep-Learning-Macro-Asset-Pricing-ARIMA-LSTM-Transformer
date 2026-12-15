First ARIMA specification: ARIMA(p,0,q), p,q <= 2 by AIC, without the redundancy screen (`--spec arma`).
Restored from commit 14979e3^ so that the paper can report both specifications. The main
specification (`results/arima_macro_state`) adds the screen for nearly cancelling AR and MA roots.
The screen was adopted after the test results of this first run were known.
