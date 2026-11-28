# HUE forecasting project

A data-first project for comparing next-hour electricity forecasts using the previous 24 hours. The uploaded raw files are preserved unchanged. The included prepared data was generated and checked from those files.

## Folder layout

- `data/` — all 33 original files from the uploaded archive. Treat as read-only.
- `01_prepare_data.ipynb` — builds the shared prepared data, cleaning summary and provenance manifest.
- `prepared/` — prepared residential data, separate weather data, summary and checksums. Already generated for convenience.
- `02_experiment.ipynb` — compares previous-hour persistence, an LSTM and a Transformer on the same load-only targets.
- `load_only_results/` — created when the full experiment is run; not included yet.

## How to run

1. Extract the ZIP. Open the `HUE_forecasting_project` folder in Jupyter, then open and run `01_prepare_data.ipynb` from the first cell. It will replace files in `prepared/` but will never edit `data/`. The included `prepared/` can also be used directly if the inputs have not changed.
2. Run `02_experiment.ipynb` from the first cell. It checks the raw and prepared files against the preparation manifest. If the files or their settings change, rerun the cleaning notebook and inspect the change before training.
3. The experiment writes metrics, per-house metrics, predictions, model weights, training histories, a run fingerprint and a curve plot to `load_only_results/`. The LSTM and Transformer each train for 15 epochs; both use their best validation-MSE weights for the test evaluation.

Use a fresh Python 3.10+ Jupyter kernel with packages in `requirements.txt`. For example, install with `pip install -r requirements.txt`. The experiment sets `KERAS_BACKEND=torch` before importing Keras; restart the kernel if Keras was already imported with another backend. The notebooks expect their working directory to be the extracted `HUE_forecasting_project` folder; if they cannot find `data/`, open Jupyter in that folder or update the paths in the first code cell.

## Data and evaluation rules

- Raw data has all 28 residential files; preparation selects houses 2, 3, 4, 5, 6, 8–15, 18–20 and 22, and the common 2016-07-01 through 2017-12-31 raw-date window. House 7 is excluded from this shared cohort because its weather station is unknown.
- Targets dated through 2017-06-30 are train, through 2017-09-30 validation, and through 2017-12-31 test. Validation/test history can include earlier observations already known at prediction time.
- Electricity input gaps are forward-filled for at most 3 hours. Later gaps remain missing; original missing targets are excluded. Missingness flags and true zeros are preserved. A window whose first input was filled is excluded, so it never needs a reading from before its 24-hour history.
- Weather is processed separately: raw 1–24 labels are shifted to nominal 0–23 labels exactly once in the prepared output. The raw files remain 1–24. Missing temperature uses a past-only forward fill for at most 3 hours, then training-only station/month/hour averages with station-specific fallbacks. Weather descriptions, pressure and humidity are not imputed.
- **No weather is used in the experiment.** Standardizing labels does not establish physical weather-to-electricity alignment. The residential timezone/DST and start-versus-end interpretation are provisional. Verify source conventions before merging weather, and only use weather available at prediction time.
- The test period has already been viewed in previous experiments. Use validation for development and reserve a fresh later holdout if feasible; document that the existing test has been inspected.

## Validation and limits

The preparation notebook was run on the supplied archive. A short one-epoch smoke test confirmed the experiment runs; the full 15-epoch experiment was not run in this bundle. Smoke-test results are not research results. The prepared electricity file is 24-hour-history-ready, but it has not been shown to improve Transformer accuracy.

To perform a small smoke test yourself, set `HUE_SMOKE_TEST=1` in the environment before starting Jupyter. It writes separate `load_only_results_smoke/` outputs. The default is the full experiment.
