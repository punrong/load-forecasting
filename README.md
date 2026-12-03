# Load Forecasting with the HUE Dataset

**Research project:** Rethinking Temporal Representation Learning for Residential Electricity Load Forecasting

Short-term residential electricity load forecasting using the Hourly Usage of Energy (HUE) dataset, covering 28 households in British Columbia, Canada. This study investigates whether self-attention can effectively replace recurrence by comparing LSTM and Transformer encoder models across different historical window sizes, normalization strategies, and dropout settings.

**Status:** Model development and 27 primary experiments completed.

## Repository Structure

```text
load-forecasting/
├── data/                         # HUE input files
├── experiment/
│   ├── lstm_baseline/             # LSTM without normalization or dropout
│   ├── lstm_batchnorm/            # LSTM with BN, with/without dropout
│   ├── lstm_layernorm/            # LSTM with LN, with/without dropout
│   ├── transformer_batchnorm/     # Transformer with BN, with/without dropout
│   ├── transformer_layernorm/     # Transformer with LN, with/without dropout
│   └── top_models_ablation_study/
│       ├── top_lstm_ablation_study.ipynb
│       └── top_transformer_ablation_study.ipynb
├── data-preprocessing.ipynb      # Data cleaning and feature engineering
├── .gitignore
├── requirements.txt              # Python dependencies
└── README.md
```

## Data

Download the [HUE dataset](https://doi.org/10.7910/DVN/N3HGRN) from Harvard Dataverse and place the required files in `data/`:

- `All_Residential.txt`: household metadata
- `Residential_1.csv` through `Residential_28.csv`: hourly electricity consumption
- `Weather_YVR.csv` and `Weather_WYJ.csv`: weather observations

The forecasting models use 36 input features per hour: historical electricity consumption, temperature, 26 one-hot-encoded weather features, and 8 one-hot-encoded household type features. Continuous inputs are standardized using training-set statistics; the target remains in kWh. Data are split chronologically by household into approximately 70% training, 15% validation, and 15% test observations.

## Experimental Design

The task is one-hour-ahead electricity consumption forecasting using historical windows of 24, 48, and 168 hours.

| Architecture | Configurations | Windows (hours) | Experiments |
| --- | --- | --- | ---: |
| LSTM | Baseline, BN, BN + dropout, LN, LN + dropout | 24, 48, 168 | 15 |
| Transformer encoder | BN, BN + dropout, LN, LN + dropout | 24, 48, 168 | 12 |
| **Total** | | | **27** |

BN = batch normalization; LN = layer normalization. Dropout is 0.10 when enabled.

- **LSTM:** Single recurrent layer with 64 hidden units and a scalar linear output.
- **Transformer:** Single encoder block, model dimension 64, four causal self-attention heads, head dimension 16, learned positional embeddings, and feed-forward dimensions 64 → 128 → 64.
- **Training:** Adam optimizer, MSE loss, initial learning rate of 0.001, batch size of 256, and up to 100 epochs. The learning rate is reduced on validation-loss plateaus, and early stopping restores the best validation weights.
- **Evaluation:** MSE, RMSE, MAE, MAPE, and sMAPE on the held-out test set.

## Setup

Create a virtual environment from the repository root and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For Windows PowerShell, activate the environment using `.venv\Scripts\Activate.ps1` instead.

The experimental notebooks use Keras 3 with the PyTorch backend. Ensure `torch` is installed and select the appropriate Python environment as the notebook kernel in VS Code or Jupyter. On Compute Canada (Digital Research Alliance of Canada), use a compatible PyTorch installation and a GPU allocation according to the cluster's instructions.

## Running the Experiments

1. Download the data and place the required files in `data/`.
2. Open an individual experiment notebook or one of the two consolidated ablation notebooks.
3. Set `DATA_DIR` to the correct location relative to the kernel's working directory.
4. Run the notebook cells in order to preprocess the data, train the models, and evaluate forecasting performance.

For the consolidated notebooks, when the working directory is `experiment/top_models_ablation_study/`, use:

```python
DATA_DIR = Path("../../data/")
```

For individual notebooks one level deeper (for example, `experiment/transformer_batchnorm/with_dropout/`), use `Path("../../../data/")`. Check `Path.cwd()` and `DATA_DIR.resolve()` if running from a different directory.

### Ablation Study and Comparison Plots

The `top_models_ablation_study/` directory contains two consolidated notebooks:

- `top_lstm_ablation_study.ipynb`: evaluates five LSTM configurations across three historical windows.
- `top_transformer_ablation_study.ipynb`: evaluates four Transformer configurations across three historical windows.

Each notebook trains its experiment groups and generates a test-MSE comparison plot across historical window sizes. The consolidated notebooks save evaluation metrics, training histories, trained models, and comparison plots in PNG and PDF formats. The two notebooks organize the same experimental matrix rather than introducing additional configurations.

## Key Findings

- All evaluated Transformer configurations achieve their lowest test MSE with the 168-hour historical window, while LSTM configurations exhibit less consistent improvements with longer windows.
- The 168-hour Transformer with BN achieves the lowest MSE and RMSE among the 27 reported experiments.
- Normalization and dropout affect different evaluation metrics differently; no single configuration achieves the best results across every metric.
- The findings suggest that self-attention is a promising alternative to recurrence for learning long-range temporal dependencies in residential electricity load forecasting. The comparison is not parameter-matched, and the findings are specific to the evaluated dataset and settings.

## References

- Makonin, S. (2018). *HUE: The Hourly Usage of Energy Dataset for Buildings in British Columbia*. Harvard Dataverse. https://doi.org/10.7910/DVN/N3HGRN
- Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation. https://doi.org/10.1162/neco.1997.9.8.1735
- Vaswani, A., et al. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems. https://arxiv.org/abs/1706.03762

## Authors

Punrong Rany and Colby Valcourt  
Department of Electrical and Software Engineering, University of Calgary
