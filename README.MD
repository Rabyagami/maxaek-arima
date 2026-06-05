# Trimmed Max-Error Fitting for ARIMA Forecasting

Code accompanying the paper *"An Analysis of Trimmed Max-Error Fitting for ARIMA Forecasting"* (ICDM 2026 Applied Track).

This repository contains the implementation of MAE, MaxAE, and MaxAEk fitting criteria for ARIMA models, optimized via Particle Swarm Optimization (PSO) with OLS-based initialization. Experiments are run on 16 domains (60,007 series) from the Monash Time Series Forecasting Repository.

## Requirements

- Python 3.10+
- Packages listed in `requirements.txt`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Repository Structure

```
.
├── ARIMA.py          # ARIMA model + PSO fitting (MAE, MaxAE, MaxAEk)
├── data_loader.py    # Loads Monash datasets
├── experiment.py     # Main experiment runner
├── analysis.py       # Processes results into paper tables and figures
├── main.py           # Entry point
├── utils.py          # Helper functions
├── requirements.txt
├── data/             # Monash datasets (downloaded separately, see below)
├── results/          # Output CSV files from experiments
└── README.md
```

## Data

This work uses the **Monash Time Series Forecasting Repository** (Godahewa et al., 2021), publicly available at:

https://forecastingdata.org

Download the 16 datasets listed in Table I of the paper:

| Domain | Datasets |
|---|---|
| Economic | Bitcoin daily |
| Banking | CIF 2016 monthly, NN5 daily |
| Mixed | M1 monthly, M3 monthly, M4 daily, M4 monthly |
| Tourism | Tourism monthly, Tourism quarterly |
| Transport | Vehicle trips daily, Pedestrian hourly |
| Nature | Weather daily |
| Energy | Electricity weekly, Solar weekly |
| Health | Hospital monthly |

Place the downloaded files in the `data/` folder.

## Reproducing the Results

### Step 1: Run the experimental sweep

```bash
python main.py
```

This runs all 5 fitting configurations (MAE, MaxAE, MaxAEk at k ∈ {0.5, 1, 2}) across 5 random seeds on all 60,007 series. Results are saved as CSV files in `results/`.

**Total runtime: approximately 24 hours** on Apple MacBook Air with M4 chip and 16 GB RAM.

### Step 2: Generate paper tables and figures

```bash
python analysis.py
```

This processes the CSV output from Step 1 to produce:

- Median test error across all series (Table III in paper)
- Per-domain median error comparison (Table IV in paper)
- Per-domain percentage gap figure (Fig. 1 in paper)

## PSO Hyperparameters

The PSO settings used for all reported results are in `experiment.py`:

| Parameter | Value |
|---|---|
| Inertia weight (ω) | 0.7 |
| Cognitive coefficient (c₁) | 1.5 |
| Social coefficient (c₂) | 1.5 |
| Swarm size | 30 |
| Max iterations | 100 |
| Number of random seeds | 5 |

## ARIMA Specification

A fixed **ARIMA(4,1,0)** specification is used across all 60,007 series for uniform comparability. The model is fitted with one-step rolling-origin evaluation on an 80/20 train/test split per series.

## Computing Infrastructure

All experiments were run on:

- **Machine**: Apple MacBook Air with M4 chip
- **RAM**: 16 GB
- **OS**: macOS
- **Python**: 3.10+
- **Numerical library**: NumPy

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{adawiyah2026maxaek,
  title     = {An Analysis of Trimmed Max-Error Fitting for ARIMA Forecasting},
  author    = {Adawiyah, Rabiatul and Homenda, W{\l}adys{\l}aw},
  booktitle = {Proceedings of the 26th IEEE International Conference on Data Mining (ICDM)},
  year      = {2026}
}
```

## Contact

- **Rabiatul Adawiyah** — rabiatul.adawiyah.dokt@pw.edu.pl
- **Władysław Homenda** — wladyslaw.homenda@pw.edu.pl

Faculty of Mathematics and Information Science, Warsaw University of Technology, Warsaw, Poland.

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.