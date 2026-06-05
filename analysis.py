# -*- coding: utf-8 -*-
"""
analysis.py

Result Analysis of MAXAEk Fitting of ARIMA Forecasting project.

Reads the raw PSO experiment results and produces the tables and figure
reported in the paper. All outputs are saved to the results/ folder.

Outputs (saved to results/):
    table1_median_errors.csv       - Median test errors per fit criterion / metric (paper Table III)
    table1_criterion_x_metric.csv  - Win rate of each criterion vs MAE-fit
    table2_per_domain.csv          - Per-domain median MaxAE_2 comparison (paper Table IV)
    table2_median_ratio.csv        - Median MaxAE_2 by MaxAE/MAE ratio quintile
    figure1_kvariation.pdf         - Per-domain gap figure (paper Fig. 1)
    figure1_kvariation.png         - PNG version of the figure
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

RESULTS_DIR = 'results'
INPUT_FILE = os.path.join(RESULTS_DIR, 'V2_results_20260521_153108.csv')
os.makedirs(RESULTS_DIR, exist_ok=True)


def extract_fam(dataset_name):
    """Extract domain/family name from a dataset identifier."""
    if '_dataset' in dataset_name:
        return dataset_name.split('_dataset')[0]
    else:
        return dataset_name.split('_')[0]


# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print(f'total row: {len(df)}')
print(f'number of unique values per column:\n{df.nunique()}')
print(f'list of column names: {list(df.columns)}')

fit_error_unique = df['fit_error'].unique()
k_unique = df['k'].unique()
seed_unique = df['seed'].unique()
print(f'unique values of fit_error: {fit_error_unique}')
print(f'unique values of k: {k_unique}')
print(f'unique values of seed: {seed_unique}')

print(f'missing values per column:\n{df.isna().sum()}')

fam = df['dataset'].apply(extract_fam)
print(f'family counts:\n{fam.value_counts()}')


# ------------------------------------------------------------------
# Aggregate to median across seeds (per dataset / fit_error / k)
# ------------------------------------------------------------------

df1 = df.groupby(['dataset', 'fit_error', 'k']).agg({
    'MAE': 'median',
    'MaxAE': 'median',
    'MaxAE_0.1': 'median',
    'MaxAE_0.2': 'median',
    'MaxAE_0.5': 'median',
    'MaxAE_1': 'median',
    'MaxAE_2': 'median',
    'sMAPE': 'median',
    'train_size': 'first',
    'test_size': 'first'
}).reset_index()

print(f'aggregated row count: {len(df1)}')

metric = ['MAE', 'MaxAE', 'MaxAE_0.1', 'MaxAE_0.2', 'MaxAE_0.5',
          'MaxAE_1', 'MaxAE_2', 'sMAPE']

df1['family'] = df1['dataset'].apply(extract_fam)


# ------------------------------------------------------------------
# Build wide-format: one row per dataset, all fits as columns
# ------------------------------------------------------------------

mae_fit = df1[df1['fit_error'] == 'MAE']
maxae_fit = df1[df1['fit_error'] == 'MaxAE']
mk05_fit = df1[(df1['fit_error'] == 'MaxAEk') & (df1['k'] == 0.5)]
mk10_fit = df1[(df1['fit_error'] == 'MaxAEk') & (df1['k'] == 1.0)]
mk20_fit = df1[(df1['fit_error'] == 'MaxAEk') & (df1['k'] == 2.0)]

mae_fit   = mae_fit.set_index('dataset')[['family'] + metric].add_suffix('_maefit')
mae_fit   = mae_fit.rename(columns={'family_maefit': 'family'})
maxae_fit = maxae_fit.set_index('dataset')[metric].add_suffix('_maxaefit')
mk05_fit  = mk05_fit.set_index('dataset')[metric].add_suffix('_mk05fit')
mk10_fit  = mk10_fit.set_index('dataset')[metric].add_suffix('_mk10fit')
mk20_fit  = mk20_fit.set_index('dataset')[metric].add_suffix('_mk20fit')

wide = pd.concat([mae_fit, maxae_fit, mk05_fit, mk10_fit, mk20_fit], axis=1)
wide = wide.dropna()

print(f'wide-format shape: {wide.shape}')
print(f'family counts in wide:\n{wide["family"].value_counts()}')


# ------------------------------------------------------------------
# Win-rate table: % of series where each fit beats MAE-fit on each metric
# ------------------------------------------------------------------

fits_winrate = [
    ('MaxAE',          'maxaefit'),
    ('MaxAEk (k=0.5)', 'mk05fit'),
    ('MaxAEk (k=1.0)', 'mk10fit'),
    ('MaxAEk (k=2.0)', 'mk20fit'),
]

row_list = []
for fit_name, suf in fits_winrate:
    row = {'Fit Criterion': fit_name}
    for tc in metric:
        win_rate = (wide[f'{tc}_{suf}'] < wide[f'{tc}_maefit']).mean() * 100
        row[tc] = round(win_rate, 1)
    row_list.append(row)

winrate_table = pd.DataFrame(row_list)
col_order = ['Fit Criterion', 'MaxAE', 'MaxAE_0.1', 'MaxAE_0.2', 'MaxAE_0.5',
             'MaxAE_1', 'MaxAE_2', 'MAE', 'sMAPE']
winrate_table = winrate_table[col_order]
print(f'win-rate table:\n{winrate_table}')
winrate_table.to_csv(os.path.join(RESULTS_DIR, 'table1_criterion_x_metric.csv'),
                     index=False)


# ------------------------------------------------------------------
# Per-domain win-rate breakdown
# ------------------------------------------------------------------

comparisons = [
    ('MaxAE',          'maxaefit', 'MaxAE'),
    ('MaxAEk (k=0.5)', 'mk05fit',  'MaxAE_0.5'),
    ('MaxAEk (k=1.0)', 'mk10fit',  'MaxAE_1'),
    ('MaxAEk (k=2.0)', 'mk20fit',  'MaxAE_2'),
]

rows_list = []
for fam_name, grp in wide.groupby('family'):
    row = {'Domain': fam_name, 'n': len(grp)}
    for label, suf, test in comparisons:
        win_rate = (grp[f'{test}_{suf}'] < grp[f'{test}_maefit']).mean() * 100
        row[label] = round(win_rate, 1)
    rows_list.append(row)

per_domain_winrate = pd.DataFrame(rows_list).sort_values(
    'MaxAEk (k=2.0)', ascending=False).reset_index(drop=True)
print(f'per-domain win-rate (diagnostic, not saved):\n{per_domain_winrate}')


# ------------------------------------------------------------------
# Median test errors per fit criterion (paper Table III)
# ------------------------------------------------------------------

fits_median = [
    ('MAE',            'maefit'),
    ('MaxAE',          'maxaefit'),
    ('MaxAEk (k=0.5)', 'mk05fit'),
    ('MaxAEk (k=1.0)', 'mk10fit'),
    ('MaxAEk (k=2.0)', 'mk20fit'),
]

row_list = []
for label, suf in fits_median:
    row = {'Fit criterion': label}
    for tc in metric:
        median_value = wide[f'{tc}_{suf}'].median()
        row[tc] = round(median_value, 1)
    row_list.append(row)

median_table = pd.DataFrame(row_list)
median_col_order = ['Fit criterion', 'MaxAE', 'MaxAE_0.1', 'MaxAE_0.2',
                    'MaxAE_0.5', 'MaxAE_1', 'MaxAE_2', 'MAE', 'sMAPE']
median_table = median_table[median_col_order]
print(f'median errors table (paper Table III):\n{median_table}')
median_table.to_csv(os.path.join(RESULTS_DIR, 'table1_median_errors.csv'),
                    index=False)


# ------------------------------------------------------------------
# Quintile analysis: median MaxAE_2 by MaxAE/MAE ratio
# Ratio = how big the worst error is compared to the average error
# ------------------------------------------------------------------

wide['ratio'] = wide['MaxAE_maefit'] / (wide['MAE_maefit'] + 1e-9)
wide['ratio_q'] = pd.qcut(wide['ratio'], 5,
                          labels=['Lowest', 'Low', 'Mid', 'High', 'Highest'])

print(f'ratio quintile summary:')
print(wide.groupby('ratio_q', observed=True)['ratio'].agg(
    ['count', 'min', 'median', 'max']))

quintile_table = wide.groupby('ratio_q', observed=True).agg(
    n=('ratio', 'count'),
    median_ratio=('ratio', 'median'),
    MAE_fit=('MaxAE_2_maefit', 'median'),
    MaxAE_fit=('MaxAE_2_maxaefit', 'median'),
    MaxAEk_05=('MaxAE_2_mk05fit', 'median'),
    MaxAEk_10=('MaxAE_2_mk10fit', 'median'),
    MaxAEk_20=('MaxAE_2_mk20fit', 'median'),
).round(1)
print(f'quintile table:\n{quintile_table}')
quintile_table.to_csv(os.path.join(RESULTS_DIR, 'table2_median_ratio.csv'))


# ------------------------------------------------------------------
# Per-domain median MaxAE_2 comparison (paper Table IV)
# ------------------------------------------------------------------

per_domain_median = wide.groupby('family').agg(
    n=('MaxAE_2_maefit', 'count'),
    MAE_fit=('MaxAE_2_maefit', 'median'),
    MaxAE_fit=('MaxAE_2_maxaefit', 'median'),
    MaxAEk_05=('MaxAE_2_mk05fit', 'median'),
    MaxAEk_10=('MaxAE_2_mk10fit', 'median'),
    MaxAEk_20=('MaxAE_2_mk20fit', 'median'),
).round(2)

per_domain_median['mk20_vs_mae_pct'] = (
    (per_domain_median['MaxAEk_20'] - per_domain_median['MAE_fit'])
    / per_domain_median['MAE_fit'] * 100
).round(1)

per_domain_median = per_domain_median.sort_values('mk20_vs_mae_pct')
print(f'per-domain median (paper Table IV):\n{per_domain_median}')
per_domain_median.to_csv(os.path.join(RESULTS_DIR, 'table2_per_domain.csv'))


# ------------------------------------------------------------------
# Figure 1: per-domain percentage gap by k value (paper Fig. 1)
# ------------------------------------------------------------------

fig_data = wide.groupby('family').agg(
    mae_t05=('MaxAE_0.5_maefit', 'median'),
    mae_t10=('MaxAE_1_maefit',   'median'),
    mae_t20=('MaxAE_2_maefit',   'median'),
    mk05=('MaxAE_0.5_mk05fit', 'median'),
    mk10=('MaxAE_1_mk10fit',   'median'),
    mk20=('MaxAE_2_mk20fit',   'median'),
)

fig_data['gap_05'] = (fig_data['mk05'] - fig_data['mae_t05']) / fig_data['mae_t05'] * 100
fig_data['gap_10'] = (fig_data['mk10'] - fig_data['mae_t10']) / fig_data['mae_t10'] * 100
fig_data['gap_20'] = (fig_data['mk20'] - fig_data['mae_t20']) / fig_data['mae_t20'] * 100

fig_data = fig_data[['gap_05', 'gap_10', 'gap_20']].sort_values('gap_20')
print(f'figure 1 data:\n{fig_data.round(1)}')

fig, ax = plt.subplots(figsize=(7, 4))

x = np.arange(len(fig_data))
width = 0.27

ax.bar(x - width, fig_data['gap_05'], width, label='k=0.5', color='#1f77b4')
ax.bar(x,         fig_data['gap_10'], width, label='k=1.0', color='#ff7f0e')
ax.bar(x + width, fig_data['gap_20'], width, label='k=2.0', color='#2ca02c')

ax.axhline(0, color='black', linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels(fig_data.index, rotation=45, ha='right', fontsize=8)
ax.set_ylabel('% gap vs MAE-fit', fontsize=9)
ax.tick_params(axis='y', labelsize=8)
ax.legend(fontsize=8, frameon=False)
ax.set_title('Per-domain gap by k value', fontsize=10)

for s in ['top', 'right']:
    ax.spines[s].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'figure1_kvariation.pdf'),
            bbox_inches='tight', dpi=300)
plt.savefig(os.path.join(RESULTS_DIR, 'figure1_kvariation.png'),
            bbox_inches='tight', dpi=300)
plt.show()

print('analysis complete.')