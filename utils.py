import numpy as np
import os
import csv
from data_loader import convert_tsf_to_dataframe

def train_test_split(y, test_ratio=0.2):
    """
    Split time series into train and test. No shuffle of the data, keep the order.

    Args:
        y: Numpy array time series values.
        test_ratio: Proportion of testing data. Defaults to 0.2.
    
    Return:
        train : first portion of data
        test : last portion of data
        split_index : where the split occurs
    """
    n = len(y)
    split_index = int(n * (1-test_ratio))
    train = y[:split_index]
    test = y[split_index:]
    return train, test, split_index

def save_result_to_csv(results, filename):
    """
    Save experiment results to CSV
    
    Args:
        results: List of dictionaries from all run combinations.
        filename: Output filename
    """
    if not results:
        print('Warning: No results to save')
        return
    id_cols = ['dataset', 'lag_pattern', 'fit_error', 'k', 'seed', 'train_size', 'test_size']
    all_keys = set(k for r in results for k in r.keys())
    metric_cols = sorted(all_keys - set(id_cols))
    columns = [c for c in id_cols if c in all_keys] + metric_cols

    with open(filename, mode = 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for r in results:
            row_values = {k: (f'{v:.6f}' if isinstance(v, float) else v) for k, v in r.items()}
            writer.writerow(row_values)
    
    print(f'Results saved to: {filename}')
    
def load_all_tsf_datasets(data_folder):
    """
    Load all tsf datasets.
    
    Args:
        data_folder :tsf data folder
    Returns:
        datasets: list of (name, numpy_array) tuples.
    """
    datasets = []
    
    if not os.path.exists(data_folder):
        print(f'folder not found: {data_folder}')
        return datasets
    
    tsf_file = [f for f in os.listdir(data_folder) if f.endswith('.tsf')]
    
    if not tsf_file:
        print(f"No .tsf files found in '{data_folder}'")
        return datasets
    
    print(f'Found in {len(tsf_file)} .tsf files')
    
    for filename in tsf_file:
        filepath = os.path.join(data_folder, filename)
        datasets_name =filename.replace('.tsf', '')
        print(f' Loading: {filename}')
        
        try: 
            df, freq, horizon, has_missing, equal_length = convert_tsf_to_dataframe(filepath)
            
            for idx, row in df.iterrows():                
                series = np.array(row['series_value'], dtype=float)
                
                if np.any(np.isnan(series)):
                    continue
                    
                series_name = f'{datasets_name}_series_{idx}'
                datasets.append((series_name, series))
                print(f' - {series_name} (length={len(series)})')
                
        except Exception as e:
            print(f' Error:{e}')
            continue
        
    return datasets