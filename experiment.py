# =================================================================================
# RUN EXPERIMENTS
# Purpose: To run experiments on different datasets using the CustomARIMA model
# =================================================================================

from ARIMA import CustomARIMA
import numpy as np
from utils import train_test_split, save_result_to_csv
import time

#Run single experiment
def run_single_experiment(y, p, d, q, fit_error, k=0, lag_pattern='standard', test_ratio=0.2, seed=None):
    """
        Run single experiment.

    Args:
        y : time series data
        lag_pattern : Type of lag patterns (squared)
        fit_error : Metrics error for fitting (MSE, MAE, MaxAE)
        test_ratio : Ratio of data to be used for testing
        seed : Random seed for reproducibility (default: None)
    
    Returns:
        result : Dictionary of experiment results
    """
    #Split data
    train, test, _ = train_test_split(y, test_ratio= test_ratio)
    
    #create model
    model = CustomARIMA(p, d, q)
    
    # fit model
    model.fit(train, objective = fit_error, k=k, pattern= lag_pattern, seed=seed)
    
    #predict
    predictions = model.walk_forward_predict(y, train_size=len(train))
    
    #evaluate
    metrics = model.evaluate(test, predictions)
    
    #Results dictionary
    result = {
        'lag_pattern': lag_pattern,
        'fit_error': fit_error,
        'train_size': len(train),
        'test_size': len(test),
        'k': k,
        **metrics
    }
    
    return result

def run_all_combinations(y, p=4, d=1, q=0, test_ratio=0.2, seeds=None):
    """
        Run all combinations of fitting-objective combinations.

    Args:
        y : time series data
        p, d,q : ARIMA parameters
        test_ratio : train/test split ratio. Defaults to 0.2.
        seed : Random seed for reproducibility (default: None)
    Returns:
        all_results: List of result dictionaries
    """
    if seeds is None:
        seeds = [42]
        
    fitting_configs =[
        {'fit_error': 'MAE', 'k': 0},
        {'fit_error': 'MaxAE', 'k': 0},
        {'fit_error': 'MaxAEk', 'k': 0.5},
        {'fit_error': 'MaxAEk', 'k': 1},
        {'fit_error': 'MaxAEk', 'k': 2},
    ]
    
    all_results = []
    total = len(fitting_configs)*len(seeds)
    counter = 0

    #loop all through combinations and seeds
    for seed in seeds:
        for config in fitting_configs:
            counter += 1
            print (f"[Running experiment {counter}/{total}] {config['fit_error']} (k={config['k']}, seed={seed})")
            t0 = time.time()

            # Run single experiment
            result = run_single_experiment(y= y, 
                p=p,
                d=d,
                q=q,
                fit_error= config['fit_error'],
                k= config['k'],
                test_ratio= test_ratio,
                seed=seed
            )
            result['seed'] = seed
            all_results.append(result)
            print(f"[{time.time() - t0:.1f}s]")
    
    print(f'\nCompleted {len(all_results)} experiments')
    return all_results

def run_multiple_datasets(datasets, p=4, d=1, q=0, test_ratio=0.2, seeds=None):
    """
        Run all experiments combinations for multiple datasets.

    Args:
        datasets : list of time series datasets
        p, d, q : ARIMA parameters
        fit_error : method of fitting error (MAE, MaxAE)
        test_ratio : testing data ratio. Defaults to 0.2.
        seed : Random seed for reproducibility (default: None)
    Returns:
        all_results : list of result dictionaries.
    """
    if seeds is None:
        seeds = [42]

    all_results = []
    total_datasets = len(datasets)
    sep = '=' * 60
    
    for i, (dataset_name, y) in enumerate(datasets):
        print(f'\n{sep}')
        print(f'[Dataset {i+1}/{total_datasets}: {dataset_name}]')
        print(f'Data length: {len(y)}')
        print(f'\n{sep}')
        
        #Run all combinations
        results = run_all_combinations(y, p=p, d=d, q=q, test_ratio=test_ratio, seeds=seeds)
        results = [{**res, 'dataset': dataset_name} for res in results]
        
        #Add to all results
        all_results.extend(results)
        
        # Partial save after every 50 datasets or at the end
        if (i + 1) % 50 == 0 or (i + 1) == total_datasets:
            save_result_to_csv(all_results, 'results/partial_results.csv')
            print(f'  → Partial save: {len(all_results)} results so far')

    
    print(f'\n{sep}')
    print(f'Completed: {len(all_results)} total experiments') 
    print(f'\n{sep}')
    
    return all_results