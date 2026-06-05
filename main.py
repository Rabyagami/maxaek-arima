import os
from datetime import datetime
from utils import save_result_to_csv, load_all_tsf_datasets
from experiment import run_multiple_datasets


# ==================================================
# Run all experiment automatically
# ==================================================

def main():
    """
    Main function to run everything!
    """
    print('=' * 60)
    print('ARIMA EXPERIMENT')
    print('=' * 60)
    print(f"Started at: {datetime.now().strftime('%Y%m%d_%H%M%S')}")
    
    #CONFIGURATION
    data_folder = 'data/'
    
    #ARIMA parameters
    P = 4
    D = 1
    Q = 0
    SEEDS = [1,2,3,4,5]

    os.makedirs('results', exist_ok=True)
    
    print('\n[1] Loading datasets. . .')
    
    all_datasets = load_all_tsf_datasets(data_folder = data_folder)
    
    if not all_datasets:
        print('ERROR: No datasets loaded.')
        return None
        
    print(f'\n Total: {len(all_datasets)} series loaded')
    print(f'Seeds: {SEEDS} ({len(SEEDS)} seeds x 5 fits = {len(SEEDS)*5} runs per series)')
    
    print('\n[2] Running experiments. . .')
    
    all_results = run_multiple_datasets(
        datasets=all_datasets,
        p=P,
        d=D,
        q=Q,
        seeds=SEEDS
    )
    
    print(f'\n Completed: {len(all_results)} experiments')
    
    #Save results
    print('\n [3] Saving results. . .')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = f'results/V2_results_{timestamp}.csv'
    save_result_to_csv(all_results, results_file)
    save_result_to_csv(all_results, 'results/V2_results.csv')

    #Summary 
    print('\n' + '=' * 60)
    print('COMPLETED')
    print('=' * 60)
    print(f'Total experiments: {len(all_results)}')
    print(f'Datasets: {len(all_datasets)}')
    print(f'Results saved to: {results_file}')
    print(f"Finished at: {datetime.now().strftime('%Y%m%d_%H%M%S')}")
    print('=' * 60)
    
    return all_results

if __name__ == '__main__':
    results = main()
