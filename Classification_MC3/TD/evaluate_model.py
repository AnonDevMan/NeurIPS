#!/usr/bin/env python3
import torch
import numpy as np
import argparse
import glob
import re
import os
import pandas as pd
from sklearn.metrics import mean_squared_error
from preprocessing import prepare_data
from plot_utils import load_model
from collections import defaultdict
from train import CNN1D, RULDataset
from cmapss_paths import get_cmapss_data_dir, get_cmapss_paths
from benchmark_utils import compute_benchmark_metrics, resolve_rul_cap

def load_epoch_info(info_path):
    """Loads epoch information from a text file into a dictionary."""
    info = {}
    try:
        with open(info_path, 'r') as f:
            for line in f:
                if ':' in line:
                    key, value = line.strip().split(':', 1)
                    info[key.strip()] = value.strip()
        return info
    except FileNotFoundError:
        # Note: Changed from print warning to just return empty dict for cleaner output during aggregation
        # print(f"Warning: Info file not found at {info_path}")
        return {}
    except Exception as e:
        print(f"Warning: Error reading info file {info_path}: {e}")
        return {}

def calculate_s_score(true_rul, predicted_rul):
    """
    Calculates the NASA CMAPSS S-score.
    Lower scores are better. Score is asymmetric.
    """
    diff = np.array(predicted_rul) - np.array(true_rul)
    # Score for early predictions (diff < 0)
    score_early = np.sum(np.exp(-diff[diff < 0] / 13.0) - 1)
    # Score for late predictions (diff >= 0)
    score_late = np.sum(np.exp(diff[diff >= 0] / 10.0) - 1)
    return score_early + score_late

def get_last_predictions(predictions: np.ndarray, num_test_windows_list: list) -> np.ndarray:
    """
    Given the full predictions for all test windows and a list of number
    of test windows per engine, extracts the prediction corresponding to
    the last window for each engine.
    """
    # Split predictions into a list, one item per engine.
    preds_for_each_engine = np.split(predictions, np.cumsum(num_test_windows_list)[:-1])
    # For each engine, take the prediction from its last window.
    preds_for_last_example = np.array([preds[-1] for preds in preds_for_each_engine if len(preds) > 0])
    return preds_for_last_example

def evaluate_tdlambda_models(dataset_id="FD003",
                           scan_saved_models=True,
                           specific_model_path=None, # New argument for single model path
                           n_steps_list=None,
                           lambda_list=None,
                           gamma_list=None,
                           model_dir="saved_models",
                           model_type='all',
                           rul_cap=None):
    """
    Evaluates saved models (TD(λ) and/or MC), calculates metrics, and saves results to CSV.
    Also computes and prints aggregated statistics (mean/std) across seeds for identical settings.
    """
    try:
        base_data_path = get_cmapss_data_dir(dataset_id)
        train_path, test_path, rul_path = get_cmapss_paths(dataset_id)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return None
    resolved_rul_cap = resolve_rul_cap(dataset_id=dataset_id, requested_cap=rul_cap)

    # Load data using the correct arguments for prepare_data
    print(f"Loading data for {dataset_id} from {base_data_path}...")
    # Unpack the 7 values returned by the updated prepare_data
    # We need test_data_final (3rd value) and true_rul (4th value)
    # We might also need actual_window_length (5th), shift (6th), actual_early_rul (7th)
    _, _, test_data, true_rul, actual_window_length, shift, actual_early_rul = prepare_data(
        train_path,
        test_path,
        rul_path,
        dataset_id,
        early_rul=resolved_rul_cap,
        # Use default window_length, shift, early_rul from prepare_data config
    )
    print("Data loaded successfully.")

    # Define default window length
    default_window_length = 30
    print(f"Using default base window length for evaluation: {default_window_length}")

    # Find models
    model_paths = []

    if specific_model_path:
        print(f"Evaluating specific model: {specific_model_path}")
        if os.path.exists(specific_model_path):
            model_paths = [specific_model_path]
        else:
            print(f"Error: Specified model file not found: {specific_model_path}")
            return None
    elif scan_saved_models:
        print(f"Scanning directory: {model_dir} for model type(s): '{model_type}'")
        patterns = []
        if model_type in ['tdlambda', 'all']:
            patterns.extend([
                f"best_td_lambda_*_linear_{dataset_id}*.pth",
                f"best_td_lambda_batched_*_linear_{dataset_id}*.pth",
                f"td_lambda_testsplit_*_linear_{dataset_id}*.pth",
                f"td_lambda_incomplete_*_linear_{dataset_id}*.pth"
            ])
        if model_type in ['tdn', 'all']:
            patterns.append(f"best_tdn_*_gamma*_linear_{dataset_id}*.pth")
        if model_type in ['mc', 'all']:
            patterns.append(f"best_mc_{dataset_id}_*.pth")
            patterns.append(f"mc_incomplete_engsplit_*_{dataset_id}_*.pth")
            patterns.append(f"best_mc_incomplete_engsplit_*_{dataset_id}_*.pth")
        for pattern in patterns:
            search_pattern = os.path.join(model_dir, pattern)
            found_files = glob.glob(search_pattern)
            print(f"  Pattern '{pattern}' found {len(found_files)} files.")
            model_paths.extend(found_files)
        print(f"Found {len(model_paths)} total models matching specified type(s) in {model_dir}")
    else:
        # Specific model search based on TD(λ) parameters
        print(f"Searching for specific TD(λ) models in {model_dir} based on provided parameters...")
        if model_type == 'mc':
            print("Warning: Searching by specific parameters is not implemented for MC models. Use --scan or --model.")
            return None
        if n_steps_list is None or lambda_list is None or gamma_list is None:
            print("Error: --no-scan requires --n_steps, --lambda, and --gamma for TD(λ) models.")
            return None
        for n in n_steps_list:
            for lambda_val in lambda_list:
                for gamma in gamma_list:
                    lambda_str = f"lambda{int(lambda_val * 1000):03d}"
                    gamma_str = f"gamma{int(gamma * 1000):03d}"
                    potential_patterns = [
                        f"best_td_lambda_batched_n{n}_{lambda_str}_{gamma_str}_linear_{dataset_id}_win*.pth",
                        f"td_lambda_testsplit_n{n}_{lambda_str}_{gamma_str}_f*_linear_{dataset_id}_win*_s*.pth",
                        f"td_lambda_incomplete_n{n}_{lambda_str}_{gamma_str}_*_{dataset_id}_win*_s*.pth"
                    ]
                    found_path = False
                    for p_pattern in potential_patterns:
                        search_pattern = os.path.join(model_dir, p_pattern)
                        matches = glob.glob(search_pattern)
                        if matches:
                            # Ensure we only add one model per combo, even if multiple seeds/etc match
                            model_paths.append(matches[0])
                            print(f"  Found TD(λ) model for n={n}, lambda={lambda_val}, gamma={gamma}: {matches[0]}")
                            found_path = True
                            break # Stop searching patterns for this combo once found
                    if not found_path:
                        print(f"Warning: TD(λ) model not found for n={n}, lambda={lambda_val}, gamma={gamma} in {model_dir}")

    # If no models found, exit
    if not model_paths:
        print("No models found to evaluate. Exiting.")
        return None

    # Parse model names to extract parameters
    model_params = []
    SAFE_DEFAULT = np.nan # Use NaN for safe default for numeric aggregation
    for path in model_paths:
        basename = os.path.basename(path)
        # Default window_size from prepare_data config or a standard value
        params = {'path': path, 'n_steps': SAFE_DEFAULT, 'lambda': SAFE_DEFAULT, 'gamma': SAFE_DEFAULT, 'window_size': default_window_length, 'is_mc': False, 'is_tdn': False, 'is_batched': False, 'is_incomplete': False, 'is_testsplit': False, 'seed': SAFE_DEFAULT, 'full_traj_percentage': SAFE_DEFAULT, 'partial_traj_ratio': SAFE_DEFAULT, 'dataset': dataset_id}

        is_mc_model = basename.startswith('best_mc_') or ('mc_' in basename and '_engsplit_' in basename) # Allow for mc_incomplete format
        is_tdn_model = basename.startswith('best_tdn_') # New: Check for TDN model
        is_tdlambda_model = 'td_lambda' in basename and not is_tdn_model # Avoid conflict if 'tdn' contains 'td_lambda' (unlikely)

        if is_mc_model:
            params['is_mc'] = True
            # Try matching mc_incomplete format first
            match_mc_inc = re.search(r'mc_incomplete_engsplit_f([\d.]+)_p([\d.]+)_w(\d+)_([^_]+)_s(\d+)', basename)
            if match_mc_inc:
                params['full_traj_percentage'] = float(match_mc_inc.group(1))
                params['partial_traj_ratio'] = float(match_mc_inc.group(2))
                params['window_size'] = int(match_mc_inc.group(3))
                params['dataset'] = match_mc_inc.group(4)
                params['seed'] = int(match_mc_inc.group(5))
            else:
                # Try original MC format
                match_mc_orig = re.search(r'best_mc_([^_]+)_win(\d+)_s(\d+)', basename) # Example, adjust if needed
                if match_mc_orig:
                    params['dataset'] = match_mc_orig.group(1)
                    params['window_size'] = int(match_mc_orig.group(2))
                    params['seed'] = int(match_mc_orig.group(3))
                    # Assign defaults if format doesn't include partial info
                    params['full_traj_percentage'] = 1.0 # Assume full if not specified
                    params['partial_traj_ratio'] = 0.0 # Assume no partial if not specified
                else:
                    print(f"Warning: Could not parse MC parameters from filename: {basename}")

        elif is_tdn_model: # New: Parsing logic for TDN models
            params['is_tdn'] = True
            # Example pattern: best_tdn_128_gamma990_linear_FD001.pth
            match_tdn_core = re.search(r'best_tdn_(\d+)_gamma(\d+)_linear', basename)
            if match_tdn_core:
                params['n_steps'] = int(match_tdn_core.group(1))
                params['gamma'] = int(match_tdn_core.group(2)) / 1000.0
            else:
                print(f"Warning: Could not parse n_steps/gamma from TDN filename: {basename}")
            
            # Dataset parsing specific to TDN typical format if needed, or rely on generic one later
            match_tdn_dataset = re.search(r'_linear_(FD\d{3})', basename)
            if match_tdn_dataset:
                params['dataset'] = match_tdn_dataset.group(1)
            
            # Generic seed and window parsing will apply if _sX or _winY are in the filename
            # For 'best_tdn_...' format as per example, seed and window are not in the core name
            # So they will use defaults (SAFE_DEFAULT for seed, default_window_length for window_size)
            # unless explicitly added to filename and caught by later generic parsers.
            # params['lambda'] remains SAFE_DEFAULT (np.nan)

        elif is_tdlambda_model:
            # Existing TD(λ) parsing logic
            match_tdlambda = re.search(r'n(\d+)_lambda(\d+)_gamma(\d+)', basename)
            match_win = re.search(r'_win(\d+)', basename)
            params['is_batched'] = 'batched' in basename
            params['is_incomplete'] = 'incomplete' in basename

            if match_tdlambda:
                params['n_steps'] = int(match_tdlambda.group(1))
                params['lambda'] = int(match_tdlambda.group(2)) / 1000
                params['gamma'] = int(match_tdlambda.group(3)) / 1000
            else:
                # Try older TDLambda format (allow for backward compatibility)
                match_tdlambda_old = re.search(r'lambda(\d+)_gamma(\d+)', basename)
                if match_tdlambda_old:
                    params['lambda'] = int(match_tdlambda_old.group(1)) / 1000
                    params['gamma'] = int(match_tdlambda_old.group(2)) / 1000
                    # n_steps remains SAFE_DEFAULT
                else:
                    print(f"Warning: Could not parse TD(λ) n/lambda/gamma from filename: {basename}")

            if match_win:
                params['window_size'] = int(match_win.group(1))

            # Try parsing seed and partial params for incomplete TD(lambda)
            if params['is_incomplete']:
                seed_match = re.search(r'_s(\d+)', basename)
                partial_match = re.search(r'_f([\d.]+)_p([\d.]+)', basename)
                if seed_match: params['seed'] = int(seed_match.group(1))
                if partial_match:
                    params['full_traj_percentage'] = float(partial_match.group(1))
                    params['partial_traj_ratio'] = float(partial_match.group(2))

        else:
            print(f"Warning: Unrecognized model filename format: {basename}")
            continue # Skip this file

        # Final check for window size (if not parsed)
        params['window_size'] = params.get('window_size', default_window_length)
        # Extract dataset from filename if not already set
        if 'dataset' not in params or params['dataset'] is None:
             ds_match = re.search(r'(FD\d{3})', basename)
             if ds_match:
                 params['dataset'] = ds_match.group(1)
             else:
                 params['dataset'] = dataset_id # Fallback to argument
        model_params.append(params)

    # Sort models if more than one model is being evaluated
    if len(model_params) > 1:
        print("\n--- Attempting Sort ---")
        try:
            # Sort by: 1. Model Type (MC, then TDN, then TD(λ) variants), 2. Full Perc, 3. Partial Ratio,
            #          4. n_steps, 5. lambda, 6. gamma, 7. window_size, 8. seed
            model_params.sort(key=lambda x: (
                0 if x.get('is_mc') else \
                (1 if x.get('is_tdn') else \
                (2 if x.get('is_testsplit') else \
                (3 if x.get('is_incomplete') else \
                4))), # MC, TDN, Testsplit TD(λ), Incomplete TD(λ), Other TD(λ) (batched/plain)
                x.get('full_traj_percentage', -1), 
                x.get('partial_traj_ratio', -1),
                x.get('n_steps', -1),
                x.get('lambda', -1), # Lambda will be -1 (or NaN if SAFE_DEFAULT changes) for TDN
                x.get('gamma', -1),
                x.get('window_size', -1),
                x.get('seed', -1)
            ))
            print("--- Sort Successful ---")
        except TypeError as e:
            print(f"--- Sort FAILED: {e} ---")
    else:
        print("\n--- Skipping sort (only one model) ---")

    # Evaluate each model
    results_list = []

    for params in model_params:
        model_path = params['path']
        base_window_size = params['window_size']
        is_mc = params['is_mc']
        model_dataset_id = params.get('dataset', dataset_id) # Use dataset from filename if parsed

        # Regenerate Model Key using potentially updated params
        if is_mc:
            f_str = f"f{params['full_traj_percentage']:.1f}" if params['full_traj_percentage'] != SAFE_DEFAULT else "f?" # Use .1f for brevity
            p_str = f"p{params['partial_traj_ratio']:.1f}" if params['partial_traj_ratio'] != SAFE_DEFAULT else "p?" # Use .1f for brevity
            w_str = f"w{base_window_size}"
            s_str = f"s{params['seed']}" if params['seed'] != SAFE_DEFAULT else "s?"
            model_key = f"MC-{model_dataset_id}-{f_str}_{p_str}_{w_str}_{s_str}"
            model_type_str = "MC"
        elif params.get('is_tdn'): # New: Key generation for TDN
            model_type_str = "TD(n)"
            n_steps_val = params['n_steps']
            gamma_val = params['gamma']
            n_steps_str = f"n{n_steps_val}" if n_steps_val != SAFE_DEFAULT else "n?"
            gamma_str = f"γ{gamma_val:.3f}" if gamma_val != SAFE_DEFAULT else "γ?" # Using gamma_val
            win_str = f"win{base_window_size}"
            seed_str = f"_s{params['seed']}" if params['seed'] != SAFE_DEFAULT else ""
            model_key = f"{model_type_str}-{model_dataset_id}-{n_steps_str}-{gamma_str}-{win_str}{seed_str}"
        else: # TD(λ) key generation logic
            n_steps_val = params['n_steps']
            lambda_val = params['lambda']
            gamma = params['gamma']
            is_batched = params['is_batched']
            is_incomplete = params['is_incomplete']
            model_type = "Inc-TD(λ)" if is_incomplete else ("Batch-TD(λ)" if is_batched else "TD(λ)")
            n_steps_str = f"n{n_steps_val}" if n_steps_val != SAFE_DEFAULT else "n?"
            lambda_str = f"λ{lambda_val:.3f}" if lambda_val != SAFE_DEFAULT else "λ?"
            gamma_str = f"γ{gamma:.3f}" if gamma != SAFE_DEFAULT else "γ?"
            win_str = f"win{base_window_size}"
            seed_str = f"_s{params['seed']}" if params['seed'] != SAFE_DEFAULT else ""
            partial_str = ""
            if is_incomplete:
                 f_inc_str = f"f{params['full_traj_percentage']:.1f}" if params['full_traj_percentage'] != SAFE_DEFAULT else "f?"
                 p_inc_str = f"p{params['partial_traj_ratio']:.1f}" if params['partial_traj_ratio'] != SAFE_DEFAULT else "p?"
                 partial_str = f"_{f_inc_str}_{p_inc_str}"

            model_key = f"{model_type}-{n_steps_str}-{lambda_str}-{gamma_str}-{win_str}{partial_str}{seed_str}"
            model_type_str = model_type # For the results dict

        print(f"\nEvaluating model: {model_key} from {model_path}")

        # FIX: Initialize potentially missing numeric params with np.nan instead of 'N/A' string
        current_result = {
            'model_key': model_key,
            'model_type': model_type_str,
            'n_steps': params.get('n_steps', np.nan),
            'lambda': params.get('lambda', np.nan), # Will be np.nan for TDN as params['lambda'] is SAFE_DEFAULT
            'gamma': params.get('gamma', np.nan),
            'window_size': base_window_size,
            'seed': params.get('seed', np.nan),
            'full_traj%': params.get('full_traj_percentage', np.nan),
            'partial_ratio': params.get('partial_traj_ratio', np.nan),
            'RMSE': np.nan,
            'S_Score': np.nan,
            'RMSE_raw': np.nan,
            'S_Score_raw': np.nan,
            'rul_cap': np.nan,
            'epoch_info': 'Epoch info not found', # Keep as string
            'dataset': model_dataset_id,
            'model_path': model_path
        }
        # Replace SAFE_DEFAULT with np.nan where appropriate
        for key in ['n_steps', 'lambda', 'gamma', 'seed', 'full_traj%', 'partial_ratio']:
             if current_result[key] == SAFE_DEFAULT:
                  current_result[key] = np.nan

        # Attempt to load epoch info
        info_path = model_path.replace(".pth", "_info.txt")
        epoch_data = load_epoch_info(info_path)

        if epoch_data:
            best_epoch = epoch_data.get('best_epoch', 'N/A')
            total_epochs = epoch_data.get('total_epochs', 'N/A')
            best_metric_key = 'best_val_rmse' if 'best_val_rmse' in epoch_data else 'best_test_rmse' # Handle different possible keys
            best_metric_val = epoch_data.get(best_metric_key, 'N/A')
            metric_name = "Val RMSE" if best_metric_key == 'best_val_rmse' else "Test RMSE"
            current_result['epoch_info'] = f"Best Epoch: {best_epoch}/{total_epochs}, {metric_name}: {best_metric_val}"
        else:
            print(f"Note: Info file not found or empty at {info_path}")

        # Prepare test data and evaluate
        try:
            # Prepare test data: Get the LAST window of base_window_size for each engine
            # ... (keep test data preparation logic) ...
            last_windows_list = []
            valid_engine_indices_for_eval = []
            # Need to reload test_data if the model's dataset is different from the CLI arg
            if model_dataset_id != dataset_id:
                 print(f"Reloading data for model's dataset: {model_dataset_id}")
                 try:
                     temp_train_path, temp_test_path, temp_rul_path = get_cmapss_paths(model_dataset_id)
                 except FileNotFoundError:
                     print(f"Error: Data files not found for model's dataset {model_dataset_id}")
                     current_result['epoch_info'] = f'Data not found for {model_dataset_id}'
                     results_list.append(current_result)
                     continue
                 model_rul_cap = resolve_rul_cap(dataset_id=model_dataset_id, requested_cap=rul_cap)
                 _, _, current_test_data, current_true_rul, _, _, _ = prepare_data(
                     temp_train_path, temp_test_path, temp_rul_path, model_dataset_id,
                     early_rul=model_rul_cap,
                 )
            else:
                 current_test_data = test_data
                 current_true_rul = true_rul
                 model_rul_cap = resolved_rul_cap

            num_test_machines = current_test_data[0].nunique()

            for i in range(1, num_test_machines + 1):
                temp_test_data = current_test_data[current_test_data[0] == i].drop(columns=[0]).values
                if temp_test_data.shape[0] >= base_window_size:
                    last_window = temp_test_data[-base_window_size:, :]
                    last_windows_list.append(last_window)
                    valid_engine_indices_for_eval.append(i - 1)
                else:
                    print(f"Warning: Machine {i} (Dataset {model_dataset_id}) sequence length ({temp_test_data.shape[0]}) is shorter than window size ({base_window_size}). Skipping for evaluation.")

            if not last_windows_list:
                print(f"Error: No valid test engines found with sequence length >= window size {base_window_size} for dataset {model_dataset_id}. Skipping model {model_key}.")
                current_result['epoch_info'] = f'No valid test data for eval ({model_dataset_id})'
                results_list.append(current_result)
                continue

            processed_test_data_for_eval = np.stack(last_windows_list)
            true_rul_filtered = current_true_rul[valid_engine_indices_for_eval]

            # Load the model
            # ... (keep model loading logic) ...
            if processed_test_data_for_eval.ndim == 3:
                input_channels = processed_test_data_for_eval.shape[-1]
            else:
                print(f"Error: Unexpected shape for processed_test_data_for_eval: {processed_test_data_for_eval.shape}. Cannot determine input channels.")
                current_result['epoch_info'] = 'Data shape error'
                results_list.append(current_result)
                continue

            model = load_model(model_path, input_channels=input_channels)

            # Forward pass
            # ... (keep forward pass logic) ...
            model.eval()
            with torch.no_grad():
                test_tensor = torch.tensor(processed_test_data_for_eval, dtype=torch.float32).to(model.device)
                predictions_tensor = model(test_tensor)
                predictions = predictions_tensor.detach().cpu().numpy().flatten()

            metric_values = compute_benchmark_metrics(
                true_rul_filtered,
                predictions,
                model_rul_cap,
                calculate_s_score,
            )

            # Store results
            current_result['RMSE'] = metric_values["rmse"]
            current_result['S_Score'] = metric_values["s_score"]
            current_result['RMSE_raw'] = metric_values["rmse_raw"]
            current_result['S_Score_raw'] = metric_values["s_score_raw"]
            current_result['rul_cap'] = model_rul_cap

            print(
                f"Benchmark capped RMSE: {metric_values['rmse']:.4f}, "
                f"S-Score: {metric_values['s_score']:.4f}, "
                f"Raw RMSE: {metric_values['rmse_raw']:.4f}"
            )

        except RuntimeError as e:
            # ... (keep runtime error handling) ...
            if "Kernel size can't be greater than actual input size" in str(e):
                print(f"Error evaluating model {model_path}: {e}")
                print(f"This likely means the base_window_size ({base_window_size}) is too small for the CNN architecture.")
                current_result['epoch_info'] = 'Input too small for CNN'
            else:
                print(f"Runtime error evaluating model {model_path}: {e}")
                current_result['epoch_info'] = 'Runtime error during eval'
        except Exception as e:
            # ... (keep general error handling) ...
             print(f"General error evaluating model {model_path}: {e}")
             import traceback
             traceback.print_exc() # Print detailed traceback for debugging
             current_result['epoch_info'] = f'Eval error: {type(e).__name__}'

        # Append the result dictionary to the list
        results_list.append(current_result)

    # Convert list of dictionaries to DataFrame
    results_df = pd.DataFrame(results_list)

    # Define CSV path (use dataset from args for overall file name, or 'multi' if mixed)
    evaluated_datasets = results_df['dataset'].unique()
    if len(evaluated_datasets) > 1:
        eval_dataset_id = "multi"
    elif len(evaluated_datasets) == 1:
        eval_dataset_id = evaluated_datasets[0]
    else:
        eval_dataset_id = dataset_id # Fallback if no results

    output_model_type = model_type if specific_model_path is None else "specific"
    csv_filename = f"results/evaluation_summary_{eval_dataset_id}_{output_model_type}.csv"
    os.makedirs(os.path.dirname(csv_filename), exist_ok=True)

    # Save DataFrame to CSV
    # ... (keep saving logic) ...
    try:
        results_df.to_csv(csv_filename, index=False)
        print(f"\nEvaluation results saved to {csv_filename}")
    except Exception as e:
        print(f"\nError saving results to CSV: {e}")

    # Print Summary Table to Console
    print(f"\n\nSummary Comparison (Console Output):")
    # Determine relevant columns to show based on evaluated models
    cols_to_show = ['model_key', 'RMSE', 'S_Score', 'epoch_info', 'dataset']

    # Conditionally add columns based on whether they have varied data
    numeric_cols_to_check = {
        'n_steps': 'n_steps',
        'lambda': 'lambda',
        'gamma': 'gamma',
        'full_traj%': 'full_traj%',
        'partial_ratio': 'partial_ratio',
        'window_size': 'window_size',
        'seed': 'seed'
    }
    insert_idx = 1 # Index for inserting new columns after model_key

    # Check if any TDLambda models were evaluated to decide on TDLambda params
    is_tdlambda_present = not results_df['model_type'].eq('MC').all()

    for display_name, col_name in numeric_cols_to_check.items():
        if col_name in results_df.columns:
            # Only show TDLambda params if TDLambda models are present
            if col_name in ['n_steps', 'lambda', 'gamma'] and not is_tdlambda_present:
                continue

            # Check if the column has more than one unique non-NaN value
            if results_df[col_name].nunique(dropna=True) > 1:
                cols_to_show.insert(insert_idx, display_name)
                insert_idx += 1

    # Use pd.to_string for better formatting - na_rep will handle np.nan
    print(results_df[cols_to_show].to_string(index=False, float_format="%.4f", na_rep='N/A'))

    # --- Aggregated Results Calculation and Display ---
    if len(results_df) > 1 and 'seed' in results_df.columns: # Only aggregate if multiple results and seed exists
        print("\n\n--- Aggregated Results (Mean ± SEM over Seeds) ---")
        # Define columns to group by (hyperparameters excluding seed)
        grouping_cols = [ 'model_type', 'dataset', 'n_steps', 'lambda',
                          'gamma', 'window_size', 'full_traj%', 'partial_ratio']
        # Filter out columns that don't exist in the DataFrame or have only one unique value (excluding NaN)
        valid_grouping_cols = [col for col in grouping_cols if col in results_df.columns and results_df[col].nunique(dropna=True) > 0]

        if valid_grouping_cols: # Proceed only if there are columns to group by
            try:
                # Define aggregations
                aggregations = {
                    'RMSE': ['mean', 'std', 'count'],
                    'S_Score': ['mean', 'std']
                    # Add other fields to keep if needed, e.g., 'epoch_info': 'first'
                }
                # Fill NaNs in grouping columns temporarily for grouping, if any
                # results_df_filled = results_df.fillna({col: -9999 for col in valid_grouping_cols}) # Use fillna if NaNs cause issues

                grouped = results_df.groupby(valid_grouping_cols, dropna=False) # dropna=False keeps NaN groups
                summary_df = grouped.agg(aggregations)

                # Flatten MultiIndex columns for easier access/display
                summary_df.columns = ['_'.join(col).strip() for col in summary_df.columns.values]
                summary_df = summary_df.rename(columns={'RMSE_count': 'num_seeds'})
                summary_df = summary_df.reset_index() # Bring grouping columns back

                # Format for printing
                summary_df['RMSE_summary'] = summary_df.apply(
                    lambda row: f"{row['RMSE_mean']:.4f} ± {row['RMSE_std']/np.sqrt(row['num_seeds']):.4f}"
                    if pd.notna(row['RMSE_std']) and row['num_seeds'] > 0 else f"{row['RMSE_mean']:.4f}", axis=1
                )
                summary_df['S_Score_summary'] = summary_df.apply(
                    lambda row: f"{row['S_Score_mean']:.2f} ± {row['S_Score_std']/np.sqrt(row['num_seeds']):.2f}"
                    if pd.notna(row['S_Score_std']) and 'num_seeds' in row and row['num_seeds'] > 0 and 'S_Score_std' in row and pd.notna(row['S_Score_std']) else f"{row['S_Score_mean']:.2f}", axis=1
                )

                # Select and reorder columns for display
                display_cols = valid_grouping_cols + ['num_seeds', 'RMSE_summary', 'S_Score_summary']
                print(summary_df[display_cols].to_string(index=False, na_rep='N/A'))

            except Exception as e:
                print(f"Error during result aggregation: {e}")
                import traceback
                traceback.print_exc() # Print stack trace for debugging aggregation errors
        else:
            print("Skipping aggregation: No valid columns with varying hyperparameters found (excluding seed).")
    # --- End Aggregated Results ---

    return results_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate saved models (TDλ and/or MC), calculate metrics, and save results.')
    parser.add_argument('--dataset', type=str, default='FD001',
                        choices=['FD001', 'FD002', 'FD003', 'FD004'],
                        help='Default dataset ID if not inferred from model name')

    # Group for evaluation mode selection
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--scan', action='store_true',
                        help='Scan saved_models directory for all matching models (--model_type needed)')
    mode_group.add_argument('--model', type=str, default=None, dest='specific_model_path',
                        help='Path to a single specific model file to evaluate.')
    mode_group.add_argument('--no-scan', action='store_true', dest='no_scan_flag',
                            help='Use specific TD(λ) parameters (--n_steps, --lambda, --gamma needed)')

    # Arguments for scanning/parameter search (ignored if --model is used)
    parser.add_argument('--model_dir', type=str, default='saved_models',
                        help='Directory containing the saved model files (.pth)')
    parser.add_argument('--model_type', type=str, default='all',
                        choices=['mc', 'tdlambda', 'tdn', 'all'],
                        help='Type of model to evaluate when scanning')
    parser.add_argument('--rul_cap', type=int, default=None,
                        help='RUL cap/Rmax for benchmark-style labels and evaluation.')

    # Arguments for --no-scan mode (TDλ parameters)
    parser.add_argument('--n_steps', type=str, default=None,
                        help='Comma-separated list of n-step values (required if --no-scan)')
    parser.add_argument('--lambda', type=str, dest='lambda_list', default=None,
                        help='Comma-separated list of lambda values (required if --no-scan)')
    parser.add_argument('--gamma', type=str, default=None,
                        help='Comma-separated list of gamma values (required if --no-scan)')

    args = parser.parse_args()

    n_steps_list_arg = None
    lambda_list_arg = None
    gamma_list_arg = None
    scan_flag = False
    specific_model = args.specific_model_path

    # Determine evaluation mode and validate arguments
    if specific_model:
        print("Mode: Evaluate specific model file.")
        scan_flag = False # Scan is implicitly false
    elif args.scan:
        print("Mode: Scan directory.")
        scan_flag = True
    elif args.no_scan_flag:
        print("Mode: Evaluate specific TD(λ) parameters.")
        scan_flag = False
        if args.n_steps is None or args.lambda_list is None or args.gamma is None:
            parser.error("--no-scan requires --n_steps, --lambda, and --gamma to be provided.")
        try:
            n_steps_list_arg = [int(n) for n in args.n_steps.split(',')]
            lambda_list_arg = [float(l) for l in args.lambda_list.split(',')]
            gamma_list_arg = [float(g) for g in args.gamma.split(',')]
        except ValueError as e:
            parser.error(f"Error parsing TD(λ) parameter lists: {e}")
    else:
        # Should not happen due to mutually exclusive group being required
         parser.error("An evaluation mode (--scan, --model, or --no-scan) must be specified.")

    # Run the evaluation
    evaluate_tdlambda_models(
        dataset_id=args.dataset, # Still used as default/fallback
        scan_saved_models=scan_flag,
        specific_model_path=specific_model, # Pass the specific path
        n_steps_list=n_steps_list_arg,
        lambda_list=lambda_list_arg,
        gamma_list=gamma_list_arg,
        model_dir=args.model_dir,
        model_type=args.model_type,
        rul_cap=args.rul_cap,
    )
