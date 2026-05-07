#!/usr/bin/env python3
import argparse
import datetime
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
import os
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn

# Updated imports
from TDRareEventPredictionPreprocessing import prepare_data, process_engine_data, process_test_data
from train import CNN1D, RULDataset
from plot_utils import plot_predictions, compute_s_score
from run_info_utils import append_run_info
from cmapss_paths import get_cmapss_paths
from benchmark_utils import apply_rul_cap_for_evaluation, resolve_rul_cap


def compute_true_val_error(model, val_dataset, window_size):
    """
    Compute the validation error by evaluating each window in the validation dataset.
    
    Parameters:
      model: The trained model.
      val_dataset: The validation dataset (an instance of RULDataset or similar).
      window_size: The size of the sliding window.
    
    Returns:
      rmse: The RMSE computed over all validation windows.
    """
    model.eval()
    all_preds = []
    all_true = []
    
    with torch.no_grad():
        for features, targets in val_dataset:
            # Add batch dimension to features
            features = features.unsqueeze(0).to(model.device)  # Shape becomes [1, window_size, num_features]
            
            # For each window in validation, predict RUL
            pred = model(features).detach().cpu().item()
            
            # Get the true RUL value for the last timestamp in this window
            true_val = targets[-1].item() if targets.dim() > 0 else targets.item()
            
            all_preds.append(pred)
            all_true.append(true_val)
    
    rmse = np.sqrt(mean_squared_error(all_true, all_preds))
    return rmse

def train_mc_model(train_data: np.ndarray,
                   train_targets: np.ndarray,
                   val_data: np.ndarray = None,
                   val_targets: np.ndarray = None,
                   batch_size: int = 64,
                   epochs: int = 20,
                   learning_rate: float = 0.001,
                   window_size: int = 30,
                   model_save_path: str = "saved_models",
                   model_name: str = "model") -> CNN1D:
    """
    Trains a Monte Carlo (supervised) RUL prediction model.
    Uses standard MSE loss for training.
    Uses RMSE on validation set for model selection (consistent with TD algorithm).
    """
    # Create save directory if it doesn't exist
    os.makedirs(model_save_path, exist_ok=True)

    # For MC, the target is typically the RUL at the end of the window.
    # If train_targets from prepare_data is (N, window_len), take the last column.
    if train_targets.ndim == 2:
        train_targets_mc = train_targets[:, -1]
    else:
        train_targets_mc = train_targets # Assume it's already (N,)

    if len(train_data) == 0:
        print("Error: Training data is empty. Cannot train model.")
        return None

    # Handle validation data
    if val_data is not None and val_targets is not None:
        if val_targets.ndim == 2:
            val_targets_mc = val_targets[:, -1]
        else:
            val_targets_mc = val_targets
    else:
        # Fallback: split training data if validation not provided
        train_data, val_data, train_targets_mc, val_targets_mc = train_test_split(
            train_data, train_targets_mc, test_size=0.2, random_state=83
        )

    # Create datasets and dataloaders
    train_dataset = RULDataset(train_data, train_targets_mc)
    val_dataset = RULDataset(val_data, val_targets_mc)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size) # No shuffle for validation

    # Determine input channels from training data
    input_channels = train_data.shape[2]

    # Initialize model and optimizer
    model = CNN1D(input_channels=input_channels)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    # Setup device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    model.to(device)

    # Training loop
    best_val_error = float('inf')
    best_epoch = 0 # Track the best epoch
    print(f"Training {model_name} on {device}")

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_pbar = tqdm(train_loader, desc=f'Epoch [{epoch + 1}/{epochs}] Training', leave=False)

        for batch_features, batch_targets in train_pbar:
            batch_features = batch_features.to(device)
            # Model outputs [batch_size] due to squeeze(), so keep targets as [batch_size]
            batch_targets = batch_targets.to(device)

            optimizer.zero_grad()
            outputs = model(batch_features)
            loss = criterion(outputs, batch_targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        train_loss /= max(len(train_loader), 1)

        # Validation phase - use RMSE like TD algorithm
        true_val_error = compute_true_val_error(model, val_dataset, window_size)

        print(f'Epoch [{epoch + 1}/{epochs}], Train Loss: {train_loss:.4f}, Val RMSE: {true_val_error:.4f}')

        # Save best model based on validation RMSE
        if true_val_error < best_val_error:
            best_val_error = true_val_error
            best_epoch = epoch + 1 # Update best epoch
            # Construct the save path using the model_name directly (it already includes 'mc_')
            save_path = os.path.join(model_save_path, f'{model_name}.pth')
            info_file_path = os.path.join(model_save_path, f'{model_name}_info.txt') # Info file path
            print(f"Best Model Saved (Val RMSE: {best_val_error:.4f}) to {save_path}")
            torch.save(model.state_dict(), save_path)
            # Save epoch info
            try:
                with open(info_file_path, "w") as f:
                    f.write(f"best_epoch: {best_epoch}\\n")
                    f.write(f"total_epochs: {epochs}\\n")
                    f.write(f"best_val_rmse: {best_val_error:.6f}\\n") # Use RMSE as metric here
                print(f"Epoch info saved to {info_file_path}")
            except Exception as e:
                print(f"Warning: Could not save epoch info to {info_file_path}: {e}")

    # Load best model
    try:
        # Load using the model_name directly
        model.load_state_dict(torch.load(os.path.join(model_save_path, f'{model_name}.pth')))
        print(f"Loaded best model {model_name} with validation RMSE: {best_val_error:.4f}")
    except Exception as e:
        print(f"Error loading best model: {e}. Using last state.")

    return model

# Refactored: Takes processed train data directly
def train_and_evaluate(processed_train_data: np.ndarray,
                       processed_train_targets: np.ndarray,
                       processed_val_data: np.ndarray = None,
                       processed_val_targets: np.ndarray = None,
                       test_data: pd.DataFrame = None, # Raw test data DataFrame
                       true_rul: np.ndarray = None,
                       window_length: int = 30,
                       shift: int = 1,
                       model_name: str = "model",
                       epochs: int = 20,
                       batch_size: int = 64,
                       learning_rate: float = 0.001):
    """
    Train a RUL model using pre-processed training data and evaluate on test data.
    Processes test data engine by engine to get the last window prediction.
    """
    processed_test_data = []
    num_test_windows_list = []

    # Process test data per engine to get last window for evaluation
    num_test_machines = test_data[0].nunique()
    valid_engine_indices_for_eval = []
    print("Processing test data for evaluation...")
    for i in range(1, num_test_machines + 1):
        temp_test_data = test_data[test_data[0] == i].drop(columns=[0]).values
        # Process test data; get only the last window prediction
        try:
            # Use process_test_data (imported from preprocessing)
            test_data_for_engine, num_windows = process_test_data(
                temp_test_data, window_length=window_length, shift=shift, num_test_windows=1
            )
            if test_data_for_engine.shape[0] > 0:
                processed_test_data.append(test_data_for_engine)
                # num_windows should be 1 here, but store it anyway
                num_test_windows_list.append(num_windows)
                valid_engine_indices_for_eval.append(i - 1)
            else:
                 print(f"Warning: Machine {i} produced no test windows (sequence likely shorter than window_length). Skipping.")
        except ValueError as e:
             print(f"Warning: Skipping test machine {i} due to error: {e}")

    if not processed_test_data:
        print("Error: No valid test data could be processed. Cannot evaluate.")
        return true_rul, np.array([]) # Return empty predictions

    processed_test_data = np.concatenate(processed_test_data)
    # Filter true RUL to match the engines we could process
    true_rul_filtered = true_rul[valid_engine_indices_for_eval]

    # Train the model using the provided processed training data
    model = train_mc_model(
        processed_train_data,
        processed_train_targets,  # Pass the full target array
        val_data=processed_val_data,
        val_targets=processed_val_targets,
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        window_size=window_length,  # Pass window size for validation
        model_save_path=model_dir,
        model_name=model_name  # Add prefix to distinguish MC models
    )

    if model is None:
        print("Model training failed (likely due to empty training data). Cannot evaluate.")
        return true_rul_filtered, np.array([])

    # Generate predictions for the processed test windows (last window of each engine)
    model.eval()
    with torch.no_grad():
        # Ensure model is on the correct device
        if torch.backends.mps.is_available(): device = torch.device("mps")
        elif torch.cuda.is_available(): device = torch.device("cuda")
        else: device = torch.device("cpu")
        model.to(device)
        test_tensor = torch.FloatTensor(processed_test_data).to(device)
        predictions = model(test_tensor).cpu().numpy().flatten() # Flatten predictions

    # Since process_test_data with num_test_windows=1 should return one window per engine,
    # the predictions should already correspond to the last window.
    if len(predictions) != len(true_rul_filtered):
         print(f"Warning: Mismatch between number of predictions ({len(predictions)}) and filtered true RULs ({len(true_rul_filtered)}). Evaluation might be incorrect.")
         # This case should ideally not happen if process_test_data works as expected for num_test_windows=1
         preds_for_last_example = predictions[:len(true_rul_filtered)] # Truncate or pad? Truncate is safer.
    else:
        preds_for_last_example = predictions

    return true_rul_filtered, preds_for_last_example


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train and evaluate Monte Carlo RUL model with partial trajectory support.')
    parser.add_argument('--dataset', type=str, default='FD004',
                        choices=['FD001', 'FD002', 'FD003', 'FD004'],
                        help='Dataset ID to use')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Training batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--full_traj_percentage', type=float, default=1.0,
                        help='Percentage of training trajectories to use in full (0.0 to 1.0)')
    parser.add_argument('--partial_traj_ratio', type=float, default=0.0,
                        help='Ratio of lifetime for partial training trajectories (0.0 to < 1.0)')
    parser.add_argument('--seed', type=int, default=83, help='Base random seed for experiments')
    parser.add_argument('--num_experiments', type=int, default=1, help='Number of experiments to run with different seeds')
    # Add argument for window_length? Or use default from config?
    parser.add_argument('--window_length', type=int, default=None, help='Specify window length (optional, uses dataset default if None)')
    parser.add_argument('--rul_cap', type=int, default=None,
                        help='RUL cap/Rmax for benchmark-style labels and evaluation. '
                             'Defaults to dataset benchmark value (FD002=130).')
    parser.add_argument('--model_dir', type=str, default='saved_models',
                        help='Directory to save trained models and info files')


    args = parser.parse_args()
    args.rul_cap = resolve_rul_cap(dataset_id=args.dataset, requested_cap=args.rul_cap)

    # Create directories
    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Generate seeds for experiments
    if args.num_experiments == 1:
        random_seeds = [args.seed]
    else:
        np.random.seed(args.seed)
        random_seeds = np.random.randint(low=1, high=10000, size=args.num_experiments)

    rmse_list = []
    sscore_list = []
    run_infos = []

    for n in range(args.num_experiments):
        current_seed = random_seeds[n]
        print(f"\n--- Experiment {n+1}/{args.num_experiments} (Seed: {current_seed}) ---")
        torch.manual_seed(current_seed)
        np.random.seed(current_seed)

        # Prepare data using the updated preprocessing function
        print(f"Preparing data for {args.dataset}...")
        print(f"DEBUG: Calling prepare_data with dataset_id={args.dataset}, window_length={args.window_length}, seed={current_seed}") # DEBUG
        effective_rul_cap = args.rul_cap
        print(f"Using benchmark RUL cap/Rmax={effective_rul_cap} for training labels and evaluation.")
        # Load raw data (not pre-windowed) to enable proper engine-wise split
        train_path, test_path, rul_path = get_cmapss_paths(args.dataset)
        train_data, test_data_df, true_rul, actual_window_length, shift, early_rul, \
        full_traj_pct, partial_ratio, seed = prepare_data(
            train_path=train_path,
            test_path=test_path,
            rul_path=rul_path,
            dataset_id=args.dataset,
            window_length=args.window_length,
            early_rul=effective_rul_cap,
            full_trajectory_percentage=args.full_traj_percentage,
            partial_trajectory_ratio=args.partial_traj_ratio,
            random_seed=current_seed
        )
        
        # Proper engine-wise split BEFORE windowing
        engine_ids = train_data[0].unique()
        train_engines, val_engines = train_test_split(engine_ids, test_size=0.2, random_state=current_seed)
        
        print(f"Training engines: {len(train_engines)}, Validation engines: {len(val_engines)}")
        
        # Determine which engines to use based on full_trajectory_percentage and partial_trajectory_ratio
        num_full_trajectories = int(np.ceil(len(train_engines) * args.full_traj_percentage))
        if num_full_trajectories > 0:
            np.random.seed(current_seed)
            full_trajectory_engines = np.random.choice(train_engines, size=num_full_trajectories, replace=False)
        else:
            full_trajectory_engines = np.array([])
        
        # Process training engines
        processed_train_data_list, processed_train_targets_list = [], []
        for engine_id in train_engines:
            temp_train_data = train_data[train_data[0] == engine_id].drop(columns=[0]).values
            
            # Determine if this is a full or partial trajectory
            if engine_id in full_trajectory_engines:
                partial_ratio_for_engine = 0.0
            else:
                partial_ratio_for_engine = args.partial_traj_ratio
            
            # Skip if partial_ratio is 0 and engine is not in full set
            if partial_ratio_for_engine == 0.0 and engine_id not in full_trajectory_engines:
                continue
            
            # Process this engine's data
            data_for_machine, targets_for_machine = process_engine_data(
                temp_train_data,
                window_length=actual_window_length,
                shift=shift,
                early_rul=early_rul,
                partial_ratio=partial_ratio_for_engine,
                padding_length=0,  # MC doesn't need padding
                target_for_all_timestamps=True  # MC needs targets for all timestamps
            )
            
            processed_train_data_list.append(data_for_machine)
            processed_train_targets_list.append(targets_for_machine)
        
        # Process validation engines (always use full trajectories for validation)
        processed_val_data_list, processed_val_targets_list = [], []
        for engine_id in val_engines:
            temp_val_data = train_data[train_data[0] == engine_id].drop(columns=[0]).values
            
            data_for_machine, targets_for_machine = process_engine_data(
                temp_val_data,
                window_length=actual_window_length,
                shift=shift,
                early_rul=early_rul,
                partial_ratio=0.0,  # Always use full trajectories for validation
                padding_length=0,
                target_for_all_timestamps=True
            )
            
            processed_val_data_list.append(data_for_machine)
            processed_val_targets_list.append(targets_for_machine)
        
        # Concatenate all windows from all engines
        if processed_train_data_list:
            processed_train_data = np.concatenate(processed_train_data_list)
            processed_train_targets = np.concatenate(processed_train_targets_list)
        else:
            print("Warning: No training data generated. Check percentages.")
            processed_train_data = np.array([])
            processed_train_targets = np.array([])
        
        if processed_val_data_list:
            processed_val_data = np.concatenate(processed_val_data_list)
            processed_val_targets = np.concatenate(processed_val_targets_list)
        else:
            print("Warning: No validation data generated.")
            processed_val_data = np.array([])
            processed_val_targets = np.array([])
        
        print(f"Data prepared. Training data shape: {processed_train_data.shape}, Validation data shape: {processed_val_data.shape}, Actual window length: {actual_window_length}")

        # Define model name based on parameters
        run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"{run_id}_td_mc_{args.dataset}_f{args.full_traj_percentage}_p{args.partial_traj_ratio}_s{current_seed}"

        # Train and evaluate using the refactored function
        true_rul_eval, pred_rul_eval = train_and_evaluate(
            processed_train_data,             # Pass processed train data
            processed_train_targets,          # Pass processed train targets
            processed_val_data=processed_val_data,  # Pass processed val data
            processed_val_targets=processed_val_targets,  # Pass processed val targets
            test_data=test_data_df,           # Pass raw test data DataFrame
            true_rul=true_rul,                # Pass true RULs
            window_length=actual_window_length,  # Use window length from prepare_data
            shift=shift,                      # Use shift from prepare_data
            model_name=model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr
        )

        if len(pred_rul_eval) > 0:
            raw_rmse = np.sqrt(mean_squared_error(true_rul_eval, pred_rul_eval))
            raw_s_score = compute_s_score(true_rul_eval, pred_rul_eval)

            true_rul_eval_capped, pred_rul_eval_capped = apply_rul_cap_for_evaluation(
                true_rul_eval,
                pred_rul_eval,
                rul_cap=effective_rul_cap,
            )
            rmse = np.sqrt(mean_squared_error(true_rul_eval_capped, pred_rul_eval_capped))
            s_score = compute_s_score(true_rul_eval_capped, pred_rul_eval_capped)

            # CMAPSS-style formatted output
            print("\n" + "=" * 60)
            print("LAST-WINDOW EVALUATION (Final Window Per Engine)")
            print("=" * 60)
            print(f"Benchmark RUL cap/Rmax: {effective_rul_cap}")
            print(f"Benchmark capped RMSE: {rmse:.4f}")
            print(f"Benchmark capped S-Score: {s_score:.4f}")
            print(f"Raw NASA RMSE (uncapped reference): {raw_rmse:.4f}")
            print(f"Raw NASA S-Score (uncapped reference): {raw_s_score:.4f}")
            print(f"Number of test engines: {len(true_rul_eval)}")
            print("=" * 60)

            rmse_list.append(rmse)
            sscore_list.append(s_score)

            info_path = os.path.join(model_dir, f"{model_name}_info.txt")
            metrics = {
                "last_window_rmse": rmse,
                "last_window_s_score": s_score,
                "last_window_rmse_raw": raw_rmse,
                "last_window_s_score_raw": raw_s_score,
                "rul_cap": effective_rul_cap,
                "num_engines": len(true_rul_eval),
            }
            extra_lines = [
                f"model_name: {model_name}",
                f"dataset: {args.dataset}",
                f"seed: {current_seed}",
                f"rul_cap: {effective_rul_cap}",
                f"best_model_path: {os.path.join(model_dir, f'{model_name}.pth')}",
            ]
            run_infos.append(
                {
                    "info_path": info_path,
                    "metrics": metrics,
                    "extra_lines": extra_lines,
                }
            )
        else:
            print(f"Experiment {n+1} - Evaluation failed or produced no results.")

    if rmse_list:
        print(f"\n--- Overall Results ({args.num_experiments} experiments) ---\nDataset: {args.dataset}, Full %: {args.full_traj_percentage}, Partial Ratio: {args.partial_traj_ratio}")
        print(f"Final Mean RMSE: {np.mean(rmse_list):.4f} (Std: {np.std(rmse_list):.4f})")
        print(f"Final Mean S-Score: {np.mean(sscore_list):.4f} (Std: {np.std(sscore_list):.4f})")
    else:
        print("\nNo successful experiments completed.")

    for run_info in run_infos:
        append_run_info(
            run_info["info_path"],
            args=args,
            metrics=run_info["metrics"],
            extra_lines=run_info["extra_lines"],
        )

    # Plot results (optional, adapt if needed)
    # print("Plotting results for the last experiment...")
    # if 'pred_rul_eval' in locals() and len(pred_rul_eval) > 0:
    #     plot_predictions(true_rul_eval, pred_rul_eval, save_path=f"results/mc_rul_predictions_{model_name}.png")
