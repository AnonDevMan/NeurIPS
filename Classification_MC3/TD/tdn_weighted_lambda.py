import argparse
import torch
import datetime
import numpy as np
from torch.utils.data import DataLoader
from train import CNN1D, RULDataset
from plot_utils import compute_s_score
from TDRareEventPredictionPreprocessing import prepare_data, process_engine_data
from sklearn.model_selection import train_test_split
import os
from sklearn.metrics import mean_squared_error
from oversample_terminal import create_terminal_oversampled_loader
from run_info_utils import append_run_info
from cmapss_paths import get_cmapss_paths
from benchmark_utils import compute_benchmark_metrics, resolve_rul_cap

def compute_true_val_error(model, val_dataset, window_size):
    """
    Compute the 'true' validation error by forwarding the entire validation dataset,
    extracting the prediction from the last sliding window, and comparing it to the true RUL.
    
    Parameters:
      model: The trained model.
      val_dataset: The validation dataset (an instance of RULDataset or similar).
      window_size: The size of the sliding window.
    
    Returns:
      rmse: The RMSE computed over the validation engines.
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
            true_val = targets[-1].item()
            
            all_preds.append(pred)
            all_true.append(true_val)
    
    rmse = np.sqrt(mean_squared_error(all_true, all_preds))
    return rmse

def evaluate_on_test_data(model, test_data_df, true_rul, window_size, device, rul_cap=None):
    """
    Evaluate the model on the last window from each test engine, mirroring evaluate_model.py.
    Returns (rmse, s_score) if evaluation succeeds, otherwise None.
    """
    if test_data_df is None or true_rul is None:
        return None

    true_rul_array = np.asarray(true_rul)

    last_windows = []
    valid_indices = []

    num_test_machines = test_data_df[0].nunique()
    for i in range(1, num_test_machines + 1):
        temp_test_data = test_data_df[test_data_df[0] == i].drop(columns=[0]).values
        if temp_test_data.shape[0] >= window_size:
            last_windows.append(temp_test_data[-window_size:, :])
            valid_indices.append(i - 1)
        else:
            continue

    if not last_windows:
        return None

    processed_test_data = np.stack(last_windows)
    true_rul_filtered = true_rul_array[valid_indices]

    model.eval()
    with torch.no_grad():
        test_tensor = torch.tensor(processed_test_data, dtype=torch.float32).to(device)
        predictions = model(test_tensor).detach().cpu().numpy().flatten()

    metric_values = compute_benchmark_metrics(
        true_rul_filtered,
        predictions,
        rul_cap,
        compute_s_score,
    )
    return metric_values["rmse"], metric_values["s_score"]

def compute_cmapss_style_metrics(model, dataset_id, window_size, rul_cap=None):
    """
    Compute CMAPSS-style evaluation metrics using final window per engine.
    This matches the standard benchmark evaluation used in literature.
    For RUL-only models using standard CMAPSS .txt files.
    """
    try:
        from TDRareEventPredictionPreprocessing import prepare_data as prep_data
        import pandas as pd
        
        train_path, test_path, rul_path = get_cmapss_paths(dataset_id)
        
        # Load data using prepare_data (returns raw DataFrames)
        _, test_data, true_rul, _, _, _, _, _, _ = prep_data(
            train_path=train_path,
            test_path=test_path,
            rul_path=rul_path,
            dataset_id=dataset_id,
            window_length=window_size,
            shift=1,
            early_rul=rul_cap,
        )
        
        # Process test data - get last window for each engine (same as evaluation script)
        last_windows_list = []
        valid_engine_indices = []
        num_test_machines = test_data[0].nunique()
        
        for i in range(1, num_test_machines + 1):
            temp_test_data = test_data[test_data[0] == i].drop(columns=[0]).values
            if temp_test_data.shape[0] >= window_size:
                last_window = temp_test_data[-window_size:, :]
                last_windows_list.append(last_window)
                valid_engine_indices.append(i - 1)
        
        if not last_windows_list:
            print("Warning: No valid final windows found")
            return None
        
        # Convert to arrays
        processed_test_data = np.stack(last_windows_list)
        true_rul_filtered = true_rul[valid_engine_indices]
        
        # Make predictions
        model.eval()
        device = next(model.parameters()).device
        
        with torch.no_grad():
            test_tensor = torch.tensor(processed_test_data, dtype=torch.float32).to(device)
            outputs = model(test_tensor)
            rul_preds = outputs.cpu().numpy().flatten()
        
        metric_values = compute_benchmark_metrics(
            true_rul_filtered,
            rul_preds,
            rul_cap,
            compute_s_score,
        )
        
        return {
            'rmse': metric_values['rmse'],
            's_score': metric_values['s_score'],
            'rmse_raw': metric_values['rmse_raw'],
            's_score_raw': metric_values['s_score_raw'],
            'rul_cap': rul_cap,
            'num_engines': len(last_windows_list)
        }
        
    except Exception as e:
        print(f"Error in CMAPSS-style evaluation: {e}")
        import traceback
        traceback.print_exc()
        return None

def train_tdn_weighted_lambda_model(train_data: np.ndarray, 
                                    train_targets: np.ndarray,
                                    val_data: np.ndarray = None,
                                    val_targets: np.ndarray = None,
                                    n_steps: int = 4,
                                    lambda_param: float = 0.95,
                                    batch_size: int = 64,
                                    model_name: str = "tdn_weighted_lambda_model",
                                    window_size: int = 30,
                                    use_oversampling: bool = False,
                                    gamma: float = 0.995,
                                    true_rul_weight: float = 0.3,
                                    test_data_df = None,
                                    true_rul = None,
                                    rul_cap: int = None,
                                    test_eval_interval: int = 5,
                                    val_on_testing: bool = False,
                                    epochs: int = 20,
                                    learning_rate: float = 0.001,  # Match MC algorithm default
                                    split_seed: int = 83
                                    ) -> CNN1D:
    """
    Train a TD(n) model that blends MC supervision with a λ-weighted mixture of the first n
    TD targets. The TD component distributes its share of the loss across the λ-weighted
    returns so that `true_rul_weight` smoothly interpolates between pure TD(λ) and MC.

    Parameters:
      train_data: Preprocessed training data with shape (num_samples, window_length, num_features).
      train_targets: Preprocessed RUL targets.
      val_data: Preprocessed validation data with shape (num_samples, window_length, num_features).
      val_targets: Preprocessed RUL targets for validation.
      n_steps: Number of steps to look ahead for TD updates.
      batch_size: Training batch size.
      model_name: Used to save the model checkpoint.
      window_size: Length of the sliding window.
      use_oversampling: If True, uses oversampling for terminal transitions.
      gamma: Discount factor for the TD update.
      true_rul_weight: Weight assigned to the supervised (true RUL) MSE component. 
        0.0 reduces to pure TD, 1.0 matches MC training.
      test_data_df: (Optional) Raw test data DataFrame (engine id in column 0) for periodic evaluation.
      true_rul: (Optional) True RUL array aligned with engines in test_data_df.
      test_eval_interval: Evaluate on the test data every N epochs when test data is provided.
      val_on_testing: If True, use the entire training set (no validation split) and
        select the best model based on test RMSE.
      epochs: Number of training epochs.
      learning_rate: Learning rate for the optimizer.
      split_seed: Random state used for train/validation split when needed.
    
    Returns:
      model: Trained CNN1D model.
    """
    os.makedirs("saved_models", exist_ok=True)

    true_rul_weight = float(np.clip(true_rul_weight, 0.0, 1.0))
    td_component_weight = 1.0 - true_rul_weight
    lambda_param = float(np.clip(lambda_param, 0.0, 1.0))
    lambda_close_to_one = lambda_param >= 0.999
    
    if val_on_testing:
        train_dataset = RULDataset(train_data, train_targets)
        val_dataset = None
    elif val_data is not None and val_targets is not None:
        train_dataset = RULDataset(train_data, train_targets)
        val_dataset = RULDataset(val_data, val_targets)
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            train_data, train_targets, test_size=0.2, random_state=split_seed
        )
        train_dataset = RULDataset(X_train, y_train)
        val_dataset = RULDataset(X_val, y_val)
    
    # Use oversampling or a standard DataLoader based on the flag.
    if use_oversampling:
        train_loader = create_terminal_oversampled_loader(
            train_dataset, 
            terminal_threshold=10.0, 
            oversample_multiplier=5.0, 
            batch_size=batch_size
        )
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
    model = CNN1D(input_channels=train_data.shape[2])
    # Reuse the model's internal device selection (supports CUDA/MPS/CPU)
    device = model.device
    print(f"Using device: {device}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.MSELoss()
    
    best_metric_value = np.inf
    best_epoch = 0
    best_metric_label = "Val RMSE" if not val_on_testing else "Test RMSE"
    best_metric_key = "best_val_rmse" if not val_on_testing else "best_test_rmse"
    can_eval_on_test = test_data_df is not None and true_rul is not None
    if val_on_testing and not can_eval_on_test:
        raise ValueError("val_on_testing=True requires test_data_df and true_rul for evaluation.")
    test_eval_warning_logged = False
    
    def discounted_reward_sum(num_steps: int) -> float:
        if num_steps <= 0:
            return 0.0
        if abs(1.0 - gamma) < 1e-8:
            return float(num_steps)
        return float((1.0 - (gamma ** num_steps)) / (1.0 - gamma))
    
    reward_cache = [discounted_reward_sum(k) for k in range(n_steps + 1)]
    
    for epoch in range(epochs):
        model.train()
        total_weighted_loss = 0.0
        total_td_component = 0.0
        total_mc_component = 0.0
        items_processed = 0
        terminal_count = 0
        near_terminal_count = 0
        normal_count = 0
        
        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            
            # batch_features shape: [batch_size, sequence_length, num_features]
            # batch_targets shape: [batch_size, sequence_length] or [batch_size]
            # sequence_length is expected to be window_size + n_steps when TD updates are desired.

            sequence_length = batch_features.size(1)
            current_batch_size = batch_features.size(0)

            # Basic check: Ensure sequence is long enough for the window itself
            if window_size > sequence_length:
                print(f"Warning: sequence_length ({sequence_length}) shorter than window_size ({window_size}). Skipping batch.")
                continue

            optimizer.zero_grad()
            
            # Calculate number of valid windows in the sequence
            # For TD learning (true_rul_weight < 1), process all windows like tdn_algorithm.py
            # For pure MC (true_rul_weight = 1), process only first window to match mc_algorithm.py
            if true_rul_weight >= 1.0:
                num_windows = 1  # MC mode: one window per sample
            else:
                num_windows = sequence_length - window_size + 1  # TD mode: all windows
            
            batch_loss = 0.0  # Accumulate loss for this batch
            batch_td_loss = 0.0
            batch_mc_loss = 0.0
            windows_processed_in_batch = 0
            
            for t in range(num_windows):
                current_state = batch_features[:, t:t+window_size, :]  # Shape: [batch, window_size, features]

                if batch_targets.dim() == 1:
                    current_rul = batch_targets
                else:
                    target_index = t + window_size - 1
                    if target_index >= batch_targets.size(1):
                        target_index = batch_targets.size(1) - 1
                    current_rul = batch_targets[:, target_index]

                current_value = model(current_state).squeeze(-1)  # Shape: [batch]

                # Handle batch size 1 case after squeeze
                if current_value.dim() == 0:
                    current_value = current_value.unsqueeze(0)
                if current_rul.dim() == 0:
                    current_rul = current_rul.unsqueeze(0)

                td_target = torch.empty_like(current_rul, device=device)
                max_k_available = min(n_steps, max(sequence_length - (t + window_size), 0))

                if max_k_available <= 0 and true_rul_weight < 1.0:
                    # Skip this window if no future windows available for TD
                    continue

                # Process each sample in the batch individually to determine its λ-weighted TD target
                for i in range(current_batch_size):
                    temp_rul = current_rul[i].item()  # RUL at the end of current window

                    if temp_rul <= 0:
                        td_target[i] = torch.tensor(0.0, dtype=td_target.dtype, device=device)
                        terminal_count += 1
                        continue

                    steps_remaining = max(1, int(round(temp_rul)))
                    k_step_returns = []

                    for k in range(1, max_k_available + 1):
                        next_state_start_index = t + k
                        next_state_end_index = t + k + window_size

                        can_bootstrap = (
                            steps_remaining > k and
                            next_state_end_index <= sequence_length
                        )

                        if can_bootstrap:
                            next_state = batch_features[i, next_state_start_index:next_state_end_index, :].unsqueeze(0)
                            with torch.no_grad():
                                next_value = model(next_state.to(device)).squeeze().detach().item()

                            reward_sum = reward_cache[k] if k < len(reward_cache) else discounted_reward_sum(k)
                            target_k = reward_sum + (gamma ** k) * next_value
                            normal_count += 1
                        else:
                            reward_horizon = min(steps_remaining, k)
                            target_k = discounted_reward_sum(reward_horizon)
                            near_terminal_count += 1

                        k_step_returns.append(target_k)

                    if not k_step_returns:
                        td_target[i] = torch.tensor(0.0, dtype=td_target.dtype, device=device)
                        continue

                    if lambda_close_to_one:
                        td_value = k_step_returns[-1]
                    else:
                        lambda_prod = 1.0
                        td_value = 0.0
                        for g_k in k_step_returns[:-1]:
                            weight = (1.0 - lambda_param) * lambda_prod
                            td_value += weight * g_k
                            lambda_prod *= lambda_param
                        td_value += lambda_prod * k_step_returns[-1]

                    td_target[i] = torch.tensor(float(td_value), dtype=td_target.dtype, device=device)

                # Compute combined TD + MC loss for this window
                td_loss = criterion(current_value, td_target)
                mc_loss = criterion(current_value, current_rul)
                window_loss = td_component_weight * td_loss + true_rul_weight * mc_loss
                
                batch_loss += window_loss
                batch_td_loss += td_loss.item()
                batch_mc_loss += mc_loss.item()
                windows_processed_in_batch += 1
                items_processed += current_batch_size
            
            # Perform single backward pass and optimization step per batch
            if windows_processed_in_batch > 0:
                avg_batch_loss = batch_loss / windows_processed_in_batch
                avg_batch_loss.backward()
                optimizer.step()
            
            # Accumulate statistics
            if windows_processed_in_batch > 0:
                total_weighted_loss += (batch_loss.item() / windows_processed_in_batch) * current_batch_size
                total_td_component += (batch_td_loss / windows_processed_in_batch) * current_batch_size
                total_mc_component += (batch_mc_loss / windows_processed_in_batch) * current_batch_size
        
        # Calculate average losses per processed item (window)
        denom = max(items_processed, 1)
        avg_weighted_loss = total_weighted_loss / denom
        avg_td_component = total_td_component / denom
        avg_mc_component = total_mc_component / denom
        
        true_val_error = None
        if val_dataset is not None:
            true_val_error = compute_true_val_error(model, val_dataset, window_size)
            print(f"Epoch [{epoch+1}/{epochs}] Weighted Loss: {avg_weighted_loss:.4f} "
                  f"(TD: {avg_td_component:.4f}, MC: {avg_mc_component:.4f}), Val RMSE: {true_val_error:.4f}")
        else:
            print(f"Epoch [{epoch+1}/{epochs}] Weighted Loss: {avg_weighted_loss:.4f} "
                  f"(TD: {avg_td_component:.4f}, MC: {avg_mc_component:.4f})")
        print(f"State counts - Terminal: {terminal_count}, Near-terminal: {near_terminal_count}, Normal: {normal_count}")

        test_rmse = None
        test_s_score = None
        run_test_eval = False
        if can_eval_on_test:
            if val_on_testing:
                run_test_eval = True
            elif test_eval_interval > 0 and (((epoch + 1) % test_eval_interval == 0) or epoch == epochs - 1):
                run_test_eval = True

        if run_test_eval:
            test_metrics = evaluate_on_test_data(model, test_data_df, true_rul, window_size, device, rul_cap)
            if test_metrics is not None:
                test_rmse, test_s_score = test_metrics
                print(f"[Test Eval] Epoch {epoch+1}: RMSE={test_rmse:.4f}, S-Score={test_s_score:.4f}")
            else:
                if not test_eval_warning_logged:
                    print("Warning: Unable to evaluate on test data (insufficient windows or mismatched inputs). "
                          "Test evaluation will be skipped for the remainder of training.")
                    test_eval_warning_logged = True
                can_eval_on_test = False
        
        comparison_value = test_rmse if val_on_testing else true_val_error
        
        if comparison_value is not None and comparison_value < best_metric_value:
            best_metric_value = comparison_value
            best_epoch = epoch + 1
            torch.save(model.state_dict(), f"saved_models/{model_name}.pth")
            with open(f"saved_models/{model_name}_info.txt", "w") as f:
                f.write(f"best_epoch: {best_epoch}\n")
                f.write(f"total_epochs: {epochs}\n")
                f.write(f"{best_metric_key}: {best_metric_value:.6f}\n")
            print(f"Best Model Saved with {best_metric_label}: {best_metric_value:.4f} at epoch {best_epoch}/{epochs}")
    
    # Load the best model
    try:
        model.load_state_dict(torch.load(f"saved_models/{model_name}.pth"))
        print(f"Loaded best model with {best_metric_label}: {best_metric_value:.4f} from epoch {best_epoch}/{epochs}")
    except Exception as e:
        print(f"Error loading best model: {e}")
        print("Using final model instead")
    
    return model

def main():
    """
    Main execution for weighted TD(n) with λ-distributed TD targets.
    Uses engine-wise train/validation split and handles partial trajectories via preprocessing.
    """
    
    parser = argparse.ArgumentParser(description='Train TD(n) model on CMAPSS data.')
    parser.add_argument('--dataset', type=str, default='FD003', 
                        choices=['FD001', 'FD002', 'FD003', 'FD004'],
                        help='Dataset ID to use')
    parser.add_argument('--n_steps', type=int, default=4, 
                        help='Number of steps for TD(n) algorithm')
    parser.add_argument('--lambda_param', type=float, default=0.95,
                        help='Lambda parameter to distribute TD weight across n-step returns')
    parser.add_argument('--window_size', type=int, default=30, 
                        help='Window size for sliding windows')
    parser.add_argument('--gamma', type=float, default=0.995, 
                        help='Discount factor')
    parser.add_argument('--true_rul_weight', type=float, default=1,
                        help='Weight for supervised RUL loss component (0=TD only, 1=MC only)')
    parser.add_argument('--epochs', type=int, default=20, 
                        help='Number of training epochs')
    parser.add_argument('--test_eval_interval', type=int, default=5,
                        help='Evaluate on test set every N epochs (0 disables test evaluation)')
    parser.add_argument('--val_on_testing', action='store_true',
                        help='Use all training data and choose the best model via test RMSE')
    parser.add_argument('--full_traj_percentage', type=float, default=1.0,
                        help='Percentage of trajectories to use in full (0.0 to 1.0)')
    parser.add_argument('--partial_traj_ratio', type=float, default=0.0,
                        help='Ratio of lifetime to observe for partial trajectories (0.0 to < 1.0). 0 means no partial trajectories.')
    parser.add_argument('--seed', type=int, default=83,
                        help='Random seed for train/validation split and trajectory selection')
    parser.add_argument('--rul_cap', type=int, default=None,
                        help='RUL cap/Rmax for benchmark-style labels and evaluation.')
    parser.add_argument('--engine_wise_split', type=lambda x: x.lower() in ('true', '1', 'yes'), 
                        default=False, metavar='BOOL',
                        help='Use engine-wise train/val split (default: True). Set to False for window-level split.')
    
    args = parser.parse_args()
    args.rul_cap = resolve_rul_cap(dataset_id=args.dataset, requested_cap=args.rul_cap)
    
    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Prepare data using the enhanced preprocessing function
    dataset_id = args.dataset
    train_path, test_path, rul_path = get_cmapss_paths(dataset_id)
    
    # When true_rul_weight=1.0, we're doing pure MC learning and don't need extra window length
    # This ensures consistency with mc_algorithm.py results
    effective_n_steps = args.n_steps if args.true_rul_weight < 1.0 else 0
    if args.true_rul_weight >= 1.0 and args.n_steps > 0:
        print(f"Note: true_rul_weight=1.0 (pure MC mode). Setting effective n_steps=0 for data preparation.")
    
    # Set window length to ensure we have enough data for n_steps lookahead
    window_length = args.window_size + effective_n_steps
    
    # Load raw data (not pre-windowed) to enable proper engine-wise split
    train_data, test_data, true_rul, actual_window_length, shift, actual_early_rul, \
    full_traj_pct, partial_ratio, seed = prepare_data(
        train_path=train_path,
        test_path=test_path,
        rul_path=rul_path,
        dataset_id=dataset_id,
        window_length=window_length,
        shift=1,
        early_rul=args.rul_cap,
        full_trajectory_percentage=args.full_traj_percentage,
        partial_trajectory_ratio=args.partial_traj_ratio,
        random_seed=args.seed
    )
    
    if args.engine_wise_split:
        # Proper engine-wise split BEFORE windowing
        engine_ids = train_data[0].unique()
        train_engines, val_engines = train_test_split(engine_ids, test_size=0.2, random_state=args.seed)
        
        print(f"Using ENGINE-WISE split: Training engines: {len(train_engines)}, Validation engines: {len(val_engines)}")
        
        # Determine which engines to use based on full_trajectory_percentage and partial_trajectory_ratio
        num_full_trajectories = int(np.ceil(len(train_engines) * args.full_traj_percentage))
        if num_full_trajectories > 0:
            np.random.seed(args.seed)
            full_trajectory_engines = np.random.choice(train_engines, size=num_full_trajectories, replace=False)
        else:
            full_trajectory_engines = np.array([])
        
        # Process training engines
        X_train_list, y_train_list = [], []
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
            
            # Process this engine's data (TD(n) needs padding for n-step lookahead)
            # Always use piecewise RUL (early_rul) for consistent behavior across all weights
            data_for_machine, targets_for_machine = process_engine_data(
                temp_train_data,
                window_length=actual_window_length,
                shift=1,
                early_rul=actual_early_rul,  # Always use piecewise RUL for consistency
                partial_ratio=partial_ratio_for_engine,
                padding_length=effective_n_steps,  # TD(n) needs padding for lookahead; 0 for pure MC
                target_for_all_timestamps=True  # TD needs all timestamps
            )
            
            X_train_list.append(data_for_machine)
            y_train_list.append(targets_for_machine)
        
        # Process validation engines (always use full trajectories for validation)
        X_val_list, y_val_list = [], []
        for engine_id in val_engines:
            temp_val_data = train_data[train_data[0] == engine_id].drop(columns=[0]).values
            
            data_for_machine, targets_for_machine = process_engine_data(
                temp_val_data,
                window_length=actual_window_length,
                shift=1,
                early_rul=actual_early_rul,  # Always use piecewise RUL for consistency
                partial_ratio=0.0,  # Always use full trajectories for validation
                padding_length=effective_n_steps,  # Match training data padding
                target_for_all_timestamps=True
            )
            
            X_val_list.append(data_for_machine)
            y_val_list.append(targets_for_machine)
        
        # Concatenate all windows from all engines
        if X_train_list:
            X_train = np.concatenate(X_train_list)
            y_train = np.concatenate(y_train_list)
        else:
            print("Warning: No training data generated. Check percentages.")
            X_train = np.array([])
            y_train = np.array([])
        
        if X_val_list:
            X_val = np.concatenate(X_val_list)
            y_val = np.concatenate(y_val_list)
        else:
            print("Warning: No validation data generated.")
            X_val = np.array([])
            y_val = np.array([])
    
    else:
        # Window-level split (process all engines, then split windows randomly)
        print("Using WINDOW-LEVEL split (no engine-wise separation)")
        
        engine_ids = train_data[0].unique()
        num_full_trajectories = int(np.ceil(len(engine_ids) * args.full_traj_percentage))
        if num_full_trajectories > 0:
            np.random.seed(args.seed)
            full_trajectory_engines = np.random.choice(engine_ids, size=num_full_trajectories, replace=False)
        else:
            full_trajectory_engines = np.array([])
        
        X_all_list, y_all_list = [], []
        for engine_id in engine_ids:
            temp_train_data = train_data[train_data[0] == engine_id].drop(columns=[0]).values
            
            # Determine if this is a full or partial trajectory
            if engine_id in full_trajectory_engines:
                partial_ratio_for_engine = 0.0
            else:
                partial_ratio_for_engine = args.partial_traj_ratio
            
            # Skip if partial_ratio is 0 and engine is not in full set
            if partial_ratio_for_engine == 0.0 and engine_id not in full_trajectory_engines:
                continue
            
            # Always use piecewise RUL (early_rul) for consistent behavior across all weights
            data_for_machine, targets_for_machine = process_engine_data(
                temp_train_data,
                window_length=actual_window_length,
                shift=1,
                early_rul=actual_early_rul,  # Always use piecewise RUL for consistency
                partial_ratio=partial_ratio_for_engine,
                padding_length=effective_n_steps,  # Match effective n_steps; 0 for pure MC
                target_for_all_timestamps=True
            )

            X_all_list.append(data_for_machine)
            y_all_list.append(targets_for_machine)
        
        if X_all_list:
            X_all = np.concatenate(X_all_list)
            y_all = np.concatenate(y_all_list)
            X_train, X_val, y_train, y_val = train_test_split(
                X_all, y_all, test_size=0.2, random_state=args.seed
            )
        else:
            print("Warning: No data generated. Check percentages.")
            X_train, X_val, y_train, y_val = np.array([]), np.array([]), np.array([]), np.array([])
    
    print(f"Processed Train Data Shape (after split): {X_train.shape}")
    print(f"Processed Train Targets Shape (after split): {y_train.shape}")
    print(f"Processed Val Data Shape (after split): {X_val.shape}")
    print(f"Processed Val Targets Shape (after split): {y_val.shape}")
    print(f"Test Data Shape: {test_data.shape}")
    print(f"True RUL Shape: {true_rul.shape}")
    
    # Train the TD(n) model with separate validation set
    lambda_str = f"lambda{int(args.lambda_param * 1000):03d}"
    weight_pct = int(max(0.0, min(1.0, args.true_rul_weight)) * 100)
    weight_str = f"w{weight_pct:03d}"
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = (
        f"{run_id}_td_tdn_weighted_lambda_{args.n_steps}_{lambda_str}_{weight_str}_{dataset_id}_"
        f"f{args.full_traj_percentage}_p{args.partial_traj_ratio}_s{args.seed}"
    )
    
    model = train_tdn_weighted_lambda_model(
        X_train,
        y_train,
        val_data=X_val,
        val_targets=y_val,
        n_steps=args.n_steps,
        lambda_param=args.lambda_param,
        model_name=model_name,
        window_size=args.window_size,
        use_oversampling=False,
        gamma=args.gamma,
        true_rul_weight=args.true_rul_weight,
        test_data_df=test_data,
        true_rul=true_rul,
        rul_cap=args.rul_cap,
        test_eval_interval=args.test_eval_interval,
        val_on_testing=args.val_on_testing,
        epochs=args.epochs,
        split_seed=args.seed
    )
    
    # Add CMAPSS-style evaluation (final window per engine)
    print("\n" + "="*60)
    print("LAST-WINDOW EVALUATION (Final Window Per Engine)")
    print("="*60)
    cmapss_metrics = compute_cmapss_style_metrics(model, dataset_id, args.window_size, args.rul_cap)
    if cmapss_metrics:
        print(f"Benchmark RUL cap/Rmax: {cmapss_metrics['rul_cap']}")
        print(f"Benchmark capped RMSE: {cmapss_metrics['rmse']:.4f}")
        print(f"Benchmark capped S-Score: {cmapss_metrics['s_score']:.4f}")
        print(f"Raw NASA RMSE (uncapped reference): {cmapss_metrics['rmse_raw']:.4f}")
        print(f"Raw NASA S-Score (uncapped reference): {cmapss_metrics['s_score_raw']:.4f}")
        print(f"Number of test engines: {cmapss_metrics['num_engines']}")
        print("="*60)

    
    print(f"Weighted TD({args.n_steps})-λ (lambda={args.lambda_param}) with gamma={args.gamma} "
          f"and true_rul_weight={args.true_rul_weight} training completed for dataset {dataset_id}")
    info_path = os.path.join("saved_models", f"{model_name}_info.txt")
    metrics = {}
    if cmapss_metrics:
        metrics = {
            "last_window_rmse": cmapss_metrics["rmse"],
            "last_window_s_score": cmapss_metrics["s_score"],
            "last_window_rmse_raw": cmapss_metrics["rmse_raw"],
            "last_window_s_score_raw": cmapss_metrics["s_score_raw"],
            "rul_cap": cmapss_metrics["rul_cap"],
            "num_engines": cmapss_metrics["num_engines"],
        }
    extra_lines = [
        f"model_name: {model_name}",
        f"dataset: {dataset_id}",
        f"rul_cap: {args.rul_cap}",
        f"best_model_path: saved_models/{model_name}.pth",
    ]
    append_run_info(info_path, args=args, metrics=metrics, extra_lines=extra_lines)
    return model

if __name__ == "__main__":
    print("Running weighted TD(n)-λ algorithm")
    main()
