import torch
import datetime
import numpy as np
from torch.utils.data import DataLoader
from train import CNN1D, RULDataset
from TDRareEventPredictionPreprocessing import prepare_data, process_engine_data
from sklearn.model_selection import train_test_split
import os
from sklearn.metrics import mean_squared_error
from oversample_terminal import create_terminal_oversampled_loader
from run_info_utils import append_run_info
from cmapss_paths import get_cmapss_paths
from plot_utils import compute_s_score
from benchmark_utils import compute_benchmark_metrics, resolve_rul_cap

def compute_true_val_error(model, val_dataset, window_size):
    """Compute RMSE for validation - same as original implementation"""
    model.eval()
    all_preds = []
    all_true = []
    
    with torch.no_grad():
        for features, targets in val_dataset:
            features = features.unsqueeze(0).to(model.device)
            pred = model(features).detach().cpu().item()
            true_val = targets[-1].item()
            
            all_preds.append(pred)
            all_true.append(true_val)
    
    rmse = np.sqrt(mean_squared_error(all_true, all_preds))
    return rmse

def train_td_lambda_batched(train_data: np.ndarray, 
                   train_targets: np.ndarray,
                   val_data: np.ndarray = None,
                   val_targets: np.ndarray = None,
                   lambda_param: float = 0.8,
                   n_steps: int = 5,
                   batch_size: int = 64,
                   model_name: str = "td_lambda_batched",
                   window_size: int = 30,
                   use_oversampling: bool = False,
                   gamma: float = 0.999,
                   epochs: int = 20,
                   learning_rate: float = 0.0001
                   ) -> CNN1D:
    """
    Train a TD(λ) model using batched tensor operations to improve efficiency.
    """
    os.makedirs("saved_models", exist_ok=True)
    
    # Dataset preparation - same as original implementation
    if val_data is not None and val_targets is not None:
        train_dataset = RULDataset(train_data, train_targets)
        val_dataset = RULDataset(val_data, val_targets)
    else:
        X_train, X_val, y_train, y_val = train_test_split(train_data, train_targets, test_size=0.2, random_state=83)
        train_dataset = RULDataset(X_train, y_train)
        val_dataset = RULDataset(X_val, y_val)
    
    if use_oversampling:
        train_loader = create_terminal_oversampled_loader(
            train_dataset, terminal_threshold=10.0, 
            oversample_multiplier=5.0, batch_size=batch_size
        )
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Model initialization
    model = CNN1D(input_channels=train_data.shape[2])
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.MSELoss()
    
    best_val_error = np.inf
    best_epoch = 0
    
    # Pre-compute lambda weights for all k values from 1 to n_steps
    lambda_weights = torch.tensor(
        [(1 - lambda_param) * (lambda_param ** (k - 1)) for k in range(1, n_steps + 1)],
        device=device
    )
    
    # Pre-compute discounted reward sums (keep this for efficiency when k <= n_steps)
    gamma_powers = torch.tensor([gamma**(j-1) for j in range(1, n_steps + 1)], device=device)
    reward_sums = torch.zeros(n_steps + 1, device=device)
    for k_ in range(1, n_steps + 1):
        reward_sums[k_] = torch.sum(gamma_powers[:k_])

    # Helper function to get reward sum dynamically OR from precomputed tensor
    def get_dynamic_reward_sum(num_steps, gamma_val):
        if num_steps <= 0:
            return 0.0
        # Simple dynamic calculation
        return sum(gamma_val**(j-1) for j in range(1, int(num_steps) + 1))

    for epoch in range(epochs):
        model.train()
        total_td_loss = 0.0
        items_processed = 0
        terminal_count = 0
        near_terminal_count = 0
        normal_count = 0
        
        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            
            sequence_length = batch_features.size(1)
            batch_size = batch_features.size(0)
            
            # Calculate number of valid windows
            num_windows = sequence_length - window_size + 1
            
            if window_size > sequence_length:
                print(f"Warning: sequence_length ({sequence_length}) shorter than window_size ({window_size}). Skipping batch.")
                continue
                
            optimizer.zero_grad()
            batch_loss = 0.0
            
            # Process each window
            for t in range(num_windows):
                # Get current state and RUL
                current_state = batch_features[:, t:t+window_size, :]
                current_rul = batch_targets[:, t+window_size-1]
                
                # Get current value estimate
                current_value = model(current_state).squeeze(-1)
                if current_value.dim() == 0:
                    current_value = current_value.unsqueeze(0)
                if current_rul.dim() == 0:
                    current_rul = current_rul.unsqueeze(0)
                
                # Create masks for different states
                terminal_mask = (current_rul <= 0)
                non_terminal_mask = ~terminal_mask
                
                # Initialize targets and weights
                td_lambda_target = torch.zeros_like(current_rul)
                lambda_weights_sum = torch.zeros_like(current_rul)
                
                # Set terminal targets to 0
                td_lambda_target[terminal_mask] = 0.0
                lambda_weights_sum[terminal_mask] = 1.0
                terminal_count += torch.sum(terminal_mask).item()
                
                if torch.any(non_terminal_mask):
                    # Process non-terminal states
                    # Round RUL to get steps_remaining
                    steps_remaining = torch.round(current_rul[non_terminal_mask]).long()
                    steps_remaining = torch.clamp(steps_remaining, min=1)  # Ensure at least 1
                    
                    # Precompute all possible next states efficiently
                    next_states_list = []
                    valid_k_mask_list = []
                    
                    # Get indices of non-terminal samples
                    non_terminal_indices = torch.nonzero(non_terminal_mask).squeeze(-1)
                    
                    # Create a tensor to store all TD-λ targets
                    batch_td_targets = torch.zeros_like(current_rul)
                    batch_weight_sums = torch.zeros_like(current_rul)
                    
                    # For each non-terminal sample, compute their TD-λ target
                    for idx in non_terminal_indices:
                        sr = steps_remaining[non_terminal_indices == idx].item()
                        effective_n = min(n_steps, sr, sequence_length - (t + window_size))
                        sample_target = 0.0
                        sample_weights = 0.0

                        for k in range(1, effective_n + 1):
                            lambda_weight = lambda_weights[k-1]
                            sample_weights += lambda_weight

                            if k >= sr:
                                # Terminal/Near-terminal case: use actual sr steps
                                # reward_k_ge_sr = get_dynamic_reward_sum(sr, gamma) # Use dynamic sum
                                # Correction: For k>=sr, the relevant horizon IS sr.
                                # Use dynamic sum to be safe, although reward_sums[sr] might be ok if sr <= n_steps
                                reward_k_ge_sr = get_dynamic_reward_sum(sr, gamma)
                                sample_target += lambda_weight * reward_k_ge_sr
                                near_terminal_count += 1
                            else:
                                # Non-terminal case: bootstrapped value
                                next_state_idx = t + k
                                next_state_end = t + k + window_size

                                if next_state_end <= sequence_length:
                                    next_state = batch_features[idx, next_state_idx:next_state_end, :].unsqueeze(0)
                                    with torch.no_grad():
                                        next_value = model(next_state).squeeze().detach()
                                    
                                    # Use precomputed sum up to k steps (since k < sr and k <= effective_n <= n_steps)
                                    reward_k_lt_sr = reward_sums[k]
                                    sample_target += lambda_weight * (reward_k_lt_sr + (gamma**k) * next_value)
                                    normal_count += 1
                                else:
                                    # Sequence too short: use actual sr steps remaining
                                    reward_seq_short = get_dynamic_reward_sum(sr, gamma) # Use dynamic sum
                                    sample_target += lambda_weight * reward_seq_short
                                    near_terminal_count += 1

                        # Handle remaining returns for λ close to 1
                        if lambda_param < 0.999 and effective_n < sr:
                            remainder_weight = lambda_param ** effective_n * lambda_param / (1 - lambda_param)
                            sample_weights += remainder_weight
                            # Use dynamic sum for the full sr horizon
                            reward_remainder = get_dynamic_reward_sum(sr, gamma)
                            sample_target += remainder_weight * reward_remainder

                        # Store the computed target and weight sum
                        batch_td_targets[idx] = sample_target
                        batch_weight_sums[idx] = sample_weights
                    
                    # Normalize targets by lambda weights
                    valid_norm = batch_weight_sums > 0
                    if valid_norm.any():
                        batch_td_targets[valid_norm] /= batch_weight_sums[valid_norm]
                    
                    # Copy normalized targets to main target tensor
                    td_lambda_target[non_terminal_mask] = batch_td_targets[non_terminal_mask]
                
                # Compute loss for this window
                window_loss = criterion(current_value, td_lambda_target)
                batch_loss += window_loss
                
                # Accumulate statistics
                total_td_loss += window_loss.item() * batch_size
                items_processed += batch_size
            
            # Perform backprop for the batch
            if num_windows > 0:
                avg_batch_loss = batch_loss / num_windows
                avg_batch_loss.backward()
                optimizer.step()
        
        # Calculate average loss
        avg_td_loss = total_td_loss / max(items_processed, 1)
        
        # Evaluate on validation set
        true_val_error = compute_true_val_error(model, val_dataset, window_size)
        print(f"Epoch [{epoch+1}/{epochs}] TD Loss: {avg_td_loss:.4f}, Val RMSE: {true_val_error:.4f}")
        print(f"State counts - Terminal: {terminal_count}, Near-terminal: {near_terminal_count}, Normal: {normal_count}")
        
        # Save best model
        if true_val_error < best_val_error:
            best_val_error = true_val_error
            best_epoch = epoch + 1
            torch.save(model.state_dict(), f"saved_models/{model_name}.pth")
            with open(f"saved_models/{model_name}_info.txt", "w") as f:
                f.write(f"best_epoch: {best_epoch}\n")
                f.write(f"total_epochs: {epochs}\n")
                f.write(f"best_val_rmse: {best_val_error:.6f}\n")
            print(f"Best Model Saved with RMSE: {true_val_error:.4f} at epoch {best_epoch}/{epochs}")
    
    # Load best model
    try:
        model.load_state_dict(torch.load(f"saved_models/{model_name}.pth"))
        print(f"Loaded best model with validation RMSE: {best_val_error:.4f} from epoch {best_epoch}/{epochs}")
    except Exception as e:
        print(f"Error loading best model: {e}")
        print("Using final model instead")
    
    return model

def compute_cmapss_style_metrics(model, dataset_id, window_size, rul_cap=None):
    """
    Compute CMAPSS-style evaluation metrics using final window per engine.
    This matches the standard benchmark evaluation used in literature.
    For RUL-only models using standard CMAPSS .txt files.
    """
    try:
        from TDRareEventPredictionPreprocessing import prepare_data
        import numpy as np
        import pandas as pd
        
        train_path, test_path, rul_path = get_cmapss_paths(dataset_id)
        
        # Load data using prepare_data (same as evaluation script)
        # TDRareEventPredictionPreprocessing.prepare_data returns 9 values
        _, test_data, true_rul, actual_window_length, _, _, _, _, _ = prepare_data(
            train_path, test_path, rul_path, dataset_id, early_rul=rul_cap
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
        return None

def main():
    """
    Main execution for batched TD(λ) algorithm.
    Uses engine-wise train/validation split and handles partial trajectories via preprocessing.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Train batched TD(λ) model on CMAPSS data.')
    parser.add_argument('--dataset', type=str, default='FD001',
                        choices=['FD001', 'FD002', 'FD003', 'FD004'],
                        help='Dataset ID to use')
    parser.add_argument('--lambda', type=float, dest='lambda_param', default=0.8, 
                        help='Lambda parameter for TD(λ)')
    parser.add_argument('--n_steps', type=int, default=4, 
                        help='Maximum number of steps for TD(λ) computation')
    parser.add_argument('--window_size', type=int, default=30, 
                        help='Window size for sliding windows')
    parser.add_argument('--gamma', type=float, default=0.995, 
                        help='Discount factor')
    parser.add_argument('--epochs', type=int, default=20, 
                        help='Number of training epochs')
    parser.add_argument('--full_traj_percentage', type=float, default=1.0,
                        help='Percentage of trajectories to use in full (0.0 to 1.0)')
    parser.add_argument('--partial_traj_ratio', type=float, default=0.0,
                        help='Ratio of lifetime to observe for partial trajectories (0.0 to < 1.0). 0 means no partial trajectories.')
    parser.add_argument('--seed', type=int, default=83,
                        help='Random seed for train/validation split and trajectory selection')
    parser.add_argument('--rul_cap', type=int, default=None,
                        help='RUL cap/Rmax for benchmark-style labels and evaluation.')
    parser.add_argument('--engine_wise_split', type=lambda x: x.lower() in ('true', '1', 'yes'), 
                        default=True, metavar='BOOL',
                        help='Use engine-wise train/val split (default: True). Set to False for window-level split.')
    
    args = parser.parse_args()
    args.rul_cap = resolve_rul_cap(dataset_id=args.dataset, requested_cap=args.rul_cap)
    
    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Data preparation
    dataset_id = args.dataset
    train_path, test_path, rul_path = get_cmapss_paths(dataset_id)
    
    window_length = args.window_size + args.n_steps
    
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
            
            # Process this engine's data with padding
            data_for_machine, targets_for_machine = process_engine_data(
                temp_train_data,
                window_length=actual_window_length,
                shift=1,
                early_rul=actual_early_rul,  # Use piecewise RUL for consistency
                partial_ratio=partial_ratio_for_engine,
                padding_length=args.n_steps,  # TD(λ) needs padding for lookahead
                target_for_all_timestamps=True  # TD(λ) needs all timestamps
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
                early_rul=actual_early_rul,  # Use piecewise RUL for consistency
                partial_ratio=0.0,  # Always use full trajectories for validation
                padding_length=args.n_steps,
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
            
            data_for_machine, targets_for_machine = process_engine_data(
                temp_train_data,
                window_length=actual_window_length,
                shift=1,
                early_rul=actual_early_rul,  # Use piecewise RUL for consistency
                partial_ratio=partial_ratio_for_engine,
                padding_length=args.n_steps,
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
    
    # Model name
    lambda_str = f"lambda{int(args.lambda_param * 1000):03d}"
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = (
        f"{run_id}_td_td_lambda_batched_n{args.n_steps}_{lambda_str}_{dataset_id}_"
        f"f{args.full_traj_percentage}_p{args.partial_traj_ratio}_s{args.seed}"
    )
    
    # Train model
    model = train_td_lambda_batched(
        X_train, 
        y_train,
        val_data=X_val,
        val_targets=y_val,
        lambda_param=args.lambda_param,
        n_steps=args.n_steps,
        model_name=model_name,
        window_size=args.window_size,
        use_oversampling=False,
        gamma=args.gamma,
        epochs=args.epochs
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
    
    print(f"Batched TD(λ={args.lambda_param}) with gamma={args.gamma} training completed for dataset {dataset_id}")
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
    print("Running batched TD(λ) algorithm")
    main() 
