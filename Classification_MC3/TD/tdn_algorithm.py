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

def train_tdn_model(train_data: np.ndarray, 
                   train_targets: np.ndarray,
                   val_data: np.ndarray = None,
                   val_targets: np.ndarray = None,
                   n_steps: int = 4,
                   batch_size: int = 64,
                   model_name: str = "tdn_model",
                   window_size: int = 30,
                   use_oversampling: bool = False,
                   gamma: float = 0.999,
                   epochs: int = 20,
                   learning_rate: float = 0.001,
                   model_save_path: str = "saved_models"
                   ) -> CNN1D:
    """
    Train a TD(n) model using n-step TD-learning update with linear rewards.
    The training computes the TD error over all sliding windows in each training sequence.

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
      epochs: Number of training epochs.
      learning_rate: Learning rate for the optimizer.
    
    Returns:
      model: Trained CNN1D model.
    """
    os.makedirs(model_save_path, exist_ok=True)
    
    # Use provided validation data or create a split
    if val_data is not None and val_targets is not None:
        train_dataset = RULDataset(train_data, train_targets)
        val_dataset = RULDataset(val_data, val_targets)
    else:
        # Split into training and validation sets (fallback)
        X_train, X_val, y_train, y_val = train_test_split(train_data, train_targets, test_size=0.2, random_state=83)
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
    # Update the device selection to check for MPS if available.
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
            
            # batch_features shape: [batch_size, sequence_length, num_features]
            # batch_targets shape: [batch_size, sequence_length]
            # where sequence_length = window_size + n_steps

            sequence_length = batch_features.size(1)
            batch_size = batch_features.size(0)

            # --- Start Edit 1: Process all valid windows (not just t=0) ---
            # Calculate number of valid windows in the sequence
            num_windows = sequence_length - window_size + 1
            
            # Basic check: Ensure sequence is long enough for the window itself
            if window_size > sequence_length:
                print(f"Warning: sequence_length ({sequence_length}) shorter than window_size ({window_size}). Skipping batch.")
                continue

            optimizer.zero_grad()  # Zero gradients at batch level
            batch_loss = 0.0       # Accumulate loss for this batch
            
            # Process each valid window in the sequence
            for t in range(num_windows):
                current_state = batch_features[:, t:t+window_size, :] # Shape: [batch_size, window_size, features]
                # RUL target corresponds to the end of the current window
                current_rul = batch_targets[:, t+window_size-1] # Shape: [batch_size]

                current_value = model(current_state).squeeze(-1) # Shape: [batch_size]
                # Handle batch size 1 case after squeeze
                if current_value.dim() == 0:
                    current_value = current_value.unsqueeze(0)
                if current_rul.dim() == 0:
                    current_rul = current_rul.unsqueeze(0)

                td_target = torch.empty_like(current_rul, device=device)

                # Process each sample in the batch individually to determine its TD target
                for i in range(batch_size):
                    temp_rul = current_rul[i].item() # RUL at the end of current window

                    if temp_rul <= 0:
                        # Terminal state
                        td_target[i] = torch.tensor(0.0, dtype=td_target.dtype, device=device)
                        terminal_count += 1
                    else:
                        # Use rounded RUL to determine steps remaining
                        steps_remaining = int(round(temp_rul))
                        # Ensure steps_remaining is at least 1 if temp_rul > 0
                        steps_remaining = max(1, steps_remaining)

                        if steps_remaining < n_steps:
                            # Near-terminal: Failure occurs before n steps.
                            # Target is the sum of discounted rewards until failure (value of terminal state is 0).
                            # Reward = 1 per step. Sum from j=1 to steps_remaining.
                            reward = sum(gamma**(j-1) for j in range(1, steps_remaining + 1))
                            td_target[i] = torch.tensor(float(reward), dtype=td_target.dtype, device=device)
                            near_terminal_count += 1
                        else:
                            # Normal state: RUL >= n_steps. We need V(S_{t+n})
                            next_state_start_index = t + n_steps  # Adjusted for current t
                            next_state_end_index = t + n_steps + window_size

                            # Check if the sequence_length is sufficient to extract S_{t+n}
                            if next_state_end_index <= sequence_length:
                                next_state = batch_features[i, next_state_start_index:next_state_end_index, :].unsqueeze(0)
                                with torch.no_grad():
                                    # Ensure model and next_state are on the same device
                                    next_value = model(next_state.to(device)).squeeze().detach()

                                # Target = Sum of discounted rewards for n steps + discounted value of S_{t+n}
                                reward = sum(gamma**(j-1) for j in range(1, n_steps + 1))
                                td_target[i] = torch.tensor(reward, device=device) + (gamma**n_steps) * next_value
                                normal_count += 1
                            else:
                                # Fallback: Sequence is too short to get S_{t+n}.
                                # Use the near-terminal logic based on RUL as a safe fallback.
                                reward = sum(gamma**(j-1) for j in range(1, steps_remaining + 1))
                                td_target[i] = torch.tensor(float(reward), dtype=td_target.dtype, device=device)
                                near_terminal_count += 1

                # Compute loss for this window
                window_loss = criterion(current_value, td_target)
                batch_loss += window_loss
                
                # Accumulate statistics
                total_td_loss += window_loss.item() * batch_size
                items_processed += batch_size
            
            # Perform a single backward pass and optimization step per batch
            # (aggregating gradients from all windows)
            if num_windows > 0:
                avg_batch_loss = batch_loss / num_windows
                avg_batch_loss.backward()
                optimizer.step()
            # --- End Edit 1 ---
        
        # Calculate average loss per processed item (window)
        avg_td_loss = total_td_loss / max(items_processed, 1)
        
        # Evaluate on validation set (Note: Validation still compares V(S_0) to RUL)
        true_val_error = compute_true_val_error(model, val_dataset, window_size)
        print(f"Epoch [{epoch+1}/{epochs}] TD Loss: {avg_td_loss:.4f}, Val RMSE: {true_val_error:.4f}")
        print(f"State counts - Terminal: {terminal_count}, Near-terminal: {near_terminal_count}, Normal: {normal_count}")
        
        # Save the best model based on validation error.
        if true_val_error < best_val_error:
            best_val_error = true_val_error
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(model_save_path, f"{model_name}.pth"))
            # Save epoch information in a separate file
            with open(os.path.join(model_save_path, f"{model_name}_info.txt"), "w") as f:
                f.write(f"best_epoch: {best_epoch}\n")
                f.write(f"total_epochs: {epochs}\n")
                f.write(f"best_val_rmse: {best_val_error:.6f}\n")
            print(f"Best Model Saved with RMSE: {true_val_error:.4f} at epoch {best_epoch}/{epochs}")
    
    # Load the best model
    try:
        model.load_state_dict(torch.load(os.path.join(model_save_path, f"{model_name}.pth")))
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
        from sklearn.metrics import mean_squared_error
        import numpy as np
        import pandas as pd
        
        train_path, test_path, rul_path = get_cmapss_paths(dataset_id)
        
        # Load data using prepare_data (same as evaluation script)
        # TDRareEventPredictionPreprocessing.prepare_data returns 9 values
        _, test_data, true_rul, _, _, _, _, _, _ = prepare_data(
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
        import traceback
        traceback.print_exc()
        return None

def main():
    """
    Main execution for TD(n) algorithm.
    Uses engine-wise train/validation split and handles partial trajectories via preprocessing.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Train TD(n) model on CMAPSS data.')
    parser.add_argument('--dataset', type=str, default='FD003', 
                        choices=['FD001', 'FD002', 'FD003', 'FD004'],
                        help='Dataset ID to use')
    parser.add_argument('--n_steps', type=int, default=4, 
                        help='Number of steps for TD(n) algorithm')
    parser.add_argument('--window_size', type=int, default=30, 
                        help='Window size for sliding windows')
    parser.add_argument('--gamma', type=float, default=0.995, 
                        help='Discount factor')
    parser.add_argument('--epochs', type=int, default=20, 
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate for optimizer')
    parser.add_argument('--full_traj_percentage', type=float, default=1.0,
                        help='Percentage of trajectories to use in full (0.0 to 1.0)')
    parser.add_argument('--partial_traj_ratio', type=float, default=0.0,
                        help='Ratio of lifetime to observe for partial trajectories (0.0 to < 1.0). 0 means no partial trajectories.')
    parser.add_argument('--seed', type=int, default=83,
                        help='Random seed for train/validation split and trajectory selection')
    parser.add_argument('--model_dir', type=str, default='saved_models',
                        help='Directory to save trained models and info files')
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

    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)
    
    # Prepare data
    dataset_id = args.dataset
    train_path, test_path, rul_path = get_cmapss_paths(dataset_id)
    
    # Set window length to ensure we have enough data for n_steps lookahead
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
                padding_length=args.n_steps,  # TD(n) needs padding for lookahead
                target_for_all_timestamps=True  # TD(n) needs all timestamps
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
    
    # Train the TD(n) model with separate validation set
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = (
        f"{run_id}_td_tdn_{args.n_steps}_{dataset_id}_"
        f"f{args.full_traj_percentage}_p{args.partial_traj_ratio}_s{args.seed}"
    )
    
    model = train_tdn_model(
        X_train, 
        y_train,
        val_data=X_val,
        val_targets=y_val,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        model_name=model_name,
        window_size=args.window_size,
        use_oversampling=False,
        gamma=args.gamma,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        model_save_path=model_dir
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
    
    print(f"TD({args.n_steps}) with gamma={args.gamma} training completed for dataset {dataset_id}")
    info_path = os.path.join(model_dir, f"{model_name}_info.txt")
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
        f"best_model_path: {os.path.join(model_dir, f'{model_name}.pth')}",
    ]
    append_run_info(info_path, args=args, metrics=metrics, extra_lines=extra_lines)
    return model

if __name__ == "__main__":
    print("Running TD(n) algorithm")
    main() 
