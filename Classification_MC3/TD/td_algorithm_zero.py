#%%
import pdb
import datetime
import torch
import numpy as np
from torch.utils.data import DataLoader
from train import CNN1D, RULDataset
from TDRareEventPredictionPreprocessing import prepare_data, process_engine_data, process_test_data
from sklearn.model_selection import train_test_split
import os
from sklearn.metrics import mean_squared_error
from oversample_terminal import create_terminal_oversampled_loader  # New import for oversampling
from run_info_utils import append_run_info
from cmapss_paths import get_cmapss_paths
from plot_utils import compute_s_score
from benchmark_utils import compute_benchmark_metrics, resolve_rul_cap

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
            true_val = targets[-1].item()
            
            all_preds.append(pred)
            all_true.append(true_val)
    
    rmse = np.sqrt(mean_squared_error(all_true, all_preds))
    return rmse

def train_td_model(train_data: np.ndarray, 
                   train_targets: np.ndarray,
                   val_data: np.ndarray = None,
                   val_targets: np.ndarray = None,
                   batch_size: int = 32,
                   model_name: str = "td_model",
                   use_piecewise: bool = True,
                   early_rul: int = 125,
                   window_size: int = 30,
                   use_oversampling: bool = True,
                   gamma: float = 0.99,
                   epochs: int = 20,
                   learning_rate: float = 0.001,
                   model_save_path: str = "saved_models"
                   ) -> CNN1D:
    """
    Train a TD model (either Piecewise or Linear) using a conventional TD-learning update.
    The training computes the TD error over all sliding windows in each training sequence.
    
    Updates are performed at the batch level (accumulating gradients across all windows)
    to prevent gradient explosion.

    Parameters:
      train_data: Preprocessed training data with shape (num_samples, window_length, num_features).
      train_targets: Preprocessed RUL targets.
      val_data: Preprocessed validation data (optional).
      val_targets: Preprocessed validation targets (optional).
      batch_size: Training batch size.
      model_name: Used to save the model checkpoint.
      use_piecewise: If True, use piecewise reward functions.
      early_rul: Threshold for RUL in target processing.
      window_size: Length of the sliding window.
      use_oversampling: If True, uses oversampling for terminal transitions.
      gamma: Discount factor for the TD update.
      epochs: Number of training epochs.
      learning_rate: Learning rate for the optimizer (default: 0.0001).
    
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
        num_batches = 0
        
        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            
            # Ensure batch_targets is at least 2D.
            if batch_targets.dim() == 1:
                batch_targets = batch_targets.unsqueeze(1)
            
            sequence_length = batch_features.size(1)
            num_windows = sequence_length - window_size + 1
            
            # Iterate over each sliding window within the sequence.
            for t in range(num_windows):
                current_state = batch_features[:, t:t+window_size, :]
                # The target corresponds to the last element of the current window.
                current_rul = batch_targets[:, t+window_size-1]
                
                current_value = model(current_state).squeeze()
                # Handle batch size 1 case after squeeze
                if current_value.dim() == 0:
                    current_value = current_value.unsqueeze(0)
                if current_rul.dim() == 0:
                    current_rul = current_rul.unsqueeze(0)
                
                td_target = torch.empty_like(current_rul, device=device)
                
                # Determine terminal and non-terminal transitions.
                terminal_mask = (current_rul == 0)
                non_terminal_mask = ~terminal_mask
                td_target[terminal_mask] = 0.0
                
                if torch.any(non_terminal_mask):
                    next_state = batch_features[non_terminal_mask, t+1:t+1+window_size, :]
                    next_value = model(next_state).detach().squeeze()
                    
                    if use_piecewise:
                        reward_non_terminal = torch.where(
                            current_rul[non_terminal_mask] > early_rul,
                            torch.tensor(0.0, device=device),
                            torch.tensor(1.0, device=device))
                    else:
                        reward_non_terminal = torch.ones_like(current_rul[non_terminal_mask], device=device)
                    
                    td_target[non_terminal_mask] = reward_non_terminal + gamma * next_value
                
                # Update after each window (original behavior)
                loss = criterion(current_value, td_target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_td_loss += loss.item()
                num_batches += 1
                
        avg_td_loss = total_td_loss / max(num_batches, 1)
        true_val_error = compute_true_val_error(model, val_dataset, window_size)
        print(f"Epoch [{epoch+1}/{epochs}] TD Loss: {avg_td_loss:.4f}, Val RMSE: {true_val_error:.4f}")
        
        # Save the best model based on validation error.
        if true_val_error < best_val_error:
            best_val_error = true_val_error
            best_epoch = epoch + 1
            torch.save(model.state_dict(), os.path.join(model_save_path, f"{model_name}.pth"))
            print(f"Best Model Saved with RMSE: {true_val_error:.4f}")
            info_path = os.path.join(model_save_path, f"{model_name}_info.txt")
            try:
                with open(info_path, "w") as f:
                    f.write(f"best_epoch: {best_epoch}\n")
                    f.write(f"total_epochs: {epochs}\n")
                    f.write(f"best_val_rmse: {best_val_error:.6f}\n")
            except Exception as e:
                print(f"Warning: Could not save epoch info to {info_path}: {e}")
    
    # Load the best model
    try:
        model.load_state_dict(torch.load(os.path.join(model_save_path, f"{model_name}.pth")))
        print(f"Loaded best model with validation RMSE: {best_val_error:.4f}")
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
    Main execution for TD algorithm.
    Uses engine-wise train/validation split and handles partial trajectories via preprocessing.
    """
    import argparse

    parser = argparse.ArgumentParser(description='Train TD(0) model on CMAPSS data with options for partial trajectories.')
    parser.add_argument('--dataset', type=str, default='FD003',
                        choices=['FD001', 'FD002', 'FD003', 'FD004'],
                        help='Dataset ID to use')
    parser.add_argument('--window_size', type=int, default=30,
                        help='Sliding window size for feature extraction (input to model)')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='Discount factor for TD learning')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate for optimizer')
    parser.add_argument('--use_piecewise', type=lambda x: x.lower() in ('true', '1', 'yes'),
                        default=True, metavar='BOOL',
                        help='Use piecewise reward structure (default: True). Set to False for linear.')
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
                        default=True, metavar='BOOL',
                        help='Use engine-wise train/val split (default: True). Set to False for window-level split.')

    args = parser.parse_args()
    args.rul_cap = resolve_rul_cap(dataset_id=args.dataset, requested_cap=args.rul_cap)

    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)

    # Prepare data using the enhanced preprocessing function
    dataset_id = args.dataset
    train_path, test_path, rul_path = get_cmapss_paths(dataset_id)

    # Load raw data (not pre-windowed) to enable proper engine-wise split
    train_data, test_data, true_rul, actual_window_length, shift, actual_early_rul, \
    full_traj_pct, partial_ratio, seed = prepare_data(
        train_path=train_path,
        test_path=test_path,
        rul_path=rul_path,
        dataset_id=dataset_id,
        window_length=args.window_size,
        shift=1,
        early_rul=args.rul_cap if args.use_piecewise else None,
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
            
            # Process this engine's data
            data_for_machine, targets_for_machine = process_engine_data(
                temp_train_data,
                window_length=actual_window_length,
                shift=1,
                early_rul=actual_early_rul if args.use_piecewise else None,
                partial_ratio=partial_ratio_for_engine,
                padding_length=0,  # TD(0) doesn't need padding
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
                early_rul=actual_early_rul if args.use_piecewise else None,
                partial_ratio=0.0,  # Always use full trajectories for validation
                padding_length=0,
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
                early_rul=actual_early_rul if args.use_piecewise else None,
                partial_ratio=partial_ratio_for_engine,
                padding_length=0,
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


    # Set model name based on parameters
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = (
        f"{run_id}_td_td0_{dataset_id}_f{args.full_traj_percentage}_"
        f"p{args.partial_traj_ratio}_s{args.seed}"
    )

    # Train the TD model using the split data
    td_model = train_td_model(
        X_train, y_train,
        val_data=X_val,
        val_targets=y_val,
        model_name=model_name,
        use_piecewise=args.use_piecewise,
        early_rul=actual_early_rul, # Use the value determined by prepare_data
        window_size=args.window_size, # Pass the actual window size used by the model
        use_oversampling=False, # Oversampling might interact oddly with TD; keep False for now
        gamma=args.gamma,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        model_save_path=model_dir
    )

    # Add CMAPSS-style evaluation (final window per engine)
    print("\n" + "="*60)
    print("LAST-WINDOW EVALUATION (Final Window Per Engine)")
    print("="*60)
    cmapss_metrics = compute_cmapss_style_metrics(td_model, dataset_id, args.window_size, args.rul_cap)
    if cmapss_metrics:
        print(f"Benchmark RUL cap/Rmax: {cmapss_metrics['rul_cap']}")
        print(f"Benchmark capped RMSE: {cmapss_metrics['rmse']:.4f}")
        print(f"Benchmark capped S-Score: {cmapss_metrics['s_score']:.4f}")
        print(f"Raw NASA RMSE (uncapped reference): {cmapss_metrics['rmse_raw']:.4f}")
        print(f"Raw NASA S-Score (uncapped reference): {cmapss_metrics['s_score_raw']:.4f}")
        print(f"Number of test engines: {cmapss_metrics['num_engines']}")
        print("="*60)
    
    print(f"TD(0) training completed for dataset {dataset_id} with config: {args}")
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
    return td_model

if __name__ == "__main__":
    print("Running TD algorithm main()")
    # Seed is handled within main() via argparse
    main() 
