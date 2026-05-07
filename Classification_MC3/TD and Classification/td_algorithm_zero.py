#%%
import pdb
import datetime
import torch
import numpy as np
from torch.utils.data import DataLoader
from train import CNN1D, RULDataset
from TDRareEventPredictionPreprocessing import (
    prepare_classification_data, prepare_classification_data_engine_split
)
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix, precision_recall_fscore_support
from oversample_terminal import create_terminal_oversampled_loader  # New import for oversampling
from run_info_utils import append_run_info
from benchmark_utils import compute_benchmark_metrics, infer_dataset_id_from_path, resolve_rul_cap

def compute_classification_metrics(model, X, y_rul, y_class, batch_size=128, rul_cap=None):
    """Evaluate model on classification and RUL tasks."""
    model.eval()
    device = model.device
    all_rul_true, all_rul_pred = [], []
    all_class_true, all_class_pred = [], []
    
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.FloatTensor(X[i:i+batch_size]).to(device)
            yb_rul = y_rul[i:i+batch_size]
            yb_class = y_class[i:i+batch_size]
            
            outputs = model(xb)
            if isinstance(outputs, tuple):
                pred_rul, class_logits = outputs
                pred_class = class_logits.argmax(dim=1).cpu().numpy()
            else:
                # Backwards compatibility - RUL only
                pred_rul = outputs
                pred_class = np.zeros_like(yb_class[:, -1] if yb_class.ndim > 1 else yb_class)  # Handle sequence format
                
            # Extract last values from sequences (matching professor's approach)
            if yb_rul.ndim > 1:
                # Sequence format: use last value from each sequence
                rul_true_batch = yb_rul[:, -1]  # Last RUL value in sequence
                class_true_batch = yb_class[:, -1]  # Last class value in sequence
            else:
                # Single value format (shouldn't happen with our fixes, but for safety)
                rul_true_batch = yb_rul
                class_true_batch = yb_class
                
            # Keep all per-batch outputs 1D. CNN1D squeezes the RUL head, so a
            # one-sample batch becomes a scalar unless we reshape it here.
            rul_true_batch = np.atleast_1d(np.asarray(rul_true_batch)).reshape(-1)
            rul_pred_batch = np.atleast_1d(pred_rul.detach().cpu().numpy()).reshape(-1)
            class_true_batch = np.atleast_1d(np.asarray(class_true_batch)).reshape(-1)
            class_pred_batch = np.atleast_1d(np.asarray(pred_class)).reshape(-1)

            all_rul_true.append(rul_true_batch)
            all_rul_pred.append(rul_pred_batch)
            all_class_true.append(class_true_batch)
            all_class_pred.append(class_pred_batch)
    
    all_rul_true = np.concatenate(all_rul_true)
    all_rul_pred = np.concatenate(all_rul_pred)
    all_class_true = np.concatenate(all_class_true)
    all_class_pred = np.concatenate(all_class_pred)
    
    metric_values = compute_benchmark_metrics(all_rul_true, all_rul_pred, rul_cap)
    rmse = metric_values["rmse"]
    acc = accuracy_score(all_class_true, all_class_pred)
    cm = confusion_matrix(all_class_true, all_class_pred)
    
    # Compute precision, recall, F1-score
    precision, recall, f1, support = precision_recall_fscore_support(
        all_class_true, all_class_pred, average='weighted', zero_division=0
    )
    
    return {
        'rmse': rmse,
        'rmse_raw': metric_values["rmse_raw"],
        'rul_cap': rul_cap,
        'accuracy': acc, 
        'confusion_matrix': cm,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def print_metrics(metrics, prefix=""):
    """Print classification metrics."""
    print(f"{prefix}RUL RMSE: {metrics['rmse']:.4f}")
    print(f"{prefix}Class Accuracy: {metrics['accuracy']:.4f}")
    if 'precision' in metrics:
        print(f"{prefix}Class Precision: {metrics['precision']:.4f}")
        print(f"{prefix}Class Recall: {metrics['recall']:.4f}")
        print(f"{prefix}Class F1-Score: {metrics['f1']:.4f}")
    print(f"{prefix}Confusion Matrix:\n{metrics['confusion_matrix']}")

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
            outputs = model(features)
            if isinstance(outputs, tuple):
                pred, _ = outputs  # Get RUL prediction, ignore classification
            else:
                pred = outputs
            pred = pred.detach().cpu().item()
            
            # Get the true RUL value (matching professor's approach)
            if isinstance(targets, tuple):
                # Classification data: (rul_target_sequence, class_target_sequence)
                rul_target = targets[0]
                true_val = rul_target[-1].item()  # Get last value from sequence
            else:
                # Standard CMAPSS data: sequence of targets
                true_val = targets[-1].item()  # Get last value from sequence
            
            all_preds.append(pred)
            all_true.append(true_val)
    
    rmse = np.sqrt(mean_squared_error(all_true, all_preds))
    return rmse

def train_td_model(train_data: np.ndarray, 
                   train_targets: np.ndarray,
                   train_class_targets: np.ndarray = None,
                   val_data: np.ndarray = None,
                   val_targets: np.ndarray = None,
                   val_class_targets: np.ndarray = None,
                   batch_size: int = 32,
                   model_name: str = "td_model",
                   use_piecewise: bool = True,
                   early_rul: int = 125,
                   window_size: int = 30,
                   stride: int = 1,
                   use_oversampling: bool = True,
                   gamma: float = 0.99,
                   epochs: int = 20,
                   learning_rate: float = 0.001,
                   lambda_rul: float = 1.0,
                   lambda_class: float = 1.0,
                   num_classes: int = 2,
                   print_confusion_matrix: bool = False,
                   model_save_path: str = "saved_models"
                   ) -> CNN1D:
    """
    Train a joint RUL and classification TD model using conventional TD-learning update.
    
    TD targets:
    - For RUL: y^TD_{RUL} = 1 + γV_{RUL}(x_{t+1}), terminal: V_{RUL}(x_T) = 0
    - For class c: y^TD_{c,t} = 0 + γV_c(x_{t+1}), terminal: V_{c'}(x_T) = 1 for failed class c', others = 0
    
    Training loss: λ_rul||V_{RUL}(x_t) - sg(y^TD_{RUL})||² + λ_class * Σ_{c=1}^C ||V_c(x_t) - sg(y^TD_{c})||²

    Parameters:
      train_data: Preprocessed training data with shape (num_samples, window_length, num_features).
      train_targets: Preprocessed RUL targets.
      train_class_targets: Preprocessed classification targets (optional).
      val_data: Preprocessed validation data (optional).
      val_targets: Preprocessed validation RUL targets (optional).
      val_class_targets: Preprocessed validation classification targets (optional).
      batch_size: Training batch size.
      model_name: Used to save the model checkpoint.
      use_piecewise: If True, use piecewise reward functions.
      early_rul: Threshold for RUL in target processing.
      window_size: Length of the sliding window.
      stride: Step size for sliding window. stride=1 means every window (96x overlap), 
              stride=window_size means no overlap (like MC). Default=1 for standard TD.
      use_oversampling: If True, uses oversampling for terminal transitions.
      gamma: Discount factor for the TD update.
      epochs: Number of training epochs.
      learning_rate: Learning rate for optimizer.
      lambda_rul: Weight for RUL loss in combined loss function.
      lambda_class: Weight for classification loss in combined loss function.
      num_classes: Number of classification classes.
      print_confusion_matrix: If True, prints validation confusion matrix during training.
    
    Returns:
      model: Trained CNN1D model.
    """
    os.makedirs(model_save_path, exist_ok=True)
    
    # Determine whether to include classification head/targets
    use_classification = (train_class_targets is not None and lambda_class > 0)

    # Use provided validation data or create a split
    if val_data is not None and val_targets is not None:
        if use_classification and val_class_targets is not None:
            train_dataset = RULDataset(train_data, train_targets, train_class_targets)
            val_dataset = RULDataset(val_data, val_targets, val_class_targets)
        else:
            train_dataset = RULDataset(train_data, train_targets)
            val_dataset = RULDataset(val_data, val_targets)
    else:
        # Split into training and validation sets (fallback)
        if use_classification:
            X_train, X_val, y_train, y_val, y_class_train, y_class_val = train_test_split(
                train_data, train_targets, train_class_targets, test_size=0.2, random_state=83)
            train_dataset = RULDataset(X_train, y_train, y_class_train)
            val_dataset = RULDataset(X_val, y_val, y_class_val)
        else:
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
        
    # Initialize model with classification head only if we are using classification loss
    if use_classification:
        model = CNN1D(input_channels=train_data.shape[2], num_classes=num_classes)
    else:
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
    criterion_rul = torch.nn.MSELoss()
    criterion_class = torch.nn.MSELoss()  # Using MSE for TD targets (continuous values)
    
    best_val_error = np.inf
    
    for epoch in range(epochs):
        model.train()
        total_rul_loss = 0.0
        total_class_loss = 0.0
        num_batches = 0
        terminal_count = 0
        normal_count = 0
        
        for batch_data in train_loader:
            # Handle different return formats from DataLoader
            if use_classification:
                batch_features, (batch_rul_targets, batch_class_targets_batch) = batch_data
                batch_class_targets_batch = batch_class_targets_batch.to(device)
            else:
                batch_features, batch_rul_targets = batch_data
                batch_class_targets_batch = None
            batch_features = batch_features.to(device)
            batch_rul_targets = batch_rul_targets.to(device)
            
            # Ensure batch_targets is at least 2D (matching professor's approach)
            if batch_rul_targets.dim() == 1:
                batch_rul_targets = batch_rul_targets.unsqueeze(1)
            if batch_class_targets_batch is not None and batch_class_targets_batch.dim() == 1:
                batch_class_targets_batch = batch_class_targets_batch.unsqueeze(1)
            
            # Use hierarchical windowing approach with configurable stride
            sequence_length = batch_features.size(1)
            num_windows = sequence_length - window_size + 1
            
            # Iterate over sliding windows with stride (stride=1 means every window, stride=window_size means no overlap)
            # Always include the last window to ensure terminal states are seen
            window_positions = list(range(0, num_windows, stride))
            if (num_windows - 1) not in window_positions and num_windows > 0:
                window_positions.append(num_windows - 1)  # Add last window if not included
            
            for t in window_positions:
                current_state = batch_features[:, t:t+window_size, :]
                # The target corresponds to the last element of the current window
                current_rul = batch_rul_targets[:, t+window_size-1]
                
                batch_size_actual = batch_features.size(0)
                
                # Get current value estimates from the model
                if use_classification:
                    current_rul_pred, current_class_logits = model(current_state)
                    current_rul_pred = current_rul_pred.squeeze()
                    
                    # Handle classification targets (matching professor's approach)
                    current_class = batch_class_targets_batch[:, t+window_size-1]
                else:
                    current_rul_pred = model(current_state).squeeze()
                    current_class_logits = None
                    current_class = None
                
                # Initialize TD targets
                td_rul_target = torch.empty_like(current_rul, device=device)
                if use_classification:
                    td_class_targets = torch.zeros(batch_size_actual, num_classes, device=device)
                
                # Determine terminal and non-terminal transitions.
                terminal_mask = (current_rul == 0)
                non_terminal_mask = ~terminal_mask
                
                # Terminal states
                if torch.any(terminal_mask):
                    terminal_count += torch.sum(terminal_mask).item()
                    # RUL: V_{RUL}(x_T) = 0
                    td_rul_target[terminal_mask] = 0.0
                    
                    # Classification: V_{c'}(x_T) = 1 for failed class c', others = 0
                    if use_classification:
                        terminal_indices = torch.nonzero(terminal_mask).squeeze(-1)
                        if terminal_indices.dim() == 0:
                            terminal_indices = terminal_indices.unsqueeze(0)
                        for idx in terminal_indices:
                            failed_class = current_class[idx].long()
                            td_class_targets[idx, :] = 0.0
                            if 0 <= failed_class < num_classes:  # Ensure valid class index
                                td_class_targets[idx, failed_class] = 1.0
                
                # Non-terminal states (matching professor's approach)
                if torch.any(non_terminal_mask):
                    normal_count += torch.sum(non_terminal_mask).item()
                    next_state = batch_features[non_terminal_mask, t+1:t+1+window_size, :]
                    
                    with torch.no_grad():
                        if use_classification:
                            next_rul_pred, next_class_logits = model(next_state)
                            next_rul_pred = next_rul_pred.detach().squeeze()
                            next_class_pred = next_class_logits.detach()
                        else:
                            next_rul_pred = model(next_state).detach().squeeze()
                            next_class_pred = None
                    
                    if use_piecewise:
                        reward_non_terminal = torch.where(
                            current_rul[non_terminal_mask] > early_rul,
                            torch.tensor(0.0, device=device),
                            torch.tensor(1.0, device=device))
                    else:
                        reward_non_terminal = torch.ones_like(current_rul[non_terminal_mask], device=device)
                    
                    td_rul_target[non_terminal_mask] = reward_non_terminal + gamma * next_rul_pred
                    
                    if use_classification:
                        td_class_targets[non_terminal_mask, :] = gamma * next_class_pred
                
                # Compute losses using stop-gradient (detach) on targets
                rul_loss = criterion_rul(current_rul_pred, td_rul_target.detach())
                
                if use_classification:
                    class_loss = criterion_class(current_class_logits, td_class_targets.detach())
                    # Combined loss with lambda control
                    total_loss = lambda_rul * rul_loss + lambda_class * class_loss
                    total_class_loss += class_loss.item()
                else:
                    total_loss = rul_loss
                
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()
                
                total_rul_loss += rul_loss.item()
                num_batches += 1
                
        avg_rul_loss = total_rul_loss / max(num_batches, 1)
        if use_classification:
            avg_class_loss = total_class_loss / max(num_batches, 1)
        true_val_error = compute_true_val_error(model, val_dataset, window_size)
        
        # Compute validation classification metrics if classification is enabled
        if use_classification and val_class_targets is not None:
            # Get validation data for metrics computation
            if val_data is not None:
                val_metrics = compute_classification_metrics(model, val_data, val_targets, val_class_targets)
                print(f"Epoch [{epoch+1}/{epochs}] RUL TD Loss: {avg_rul_loss:.4f}, Class TD Loss: {avg_class_loss:.4f}")
                print(f"Val RUL RMSE: {true_val_error:.4f}, Val Class Acc: {val_metrics['accuracy']:.4f}, "
                      f"Prec: {val_metrics['precision']:.4f}, Rec: {val_metrics['recall']:.4f}, F1: {val_metrics['f1']:.4f}")
                if print_confusion_matrix:
                    print(f"Val Confusion Matrix:\n{val_metrics['confusion_matrix']}")
                print(f"State counts - Terminal: {terminal_count}, Normal: {normal_count}")
            else:
                print(f"Epoch [{epoch+1}/{epochs}] RUL TD Loss: {avg_rul_loss:.4f}, Class TD Loss: {avg_class_loss:.4f}, Val RMSE: {true_val_error:.4f}")
                print(f"State counts - Terminal: {terminal_count}, Normal: {normal_count}")
        elif use_classification:
            print(f"Epoch [{epoch+1}/{epochs}] RUL TD Loss: {avg_rul_loss:.4f}, Class TD Loss: {avg_class_loss:.4f}, Val RMSE: {true_val_error:.4f}")
            print(f"State counts - Terminal: {terminal_count}, Normal: {normal_count}")
        else:
            print(f"Epoch [{epoch+1}/{epochs}] TD Loss: {avg_rul_loss:.4f}, Val RMSE: {true_val_error:.4f}")
        
        # Save the best model based on validation error.
        if true_val_error < best_val_error:
            best_val_error = true_val_error
            torch.save(model.state_dict(), os.path.join(model_save_path, f"{model_name}.pth"))
            print(f"Best Model Saved with RMSE: {true_val_error:.4f}")
    
    # Load the best model
    try:
        model.load_state_dict(torch.load(os.path.join(model_save_path, f"{model_name}.pth")))
        print(f"Loaded best model with validation RMSE: {best_val_error:.4f}")
    except Exception as e:
        print(f"Error loading best model: {e}")
        print("Using final model instead")
    
    return model

def compute_cmapss_style_metrics(model, test_csv_path, window_size, rul_cap=None):
    """
    Compute CMAPSS-style evaluation metrics using final window per engine.
    This matches the standard benchmark evaluation used in literature.
    """
    try:
        import pandas as pd
        from sklearn.metrics import mean_squared_error, accuracy_score, precision_recall_fscore_support
        import numpy as np
        
        # Load test CSV
        test_df = pd.read_csv(test_csv_path)
        
        # Get feature columns (T24 to W32)
        all_cols = list(test_df.columns)
        start_idx = all_cols.index('T24')
        end_idx = all_cols.index('W32') + 1
        feature_cols = all_cols[start_idx:end_idx]
        
        # Apply the same scaling as used in prepare_classification_data
        from sklearn.preprocessing import MinMaxScaler
        
        # Load train data to fit scaler (same as prepare_classification_data)
        train_csv_path = test_csv_path.replace('test', 'train')
        train_df = pd.read_csv(train_csv_path)
        
        # Fit scaler on train features and transform test features
        scaler = MinMaxScaler(feature_range=(-1, 1))
        scaler.fit(train_df[feature_cols])
        test_df[feature_cols] = scaler.transform(test_df[feature_cols])
        
        # Process each engine - get final window
        final_windows = []
        final_rul_labels = []
        final_class_labels = []
        
        for engine_id in test_df['id'].unique():
            engine_data = test_df[test_df['id'] == engine_id]
            
            # Get final window
            if len(engine_data) >= window_size:
                final_window = engine_data[feature_cols].iloc[-window_size:].values
                final_rul = engine_data['RUL'].iloc[-1]  # Final RUL
                final_class = engine_data['fm_label'].iloc[-1]  # Final class label
                
                final_windows.append(final_window)
                final_rul_labels.append(final_rul)
                final_class_labels.append(final_class)
        
        if not final_windows:
            print("Warning: No valid final windows found")
            return None
        
        # Convert to arrays
        X_final = np.array(final_windows)
        y_rul_final = np.array(final_rul_labels)
        y_class_final = np.array(final_class_labels)
        
        # Make predictions
        model.eval()
        device = next(model.parameters()).device
        
        with torch.no_grad():
            test_tensor = torch.tensor(X_final, dtype=torch.float32).to(device)
            outputs = model(test_tensor)
            
            if isinstance(outputs, tuple):
                # Joint model
                rul_preds, class_logits = outputs
                class_preds = class_logits.argmax(dim=1).cpu().numpy()
                rul_preds = rul_preds.cpu().numpy().flatten()
            else:
                # RUL-only model
                rul_preds = outputs.cpu().numpy().flatten()
                class_preds = np.zeros_like(y_class_final)  # Dummy for RUL-only
        
        metric_values = compute_benchmark_metrics(y_rul_final, rul_preds, rul_cap)
        
        # Classification metrics (if joint model)
        if isinstance(outputs, tuple):
            accuracy = accuracy_score(y_class_final, class_preds)
            _, _, f1, _ = precision_recall_fscore_support(
                y_class_final, class_preds, average='weighted', zero_division=0
            )
        else:
            accuracy = 0.0
            f1 = 0.0
        
        return {
            'rmse': metric_values['rmse'],
            's_score': metric_values['s_score'],
            'rmse_raw': metric_values['rmse_raw'],
            's_score_raw': metric_values['s_score_raw'],
            'rul_cap': rul_cap,
            'accuracy': accuracy,
            'f1': f1,
            'num_engines': len(final_windows)
        }
        
    except Exception as e:
        print(f"Error in CMAPSS-style evaluation: {e}")
        return None

def main():
    """
    Main execution for TD algorithm with joint RUL and classification training.
    Requires CSV files with classification labels (fm_label column).
    Uses engine-wise train/validation split and handles partial trajectories via preprocessing.
    """
    import argparse

    parser = argparse.ArgumentParser(description='Train TD(0) joint RUL/classification model on CMAPSS data with failure mode labels.')
    parser.add_argument('--dataset', type=str, default='FD003',
                        choices=['FD001', 'FD002', 'FD003', 'FD004'],
                        help='Dataset ID to use (for default paths)')
    parser.add_argument('--train_path', type=str, default='./Data/FD003-train_with_FMlabel.csv',
                        help='Path to training CSV with classification labels')
    parser.add_argument('--test_path', type=str, default='./Data/FD003-test_with_FMlabel.csv',
                        help='Path to test CSV with classification labels')
    parser.add_argument('--window_size', type=int, default=30,
                        help='Sliding window size for feature extraction (input to model)')
    parser.add_argument('--stride', type=int, default=1,
                        help='Stride for sliding windows. stride=1 means every window (max overlap), stride=window_size means no overlap (like MC). Default=1.')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='Discount factor for TD learning')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate for optimizer')
    parser.add_argument('--use_piecewise', type=lambda x: x.lower() in ('true', '1', 'yes'),
                        default=True, metavar='BOOL',
                        help='Use piecewise reward structure (default: True). Set to False for linear.')
    parser.add_argument('--lambda_rul', type=float, default=1,
                        help='Weight for RUL loss in combined loss function')
    parser.add_argument('--lambda_class', type=float, default=5000,
                        help='Weight for classification loss in combined loss function')
    parser.add_argument('--full_traj_percentage', type=float, default=0.5,
                        help='Percentage of trajectories to use in full (0.0 to 1.0)')
    parser.add_argument('--partial_traj_ratio', type=float, default=0.8,
                        help='Ratio of lifetime to observe for partial trajectories (0.0 to < 1.0). 0 means no partial trajectories.')
    parser.add_argument('--seed', type=int, default=83,
                        help='Random seed for train/validation split and trajectory selection')
    parser.add_argument('--model_dir', type=str, default='saved_models',
                        help='Directory to save trained models and info files')
    parser.add_argument('--print_confusion_matrix', action='store_true',
                        help='Print validation confusion matrix during training')
    parser.add_argument('--rul_cap', type=int, default=None,
                        help='RUL cap/Rmax for benchmark-style labels and evaluation.')
    parser.add_argument('--engine_wise_split', type=lambda x: x.lower() in ('true', '1', 'yes'), 
                        default=True, metavar='BOOL',
                        help='Use engine-wise train/val split (default: True). Set to False for window-level split.')

    args = parser.parse_args()
    inferred_dataset_id = infer_dataset_id_from_path(args.train_path, args.test_path) or args.dataset
    args.rul_cap = resolve_rul_cap(dataset_id=inferred_dataset_id, requested_cap=args.rul_cap)

    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)

    # Load classification data from CSV files
    if args.engine_wise_split:
        print("Loading classification data with ENGINE-WISE split...")
        
        # Use engine-wise split for train/val to avoid data leakage
        (X_train, y_train, y_class_train), (X_val, y_val, y_class_val) = prepare_classification_data_engine_split(
            args.train_path, window_length=args.window_size,
            full_trajectory_percentage=args.full_traj_percentage,
            partial_trajectory_ratio=args.partial_traj_ratio,
            random_seed=args.seed,
            val_split=0.2
        )
        
        # Load test data separately (use full data for test)
        (_, _, _), (X_test, y_rul_test, y_class_test) = prepare_classification_data(
            args.train_path, args.test_path, window_length=args.window_size,
            full_trajectory_percentage=1.0,  # Always use full trajectories for test
            partial_trajectory_ratio=0.0,
            random_seed=args.seed)
    else:
        print("Loading classification data with WINDOW-LEVEL split (no engine-wise separation)...")
        
        # Use standard random split (can have data leakage - same engine in train/val)
        (X_train_full, y_train_full, y_class_train_full), (X_test, y_rul_test, y_class_test) = prepare_classification_data(
            args.train_path, args.test_path, window_length=args.window_size,
            full_trajectory_percentage=args.full_traj_percentage,
            partial_trajectory_ratio=args.partial_traj_ratio,
            random_seed=args.seed
        )
        
        # Split train into train/val using standard sklearn split
        X_train, X_val, y_train, y_val, y_class_train, y_class_val = train_test_split(
            X_train_full, y_train_full, y_class_train_full, 
            test_size=0.2, random_state=args.seed
        )
    
    # Clip RUL to match TD pipeline's early RUL cap
    actual_early_rul = args.rul_cap
    y_train = np.minimum(y_train, actual_early_rul)
    y_val = np.minimum(y_val, actual_early_rul)
    y_rul_test = np.minimum(y_rul_test, actual_early_rul)
    
    all_classes = np.unique(np.concatenate([y_class_train.flatten(), y_class_val.flatten()]))
    valid_classes = all_classes[all_classes >= 0]
    num_classes = len(valid_classes)
    processed_train_class_targets = y_class_train  # Track that we have classification data

    print(f"Train Data Shape: {X_train.shape}")
    print(f"Train RUL Targets Shape: {y_train.shape}")
    print(f"Train Class Targets Shape: {y_class_train.shape}")
    print(f"Val Data Shape: {X_val.shape}")
    print(f"Val RUL Targets Shape: {y_val.shape}")
    print(f"Val Class Targets Shape: {y_class_val.shape}")
    print(f"Number of classes: {num_classes}")

    # Set model name based on parameters
    dataset_identifier = f"class_{args.train_path.split('/')[-1].split('-')[0]}"  # Extract dataset from filename
    model_name = (
        f"{run_id}_tdcls_td0_joint_{dataset_identifier}_"
        f"f{args.full_traj_percentage}_p{args.partial_traj_ratio}_s{args.seed}"
    )

    # Train the TD model using the split data
    print("Training TD(0) joint RUL and classification model...")
        
    td_model = train_td_model(
        X_train, y_train,
        train_class_targets=y_class_train,
        val_data=X_val,
        val_targets=y_val,
        val_class_targets=y_class_val,
        batch_size=args.batch_size,
        model_name=model_name,
        use_piecewise=args.use_piecewise,
        early_rul=actual_early_rul, # Use the value determined by prepare_data
        window_size=args.window_size, # Pass the actual window size used by the model
        stride=args.stride, # Stride for sliding windows
        use_oversampling=False, # Oversampling might interact oddly with TD; keep False for now
        gamma=args.gamma,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        lambda_rul=args.lambda_rul,
        lambda_class=args.lambda_class,
        num_classes=num_classes,
        print_confusion_matrix=args.print_confusion_matrix,
        model_save_path=model_dir
    )

    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_metrics = compute_classification_metrics(td_model, X_test, y_rul_test, y_class_test, rul_cap=actual_early_rul)
    print_metrics(test_metrics, prefix="Test ")
    
    # Add CMAPSS-style evaluation (final window per engine)
    print("\n" + "="*60)
    print("LAST-WINDOW EVALUATION (Final Window Per Engine)")
    print("="*60)
    cmapss_metrics = compute_cmapss_style_metrics(td_model, args.test_path, args.window_size, actual_early_rul)
    if cmapss_metrics:
        print(f"Benchmark RUL cap/Rmax: {cmapss_metrics['rul_cap']}")
        print(f"Benchmark capped RMSE: {cmapss_metrics['rmse']:.4f}")
        print(f"Benchmark capped S-Score: {cmapss_metrics['s_score']:.4f}")
        print(f"Raw RUL RMSE (uncapped reference): {cmapss_metrics['rmse_raw']:.4f}")
        print(f"Raw RUL S-Score (uncapped reference): {cmapss_metrics['s_score_raw']:.4f}")
        print(f"Last-window Classification Accuracy: {cmapss_metrics['accuracy']:.4f}")
        print(f"Last-window Classification F1: {cmapss_metrics['f1']:.4f}")
        print(f"Number of test engines: {cmapss_metrics['num_engines']}")
        print("="*60)
    
    print(f"TD(0) joint training completed with config: {args}")
    info_path = os.path.join(model_dir, f"{model_name}_info.txt")
    metrics = {
        "test_rmse": test_metrics["rmse"],
        "test_accuracy": test_metrics["accuracy"],
        "test_f1": test_metrics["f1"],
    }
    if cmapss_metrics:
        metrics.update(
            {
                "last_window_rmse": cmapss_metrics["rmse"],
                "last_window_s_score": cmapss_metrics["s_score"],
                "last_window_rmse_raw": cmapss_metrics["rmse_raw"],
                "last_window_s_score_raw": cmapss_metrics["s_score_raw"],
                "rul_cap": cmapss_metrics["rul_cap"],
                "last_window_accuracy": cmapss_metrics["accuracy"],
                "last_window_f1": cmapss_metrics["f1"],
                "num_engines": cmapss_metrics["num_engines"],
            }
        )
    extra_lines = [
        f"model_name: {model_name}",
        f"dataset: {args.dataset}",
        f"rul_cap: {args.rul_cap}",
        f"best_model_path: {os.path.join(model_dir, f'{model_name}.pth')}",
    ]
    append_run_info(info_path, args=args, metrics=metrics, extra_lines=extra_lines)
    
    return td_model

if __name__ == "__main__":
    print("Running TD(0) algorithm with joint RUL/classification training")
    # Seed is handled within main() via argparse
    main() 
