#%%
import pdb
import datetime
import torch
import numpy as np
import os
from torch.utils.data import DataLoader
from train import CNN1D, RULDataset
from TDRareEventPredictionPreprocessing import (
    prepare_data, process_engine_data, process_test_data,
    prepare_classification_data, prepare_classification_data_engine_split
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix, precision_recall_fscore_support
from oversample_terminal import create_terminal_oversampled_loader
from tqdm import tqdm
from run_info_utils import append_run_info
from cmapss_paths import get_cmapss_paths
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
                
            # Keep all per-batch arrays 1D so np.concatenate never mixes scalars and vectors.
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
            
            # Get the true RUL value
            if isinstance(targets, tuple):
                # Classification data: (rul_target, class_target)
                rul_target = targets[0]
            else:
                # Standard data
                rul_target = targets
            
            # Handle both scalar and sequence targets
            if rul_target.dim() == 0:
                # Scalar target (MC case - already extracted last value)
                true_val = rul_target.item()
            else:
                # Sequence target (TD case - need to get last value)
                true_val = rul_target[-1].item() if rul_target.size(0) > 0 else rul_target.item()
            
            all_preds.append(pred)
            all_true.append(true_val)
    
    rmse = np.sqrt(mean_squared_error(all_true, all_preds))
    return rmse

def train_mc_model(train_data: np.ndarray, 
                   train_targets: np.ndarray,
                   train_class_targets: np.ndarray = None,
                   val_data: np.ndarray = None,
                   val_targets: np.ndarray = None,
                   val_class_targets: np.ndarray = None,
                   batch_size: int = 32,
                   model_name: str = "mc_model",
                   use_piecewise: bool = True,
                   early_rul: int = 125,
                   window_size: int = 30,
                   use_oversampling: bool = True,
                   epochs: int = 20,
                   learning_rate: float = 0.001,
                   lambda_rul: float = 1.0,
                   lambda_class: float = 1.0,
                   num_classes: int = 2,
                   print_confusion_matrix: bool = False,
                   train_rul_mc_mask: np.ndarray = None,
                   val_rul_mc_mask: np.ndarray = None,
                   model_save_path: str = "saved_models",
                   ) -> CNN1D:
    """
    Train a joint RUL and classification Monte Carlo (supervised) model.
    
    Training uses standard supervised learning:
    - For RUL: MSE loss between predicted and true RUL values
    - For classification: MSE loss on one-hot encoded class labels (for fair comparison with TD)
    
    Training loss: λ_rul * MSE(RUL_pred, RUL_true) + λ_class * MSE(class_pred, class_onehot)

    Parameters:
      train_data: Preprocessed training data with shape (num_samples, window_length, num_features).
      train_targets: Preprocessed RUL targets.
      train_class_targets: Preprocessed classification targets (optional).
      val_data: Preprocessed validation data (optional).
      val_targets: Preprocessed validation RUL targets (optional).
      val_class_targets: Preprocessed validation classification targets (optional).
      batch_size: Training batch size.
      model_name: Used to save the model checkpoint.
      use_piecewise: If True, use piecewise RUL (kept for compatibility, applied to targets).
      early_rul: Threshold for RUL capping in target processing.
      window_size: Length of the sliding window (kept for compatibility).
      use_oversampling: If True, uses oversampling for terminal transitions.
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

    # Extract last values from sequences for MC training
    # MC uses direct supervision on final RUL and class labels
    if train_targets.ndim > 1:
        train_targets_mc = train_targets[:, -1]  # Last RUL in sequence
    else:
        train_targets_mc = train_targets
        
    if use_classification and train_class_targets is not None:
        if train_class_targets.ndim > 1:
            train_class_targets_mc = train_class_targets[:, -1]  # Last class in sequence
        else:
            train_class_targets_mc = train_class_targets

    if train_rul_mc_mask is not None:
        if train_rul_mc_mask.ndim > 1:
            train_rul_mc_mask_mc = train_rul_mc_mask[:, -1]
        else:
            train_rul_mc_mask_mc = train_rul_mc_mask
    else:
        train_rul_mc_mask_mc = None
    
    # Process validation data similarly
    if val_data is not None and val_targets is not None:
        if val_targets.ndim > 1:
            val_targets_mc = val_targets[:, -1]
        else:
            val_targets_mc = val_targets
            
        if use_classification and val_class_targets is not None:
            if val_class_targets.ndim > 1:
                val_class_targets_mc = val_class_targets[:, -1]
            else:
                val_class_targets_mc = val_class_targets
        else:
            val_class_targets_mc = None
    else:
        val_targets_mc = None
        val_class_targets_mc = None

    if val_rul_mc_mask is not None:
        if val_rul_mc_mask.ndim > 1:
            val_rul_mc_mask_mc = val_rul_mc_mask[:, -1]
        else:
            val_rul_mc_mask_mc = val_rul_mc_mask
    else:
        val_rul_mc_mask_mc = None

    use_rul_mc_mask = train_rul_mc_mask_mc is not None

    # Use provided validation data or create a split
    if val_data is not None and val_targets_mc is not None:
        if use_classification and val_class_targets_mc is not None:
            if use_rul_mc_mask and val_rul_mc_mask_mc is not None:
                train_dataset = RULDataset(
                    train_data, train_targets_mc, train_class_targets_mc, train_rul_mc_mask_mc
                )
                val_dataset = RULDataset(
                    val_data, val_targets_mc, val_class_targets_mc, val_rul_mc_mask_mc
                )
            elif use_rul_mc_mask:
                train_dataset = RULDataset(
                    train_data, train_targets_mc, train_class_targets_mc, train_rul_mc_mask_mc
                )
                val_dataset = RULDataset(val_data, val_targets_mc, val_class_targets_mc)
            else:
                train_dataset = RULDataset(train_data, train_targets_mc, train_class_targets_mc)
                val_dataset = RULDataset(val_data, val_targets_mc, val_class_targets_mc)
        else:
            if use_rul_mc_mask and val_rul_mc_mask_mc is not None:
                train_dataset = RULDataset(train_data, train_targets_mc, rul_mc_mask=train_rul_mc_mask_mc)
                val_dataset = RULDataset(val_data, val_targets_mc, rul_mc_mask=val_rul_mc_mask_mc)
            elif use_rul_mc_mask:
                train_dataset = RULDataset(train_data, train_targets_mc, rul_mc_mask=train_rul_mc_mask_mc)
                val_dataset = RULDataset(val_data, val_targets_mc)
            else:
                train_dataset = RULDataset(train_data, train_targets_mc)
                val_dataset = RULDataset(val_data, val_targets_mc)
    else:
        # Split into training and validation sets (fallback)
        if use_classification:
            if use_rul_mc_mask:
                (
                    X_train,
                    X_val,
                    y_train,
                    y_val,
                    y_class_train,
                    y_class_val,
                    y_mask_train,
                    y_mask_val,
                ) = train_test_split(
                    train_data,
                    train_targets_mc,
                    train_class_targets_mc,
                    train_rul_mc_mask_mc,
                    test_size=0.2,
                    random_state=83,
                )
                train_dataset = RULDataset(X_train, y_train, y_class_train, y_mask_train)
                val_dataset = RULDataset(X_val, y_val, y_class_val, y_mask_val)
            else:
                X_train, X_val, y_train, y_val, y_class_train, y_class_val = train_test_split(
                    train_data, train_targets_mc, train_class_targets_mc, test_size=0.2, random_state=83
                )
                train_dataset = RULDataset(X_train, y_train, y_class_train)
                val_dataset = RULDataset(X_val, y_val, y_class_val)
        else:
            if use_rul_mc_mask:
                X_train, X_val, y_train, y_val, y_mask_train, y_mask_val = train_test_split(
                    train_data, train_targets_mc, train_rul_mc_mask_mc, test_size=0.2, random_state=83
                )
                train_dataset = RULDataset(X_train, y_train, rul_mc_mask=y_mask_train)
                val_dataset = RULDataset(X_val, y_val, rul_mc_mask=y_mask_val)
            else:
                X_train, X_val, y_train, y_val = train_test_split(
                    train_data, train_targets_mc, test_size=0.2, random_state=83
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
    criterion_rul = torch.nn.MSELoss(reduction="none")
    criterion_class = torch.nn.MSELoss()  # Using MSE for fair comparison with TD (on one-hot targets)
    
    best_val_error = np.inf
    best_epoch = 0
    
    # DEBUG: Print dataset info before training
    print(f"\n[DEBUG] Dataset Info:")
    print(f"  Train dataset size: {len(train_dataset)}")
    print(f"  Val dataset size: {len(val_dataset)}")
    if use_classification:
        print(f"  Train class distribution:")
        train_classes_debug = []
        for _, targets in train_dataset:
            if isinstance(targets, tuple):
                train_classes_debug.append(targets[1].item())
            else:
                train_classes_debug.append(targets.item())
        unique_train, counts_train = np.unique(train_classes_debug[:1000], return_counts=True)  # Sample first 1000
        for cls, cnt in zip(unique_train, counts_train):
            print(f"    Class {cls}: {cnt} samples (from first 1000)")
    
    for epoch in range(epochs):
        model.train()
        total_rul_loss = 0.0
        total_class_loss = 0.0
        num_batches = 0
        
        # Add progress bar for training
        train_pbar = tqdm(train_loader, desc=f'Epoch [{epoch+1}/{epochs}] Training', leave=False)
        
        batch_idx = 0
        for batch_data in train_pbar:
            batch_idx += 1
            # Handle different return formats from DataLoader
            if use_classification:
                batch_features, batch_targets = batch_data
                if isinstance(batch_targets, (tuple, list)) and len(batch_targets) == 3:
                    batch_rul_targets, batch_class_targets_batch, batch_rul_mc_mask = batch_targets
                else:
                    batch_rul_targets, batch_class_targets_batch = batch_targets
                    batch_rul_mc_mask = None
                batch_class_targets_batch = batch_class_targets_batch.to(device)
            else:
                batch_features, batch_targets = batch_data
                if isinstance(batch_targets, (tuple, list)) and len(batch_targets) == 2:
                    batch_rul_targets, batch_rul_mc_mask = batch_targets
                else:
                    batch_rul_targets = batch_targets
                    batch_rul_mc_mask = None
                batch_class_targets_batch = None
                
            batch_features = batch_features.to(device)
            batch_rul_targets = batch_rul_targets.to(device)
            if batch_rul_mc_mask is not None:
                batch_rul_mc_mask = batch_rul_mc_mask.to(device)
            
            # Forward pass - Monte Carlo uses direct prediction from each window
            optimizer.zero_grad()
            
            if use_classification:
                rul_pred, class_logits = model(batch_features)
                
                # DEBUG: First batch of first epoch - check predictions before training
                if epoch == 0 and batch_idx == 1:
                    with torch.no_grad():
                        pred_classes = class_logits.argmax(dim=1).cpu().numpy()
                        true_classes = batch_class_targets_batch.cpu().numpy()
                        matches = (pred_classes == true_classes).sum()
                        print(f"\n[DEBUG] First batch BEFORE training:")
                        print(f"  Batch size: {len(pred_classes)}")
                        print(f"  Correct predictions: {matches}/{len(pred_classes)} ({matches/len(pred_classes)*100:.1f}%)")
                        print(f"  Class logits stats: min={class_logits.min().item():.3f}, max={class_logits.max().item():.3f}, mean={class_logits.mean().item():.3f}")
                
                # RUL loss (MSE) - masked when partial trajectories are censored
                rul_losses = criterion_rul(rul_pred, batch_rul_targets)
                if batch_rul_mc_mask is not None:
                    current_mask = batch_rul_mc_mask.float()
                    mask_sum = current_mask.sum()
                    if mask_sum.item() > 0:
                        rul_loss = (rul_losses * current_mask).sum() / mask_sum
                    else:
                        rul_loss = rul_losses.sum() * 0.0
                else:
                    rul_loss = rul_losses.mean()
                
                # Classification loss (MSE on one-hot targets for fair comparison with TD)
                # Convert class labels to one-hot encoding
                batch_size_actual = batch_class_targets_batch.size(0)
                valid_class = (batch_class_targets_batch >= 0) & (batch_class_targets_batch < num_classes)
                if valid_class.any():
                    valid_logits = class_logits[valid_class]
                    valid_targets = batch_class_targets_batch[valid_class]

                    class_targets_onehot = torch.zeros(valid_targets.size(0), num_classes, device=device)
                    class_targets_onehot.scatter_(1, valid_targets.long().unsqueeze(1), 1.0)
                    
                    class_loss = criterion_class(valid_logits, class_targets_onehot)
                    
                    # Combined loss
                    total_loss = lambda_rul * rul_loss + lambda_class * class_loss
                    total_class_loss += class_loss.item()
                else:
                    class_loss = torch.tensor(0.0, device=device)
                    total_loss = rul_loss
                
                total_rul_loss += rul_loss.item()
            else:
                rul_pred = model(batch_features)
                rul_losses = criterion_rul(rul_pred, batch_rul_targets)
                if batch_rul_mc_mask is not None:
                    current_mask = batch_rul_mc_mask.float()
                    mask_sum = current_mask.sum()
                    if mask_sum.item() > 0:
                        rul_loss = (rul_losses * current_mask).sum() / mask_sum
                    else:
                        rul_loss = rul_losses.sum() * 0.0
                else:
                    rul_loss = rul_losses.mean()
                total_loss = rul_loss
                total_rul_loss += rul_loss.item()
            
            # Backward pass and optimization
            total_loss.backward()
            optimizer.step()
            
            num_batches += 1
            
            # Update progress bar with current loss
            if use_classification:
                train_pbar.set_postfix({'rul_loss': f'{rul_loss.item():.4f}', 'class_loss': f'{class_loss.item():.4f}'})
            else:
                train_pbar.set_postfix({'loss': f'{rul_loss.item():.4f}'})
                
        avg_rul_loss = total_rul_loss / max(num_batches, 1)
        if use_classification:
            avg_class_loss = total_class_loss / max(num_batches, 1)
        true_val_error = compute_true_val_error(model, val_dataset, window_size)
        
        # Initialize val_metrics to None
        val_metrics = None
        
        # Compute validation classification metrics if classification is enabled
        if use_classification and val_class_targets_mc is not None:
            # Get validation data for metrics computation
            if val_data is not None:
                # For MC, we need to reshape the extracted scalar targets back to 2D for metrics computation
                # The metrics function expects 2D arrays and will extract the last value
                val_targets_for_metrics = val_targets_mc.reshape(-1, 1)
                val_class_for_metrics = val_class_targets_mc.reshape(-1, 1)
                
                # DEBUG: Print class distribution in validation set
                if epoch == 0:
                    unique_classes, counts = np.unique(val_class_targets_mc, return_counts=True)
                    print(f"\n[DEBUG] Validation class distribution:")
                    for cls, cnt in zip(unique_classes, counts):
                        print(f"  Class {cls}: {cnt} samples ({cnt/len(val_class_targets_mc)*100:.2f}%)")
                
                val_metrics = compute_classification_metrics(model, val_data, val_targets_for_metrics, val_class_for_metrics)
                
                # DEBUG: Print actual predictions vs ground truth for first epoch
                if epoch == 0:
                    print(f"[DEBUG] Sample predictions (first 20):")
                    with torch.no_grad():
                        sample_X = torch.FloatTensor(val_data[:20]).to(device)
                        _, sample_logits = model(sample_X)
                        sample_preds = sample_logits.argmax(dim=1).cpu().numpy()
                        sample_true = val_class_targets_mc[:20]
                        for i in range(20):
                            match_str = 'MATCH' if sample_true[i]==sample_preds[i] else 'MISS'
                            print(f"  Sample {i}: True={sample_true[i]}, Pred={sample_preds[i]}, {match_str}")
                print(f"Epoch [{epoch+1}/{epochs}] RUL Loss: {avg_rul_loss:.4f}, Class Loss: {avg_class_loss:.4f}")
                print(f"Val RUL RMSE: {true_val_error:.4f}, Val Class Acc: {val_metrics['accuracy']:.4f}, "
                      f"Prec: {val_metrics['precision']:.4f}, Rec: {val_metrics['recall']:.4f}, F1: {val_metrics['f1']:.4f}")
                if print_confusion_matrix:
                    print(f"Val Confusion Matrix:\n{val_metrics['confusion_matrix']}")
            else:
                print(f"Epoch [{epoch+1}/{epochs}] RUL Loss: {avg_rul_loss:.4f}, Class Loss: {avg_class_loss:.4f}, Val RMSE: {true_val_error:.4f}")
        elif use_classification:
            print(f"Epoch [{epoch+1}/{epochs}] RUL Loss: {avg_rul_loss:.4f}, Class Loss: {avg_class_loss:.4f}, Val RMSE: {true_val_error:.4f}")
        else:
            print(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_rul_loss:.4f}, Val RMSE: {true_val_error:.4f}")
        
        # Save the best model based on validation error.
        if true_val_error < best_val_error:
            best_val_error = true_val_error
            best_epoch = epoch + 1
            save_path = os.path.join(model_save_path, f"{model_name}.pth")
            info_file_path = os.path.join(model_save_path, f"{model_name}_info.txt")
            
            torch.save(model.state_dict(), save_path)
            print(f"Best Model Saved with RMSE: {true_val_error:.4f}")
            
            # Save epoch info
            try:
                with open(info_file_path, "w") as f:
                    f.write(f"best_epoch: {best_epoch}\n")
                    f.write(f"total_epochs: {epochs}\n")
                    f.write(f"best_val_rmse: {best_val_error:.6f}\n")
                    if val_metrics is not None:
                        f.write(f"val_accuracy: {val_metrics['accuracy']:.6f}\n")
                        f.write(f"val_f1: {val_metrics['f1']:.6f}\n")
            except Exception as e:
                print(f"Warning: Could not save epoch info to {info_file_path}: {e}")
    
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
    Main execution for Monte Carlo (supervised) algorithm with optional classification support.
    Uses engine-wise train/validation split and handles partial trajectories via preprocessing.
    """
    import argparse

    parser = argparse.ArgumentParser(description='Train Monte Carlo model with optional joint RUL/classification on CMAPSS data.')
    parser.add_argument('--dataset', type=str, default='FD003',
                        choices=['FD001', 'FD002', 'FD003', 'FD004'],
                        help='Dataset ID to use')
    parser.add_argument('--train_path', type=str, default='./Data/FD003-train_with_FMlabel.csv',
                        help='Path to training CSV with classification labels (optional)')
    parser.add_argument('--test_path', type=str, default='./Data/FD003-test_with_FMlabel.csv',
                        help='Path to test CSV with classification labels (optional)')
    parser.add_argument('--window_size', type=int, default=30,
                        help='Sliding window size for feature extraction (input to model)')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate for optimizer')
    parser.add_argument('--use_piecewise', action='store_true',
                        help='Use piecewise RUL capping (kept for compatibility)')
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

    args = parser.parse_args()
    inferred_dataset_id = infer_dataset_id_from_path(args.train_path, args.test_path) or args.dataset
    args.rul_cap = resolve_rul_cap(dataset_id=inferred_dataset_id, requested_cap=args.rul_cap)

    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)

    # Decide which data pipeline to use.
    # If classification CSV paths are provided, use classification data regardless of lambda_class.
    if args.train_path is not None and args.test_path is not None:
        print("Loading classification data with engine-wise split...")
        
        # Use engine-wise split for train/val to avoid data leakage
        (
            X_train,
            y_train,
            y_class_train,
            y_rul_mc_mask_train,
        ), (
            X_val,
            y_val,
            y_class_val,
            y_rul_mc_mask_val,
        ) = prepare_classification_data_engine_split(
            args.train_path, window_length=args.window_size,
            full_trajectory_percentage=args.full_traj_percentage,
            partial_trajectory_ratio=args.partial_traj_ratio,
            random_seed=args.seed,
            val_split=0.2,
            return_mc_mask=True,
        )
        
        # Load test data separately (use full data for test)
        (_, _, _), (X_test, y_rul_test, y_class_test) = prepare_classification_data(
            args.train_path, args.test_path, window_length=args.window_size,
            full_trajectory_percentage=1.0,
            partial_trajectory_ratio=0.0,
            random_seed=args.seed)
        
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
    else:
        # Use standard CMAPSS data preparation with engine-wise split
        print("Loading standard CMAPSS data with engine-wise split...")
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
            early_rul=None,  # Uses default early_rul from config
            full_trajectory_percentage=args.full_traj_percentage,
            partial_trajectory_ratio=args.partial_traj_ratio,
            random_seed=args.seed
        )
        
        # Proper engine-wise split BEFORE windowing
        engine_ids = train_data[0].unique()
        train_engines, val_engines = train_test_split(engine_ids, test_size=0.2, random_state=args.seed)
        
        print(f"Training engines: {len(train_engines)}, Validation engines: {len(val_engines)}")
        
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
                early_rul=actual_early_rul,
                partial_ratio=partial_ratio_for_engine,
                padding_length=0,  # MC doesn't need padding
                target_for_all_timestamps=True  # MC needs targets for all timestamps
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
                early_rul=actual_early_rul,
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
        
        processed_train_class_targets = None
        num_classes = 2  # Default value
        y_class_train, y_class_val = None, None
        
        print(f"Processed Train Data Shape (after engine-wise split): {X_train.shape}")
        print(f"Processed Train Targets Shape (after engine-wise split): {y_train.shape}")
        print(f"Processed Val Data Shape (after engine-wise split): {X_val.shape}")
        print(f"Processed Val Targets Shape (after engine-wise split): {y_val.shape}")
        y_rul_mc_mask_train = None
        y_rul_mc_mask_val = None


    # Set model name based on parameters
    if processed_train_class_targets is not None:
        if args.train_path:
            dataset_identifier = f"{args.train_path.split('/')[-1].split('-')[0]}"  # Extract dataset from filename
        else:
            dataset_identifier = "class_data"
        model_name = f"{run_id}_tdcls_mc_{dataset_identifier}_f{args.full_traj_percentage}_p{args.partial_traj_ratio}_s{args.seed}"
    else:
        dataset_id = args.dataset
        model_name = f"{run_id}_tdcls_mc_{dataset_id}_f{args.full_traj_percentage}_p{args.partial_traj_ratio}_s{args.seed}"

    # Train the MC model using the split data
    if processed_train_class_targets is not None:
        print("Training Monte Carlo joint RUL and classification model...")
    else:
        print("Training Monte Carlo RUL-only model...")
        
    mc_model = train_mc_model(
        X_train, y_train,
        train_class_targets=y_class_train,
        train_rul_mc_mask=y_rul_mc_mask_train,
        val_data=X_val,
        val_targets=y_val,
        val_class_targets=y_class_val,
        val_rul_mc_mask=y_rul_mc_mask_val,
        batch_size=args.batch_size,
        model_name=model_name,
        use_piecewise=args.use_piecewise,
        early_rul=actual_early_rul, # Use the value determined by prepare_data
        window_size=args.window_size, # Pass the actual window size used by the model
        use_oversampling=False, # Can be enabled if needed
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        lambda_rul=args.lambda_rul,
        lambda_class=args.lambda_class,
        num_classes=num_classes,
        print_confusion_matrix=args.print_confusion_matrix,
        model_save_path=model_dir
    )

    # Evaluate on test set if classification data is available
    if args.train_path is not None and args.test_path is not None:
        print("\nEvaluating on test set...")
        test_metrics = compute_classification_metrics(mc_model, X_test, y_rul_test, y_class_test, rul_cap=actual_early_rul)
        print_metrics(test_metrics, prefix="Test ")
        
        # Add CMAPSS-style evaluation (final window per engine)
        print("\n" + "="*60)
        print("LAST-WINDOW EVALUATION (Final Window Per Engine)")
        print("="*60)
        cmapss_metrics = compute_cmapss_style_metrics(mc_model, args.test_path, args.window_size, actual_early_rul)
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
        
        print(f"Monte Carlo joint training completed with config: {args}")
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
    else:
        print(f"Monte Carlo training completed for dataset {args.dataset} with config: {args}")
    
    return mc_model

if __name__ == "__main__":
    print("Running Monte Carlo algorithm with optional joint RUL/classification training")
    # Seed is handled within main() via argparse
    main() 
