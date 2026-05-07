import os
import datetime
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    mean_squared_error,
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from train import CNN1D, RULDataset
from oversample_terminal import create_terminal_oversampled_loader
from TDRareEventPredictionPreprocessing import (
    prepare_classification_data,
    prepare_classification_data_engine_split,
)
from run_info_utils import append_run_info
from benchmark_utils import compute_benchmark_metrics, infer_dataset_id_from_path, resolve_rul_cap


def compute_classification_metrics(model, X, y_rul, y_class, batch_size=128, rul_cap=None):
    model.eval()
    device = model.device
    all_rul_true, all_rul_pred = [], []
    all_class_true, all_class_pred = [], []

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.FloatTensor(X[i : i + batch_size]).to(device)
            yb_rul = y_rul[i : i + batch_size]
            yb_class = y_class[i : i + batch_size]

            outputs = model(xb)
            if isinstance(outputs, tuple):
                pred_rul, class_logits = outputs
                pred_class = class_logits.argmax(dim=1).cpu().numpy()
            else:
                pred_rul = outputs
                pred_class = np.zeros_like(yb_class[:, -1] if yb_class.ndim > 1 else yb_class)

            if yb_rul.ndim > 1:
                rul_true_batch = yb_rul[:, -1]
                class_true_batch = yb_class[:, -1]
            else:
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

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_class_true, all_class_pred, average="weighted", zero_division=0
    )

    return {
        "rmse": rmse,
        "rmse_raw": metric_values["rmse_raw"],
        "rul_cap": rul_cap,
        "accuracy": acc,
        "confusion_matrix": cm,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def print_metrics(metrics, prefix=""):
    print(f"{prefix}RUL RMSE: {metrics['rmse']:.4f}")
    print(f"{prefix}Class Accuracy: {metrics['accuracy']:.4f}")
    print(f"{prefix}Class Precision: {metrics['precision']:.4f}")
    print(f"{prefix}Class Recall: {metrics['recall']:.4f}")
    print(f"{prefix}Class F1-Score: {metrics['f1']:.4f}")
    print(f"{prefix}Confusion Matrix:\n{metrics['confusion_matrix']}")


def compute_true_val_error(model, val_dataset, window_size):
    model.eval()
    all_preds = []
    all_true = []

    with torch.no_grad():
        for features, targets in val_dataset:
            features = features.unsqueeze(0).to(model.device)

            outputs = model(features)
            if isinstance(outputs, tuple):
                pred, _ = outputs
            else:
                pred = outputs
            pred = pred.detach().cpu().item()

            if isinstance(targets, tuple):
                rul_target = targets[0]
            else:
                rul_target = targets

            if rul_target.dim() == 0:
                true_val = rul_target.item()
            else:
                true_val = rul_target[-1].item() if rul_target.size(0) > 0 else rul_target.item()

            all_preds.append(pred)
            all_true.append(true_val)

    return float(np.sqrt(mean_squared_error(all_true, all_preds)))


def train_tdn_weighted_lambda_model(
    train_data: np.ndarray,
    train_targets: np.ndarray,
    train_class_targets: np.ndarray = None,
    val_data: np.ndarray = None,
    val_targets: np.ndarray = None,
    val_class_targets: np.ndarray = None,
    n_steps: int = 4,
    lambda_param: float = 0.95,
    batch_size: int = 64,
    model_name: str = "tdn_weighted_lambda_joint_model",
    window_size: int = 30,
    stride: int = 1,
    use_oversampling: bool = False,
    gamma: float = 0.995,
    true_rul_weight: float = 0.3,
    true_class_weight: float = 0.3,
    class_mc_loss: str = "ce",
    epochs: int = 20,
    learning_rate: float = 0.001,
    lambda_rul: float = 1.0,
    lambda_class: float = 1.0,
    num_classes: int = 2,
    print_confusion_matrix: bool = False,
    train_rul_mc_mask: np.ndarray = None,
    val_rul_mc_mask: np.ndarray = None,
) -> CNN1D:
    os.makedirs("saved_models", exist_ok=True)

    true_rul_weight = float(np.clip(true_rul_weight, 0.0, 1.0))
    td_component_weight = 1.0 - true_rul_weight
    true_class_weight = float(np.clip(true_class_weight, 0.0, 1.0))
    td_class_weight = 1.0 - true_class_weight
    class_mc_loss = class_mc_loss.strip().lower()
    if class_mc_loss not in ("ce", "mse"):
        raise ValueError("class_mc_loss must be 'ce' or 'mse'.")
    use_ce_class_loss = class_mc_loss == "ce"
    lambda_param = float(np.clip(lambda_param, 0.0, 1.0))
    lambda_close_to_one = lambda_param >= 0.999

    use_classification = train_class_targets is not None and lambda_class > 0
    use_rul_mc_mask = train_rul_mc_mask is not None

    if val_data is not None and val_targets is not None:
        if use_classification and val_class_targets is not None:
            if use_rul_mc_mask and val_rul_mc_mask is not None:
                train_dataset = RULDataset(
                    train_data, train_targets, train_class_targets, train_rul_mc_mask
                )
                val_dataset = RULDataset(val_data, val_targets, val_class_targets, val_rul_mc_mask)
            elif use_rul_mc_mask:
                train_dataset = RULDataset(
                    train_data, train_targets, train_class_targets, train_rul_mc_mask
                )
                val_dataset = RULDataset(val_data, val_targets, val_class_targets)
            else:
                train_dataset = RULDataset(train_data, train_targets, train_class_targets)
                val_dataset = RULDataset(val_data, val_targets, val_class_targets)
        else:
            if use_rul_mc_mask and val_rul_mc_mask is not None:
                train_dataset = RULDataset(train_data, train_targets, rul_mc_mask=train_rul_mc_mask)
                val_dataset = RULDataset(val_data, val_targets, rul_mc_mask=val_rul_mc_mask)
            elif use_rul_mc_mask:
                train_dataset = RULDataset(train_data, train_targets, rul_mc_mask=train_rul_mc_mask)
                val_dataset = RULDataset(val_data, val_targets)
            else:
                train_dataset = RULDataset(train_data, train_targets)
                val_dataset = RULDataset(val_data, val_targets)
    else:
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
                    train_targets,
                    train_class_targets,
                    train_rul_mc_mask,
                    test_size=0.2,
                    random_state=83,
                )
                train_dataset = RULDataset(X_train, y_train, y_class_train, y_mask_train)
                val_dataset = RULDataset(X_val, y_val, y_class_val, y_mask_val)
            else:
                X_train, X_val, y_train, y_val, y_class_train, y_class_val = train_test_split(
                    train_data, train_targets, train_class_targets, test_size=0.2, random_state=83
                )
                train_dataset = RULDataset(X_train, y_train, y_class_train)
                val_dataset = RULDataset(X_val, y_val, y_class_val)
        else:
            if use_rul_mc_mask:
                X_train, X_val, y_train, y_val, y_mask_train, y_mask_val = train_test_split(
                    train_data, train_targets, train_rul_mc_mask, test_size=0.2, random_state=83
                )
                train_dataset = RULDataset(X_train, y_train, rul_mc_mask=y_mask_train)
                val_dataset = RULDataset(X_val, y_val, rul_mc_mask=y_mask_val)
            else:
                X_train, X_val, y_train, y_val = train_test_split(
                    train_data, train_targets, test_size=0.2, random_state=83
                )
                train_dataset = RULDataset(X_train, y_train)
                val_dataset = RULDataset(X_val, y_val)

    if use_oversampling:
        train_loader = create_terminal_oversampled_loader(
            train_dataset,
            terminal_threshold=0.0,
            oversample_multiplier=5.0,
            batch_size=batch_size,
        )
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    if use_classification:
        model = CNN1D(input_channels=train_data.shape[2], num_classes=num_classes)
    else:
        model = CNN1D(input_channels=train_data.shape[2])

    device = model.device
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion_rul = torch.nn.MSELoss(reduction="none")
    criterion_class_td = torch.nn.MSELoss()
    if use_ce_class_loss:
        criterion_class_mc = torch.nn.CrossEntropyLoss(reduction="none")
    else:
        criterion_class_mc = torch.nn.MSELoss()

    def discounted_reward_sum(num_steps: int) -> float:
        if num_steps <= 0:
            return 0.0
        if abs(1.0 - gamma) < 1e-8:
            return float(num_steps)
        return float((1.0 - (gamma**num_steps)) / (1.0 - gamma))

    reward_cache = [discounted_reward_sum(k) for k in range(n_steps + 1)]

    best_val_error = np.inf
    best_epoch = 0

    for epoch in range(epochs):
        model.train()
        total_weighted_rul_loss = 0.0
        total_td_rul_loss = 0.0
        total_mc_rul_loss = 0.0
        total_weighted_class_loss = 0.0
        total_td_class_loss = 0.0
        total_mc_class_loss = 0.0
        windows_processed = 0

        terminal_count = 0
        near_terminal_count = 0
        normal_count = 0

        for batch_data in train_loader:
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

            sequence_length = batch_features.size(1)
            batch_size_actual = batch_features.size(0)

            if window_size > sequence_length:
                print(
                    f"Warning: sequence_length ({sequence_length}) shorter than window_size ({window_size}). Skipping batch."
                )
                continue

            optimizer.zero_grad()
            batch_loss = 0.0
            batch_windows_processed = 0

            if true_rul_weight >= 1.0:
                window_positions = [0]
            else:
                num_windows = sequence_length - window_size + 1
                window_positions = list(range(0, num_windows, stride))
                if (num_windows - 1) not in window_positions and num_windows > 0:
                    window_positions.append(num_windows - 1)

            for t in window_positions:
                max_k_available = min(n_steps, max(sequence_length - (t + window_size), 0))
                if max_k_available <= 0 and td_component_weight > 0:
                    continue

                batch_windows_processed += 1
                current_state = batch_features[:, t : t + window_size, :]
                current_rul = batch_rul_targets[:, t + window_size - 1]

                if use_classification:
                    current_rul_pred, current_class_logits = model(current_state)
                    current_rul_pred = current_rul_pred.squeeze(-1)
                    current_class = batch_class_targets_batch[:, t + window_size - 1]
                    current_class = current_class.long()
                    valid_class = (current_class >= 0) & (current_class < num_classes)
                    if not use_ce_class_loss:
                        mc_class_targets = torch.zeros(batch_size_actual, num_classes, device=device)
                        if valid_class.any().item():
                            mc_class_targets[valid_class, current_class[valid_class]] = 1.0
                    else:
                        mc_class_targets = None
                else:
                    current_rul_pred = model(current_state).squeeze(-1)
                    current_class_logits = None
                    current_class = None
                    valid_class = None
                    mc_class_targets = None

                if current_rul_pred.dim() == 0:
                    current_rul_pred = current_rul_pred.unsqueeze(0)
                if current_rul.dim() == 0:
                    current_rul = current_rul.unsqueeze(0)

                td_rul_target = torch.empty_like(current_rul, device=device)
                if use_classification:
                    td_class_targets = torch.zeros(batch_size_actual, num_classes, device=device)

                for i in range(batch_size_actual):
                    temp_rul = float(current_rul[i].item())

                    if temp_rul <= 0:
                        td_rul_target[i] = torch.tensor(0.0, dtype=td_rul_target.dtype, device=device)
                        terminal_count += 1

                        if use_classification:
                            failed_class = current_class[i].long()
                            td_class_targets[i, :] = 0.0
                            if 0 <= failed_class < num_classes:
                                td_class_targets[i, failed_class] = 1.0
                        continue

                    steps_remaining = max(1, int(round(temp_rul)))
                    k_step_returns = []
                    k_step_class_returns = [] if use_classification else None

                    for k in range(1, max_k_available + 1):
                        next_state_start_index = t + k
                        next_state_end_index = t + k + window_size

                        can_bootstrap = steps_remaining > k and next_state_end_index <= sequence_length

                        if can_bootstrap:
                            next_state = batch_features[
                                i, next_state_start_index:next_state_end_index, :
                            ].unsqueeze(0)
                            with torch.no_grad():
                                if use_classification:
                                    next_rul_pred, next_class_logits = model(next_state.to(device))
                                    next_value_rul = float(next_rul_pred.squeeze().detach().item())
                                    next_value_class = next_class_logits.detach().squeeze()
                                else:
                                    next_value_rul = float(model(next_state.to(device)).squeeze().detach().item())
                                    next_value_class = None

                            reward_sum = reward_cache[k] if k < len(reward_cache) else discounted_reward_sum(k)
                            target_k_rul = reward_sum + (gamma**k) * next_value_rul
                            normal_count += 1

                            if use_classification:
                                k_step_class_returns.append((gamma**k) * next_value_class)
                        else:
                            reward_horizon = min(steps_remaining, k)
                            target_k_rul = discounted_reward_sum(reward_horizon)
                            near_terminal_count += 1

                            if use_classification:
                                k_step_class_returns.append(torch.zeros(num_classes, device=device))

                        k_step_returns.append(target_k_rul)

                    if not k_step_returns:
                        td_rul_target[i] = torch.tensor(0.0, dtype=td_rul_target.dtype, device=device)
                        if use_classification:
                            td_class_targets[i, :] = 0.0
                        continue

                    if lambda_close_to_one or len(k_step_returns) == 1:
                        td_value_rul = k_step_returns[-1]
                        if use_classification:
                            td_value_class = k_step_class_returns[-1]
                    else:
                        lambda_prod = 1.0
                        td_value_rul = 0.0
                        if use_classification:
                            td_value_class = torch.zeros(num_classes, device=device)

                        for idx, g_k in enumerate(k_step_returns[:-1]):
                            weight = (1.0 - lambda_param) * lambda_prod
                            td_value_rul += weight * g_k
                            if use_classification:
                                td_value_class += weight * k_step_class_returns[idx]
                            lambda_prod *= lambda_param

                        td_value_rul += lambda_prod * k_step_returns[-1]
                        if use_classification:
                            td_value_class += lambda_prod * k_step_class_returns[-1]

                    td_rul_target[i] = torch.tensor(float(td_value_rul), dtype=td_rul_target.dtype, device=device)
                    if use_classification:
                        td_class_targets[i, :] = td_value_class

                td_losses = criterion_rul(current_rul_pred, td_rul_target.detach())
                td_loss = td_losses.mean()
                mc_losses = criterion_rul(current_rul_pred, current_rul)
                if batch_rul_mc_mask is not None:
                    if batch_rul_mc_mask.dim() > 1:
                        current_mc_mask = batch_rul_mc_mask[:, t + window_size - 1]
                    else:
                        current_mc_mask = batch_rul_mc_mask
                    current_mc_mask = current_mc_mask.float()
                    mask_sum = current_mc_mask.sum()
                    if mask_sum.item() > 0:
                        mc_loss = (mc_losses * current_mc_mask).sum() / mask_sum
                    else:
                        mc_loss = mc_losses.sum() * 0.0
                else:
                    mc_loss = mc_losses.mean()
                weighted_rul_loss = td_component_weight * td_loss + true_rul_weight * mc_loss

                if use_classification:
                    td_class_loss = criterion_class_td(current_class_logits, td_class_targets.detach())
                    if valid_class is not None and valid_class.any().item():
                        if use_ce_class_loss:
                            mc_losses = criterion_class_mc(
                                current_class_logits[valid_class], current_class[valid_class]
                            )
                            mc_class_loss = mc_losses.mean()
                        else:
                            mc_class_loss = criterion_class_mc(
                                current_class_logits[valid_class], mc_class_targets[valid_class].detach()
                            )
                    else:
                        mc_class_loss = current_class_logits.new_tensor(0.0)
                    weighted_class_loss = td_class_weight * td_class_loss + true_class_weight * mc_class_loss
                    total_loss = lambda_rul * weighted_rul_loss + lambda_class * weighted_class_loss
                    total_weighted_class_loss += weighted_class_loss.item()
                    total_td_class_loss += td_class_loss.item()
                    total_mc_class_loss += mc_class_loss.item()
                else:
                    total_loss = weighted_rul_loss

                batch_loss += total_loss

                total_weighted_rul_loss += weighted_rul_loss.item()
                total_td_rul_loss += td_loss.item()
                total_mc_rul_loss += mc_loss.item()
                windows_processed += 1

            if batch_windows_processed > 0:
                avg_batch_loss = batch_loss / batch_windows_processed
                avg_batch_loss.backward()
                optimizer.step()

        denom = max(windows_processed, 1)
        avg_weighted_rul_loss = total_weighted_rul_loss / denom
        avg_td_rul_loss = total_td_rul_loss / denom
        avg_mc_rul_loss = total_mc_rul_loss / denom
        if use_classification:
            avg_class_loss = total_weighted_class_loss / denom
            avg_td_class_loss = total_td_class_loss / denom
            avg_mc_class_loss = total_mc_class_loss / denom

        true_val_error = compute_true_val_error(model, val_dataset, window_size)

        if use_classification and val_class_targets is not None and val_data is not None:
            val_metrics = compute_classification_metrics(model, val_data, val_targets, val_class_targets)
            print(
                f"Epoch [{epoch+1}/{epochs}] RUL Loss: {avg_weighted_rul_loss:.4f} "
                f"(TD: {avg_td_rul_loss:.4f}, MC: {avg_mc_rul_loss:.4f}), "
                f"Class Loss: {avg_class_loss:.4f} (TD: {avg_td_class_loss:.4f}, MC: {avg_mc_class_loss:.4f})"
            )
            print(
                f"Val RUL RMSE: {true_val_error:.4f}, Val Class Acc: {val_metrics['accuracy']:.4f}, "
                f"Prec: {val_metrics['precision']:.4f}, Rec: {val_metrics['recall']:.4f}, F1: {val_metrics['f1']:.4f}"
            )
            if print_confusion_matrix:
                print(f"Val Confusion Matrix:\n{val_metrics['confusion_matrix']}")
        elif use_classification:
            print(
                f"Epoch [{epoch+1}/{epochs}] RUL Loss: {avg_weighted_rul_loss:.4f} "
                f"(TD: {avg_td_rul_loss:.4f}, MC: {avg_mc_rul_loss:.4f}), "
                f"Class Loss: {avg_class_loss:.4f} (TD: {avg_td_class_loss:.4f}, MC: {avg_mc_class_loss:.4f}), "
                f"Val RMSE: {true_val_error:.4f}"
            )
        else:
            print(
                f"Epoch [{epoch+1}/{epochs}] RUL Loss: {avg_weighted_rul_loss:.4f} "
                f"(TD: {avg_td_rul_loss:.4f}, MC: {avg_mc_rul_loss:.4f}), Val RMSE: {true_val_error:.4f}"
            )

        print(
            f"State counts - Terminal: {terminal_count}, Near-terminal: {near_terminal_count}, Normal: {normal_count}"
        )

        if true_val_error < best_val_error:
            best_val_error = true_val_error
            best_epoch = epoch + 1
            torch.save(model.state_dict(), f"saved_models/{model_name}.pth")
            with open(f"saved_models/{model_name}_info.txt", "w") as f:
                f.write(f"best_epoch: {best_epoch}\n")
                f.write(f"total_epochs: {epochs}\n")
                f.write(f"best_val_rmse: {best_val_error:.6f}\n")
            print(f"Best Model Saved with RMSE: {true_val_error:.4f} at epoch {best_epoch}/{epochs}")

    try:
        model.load_state_dict(torch.load(f"saved_models/{model_name}.pth"))
        print(f"Loaded best model with validation RMSE: {best_val_error:.4f} from epoch {best_epoch}/{epochs}")
    except Exception as e:
        print(f"Error loading best model: {e}")
        print("Using final model instead")

    return model


def compute_cmapss_style_metrics_csv(model, test_csv_path, window_size, rul_cap=None):
    try:
        import pandas as pd
        from sklearn.preprocessing import MinMaxScaler

        test_df = pd.read_csv(test_csv_path)

        all_cols = list(test_df.columns)
        start_idx = all_cols.index("T24")
        end_idx = all_cols.index("W32") + 1
        feature_cols = all_cols[start_idx:end_idx]

        train_csv_path = test_csv_path.replace("test", "train")
        train_df = pd.read_csv(train_csv_path)

        scaler = MinMaxScaler(feature_range=(-1, 1))
        scaler.fit(train_df[feature_cols])
        test_df[feature_cols] = scaler.transform(test_df[feature_cols])

        final_windows = []
        final_rul_labels = []
        final_class_labels = []

        for engine_id in test_df["id"].unique():
            engine_data = test_df[test_df["id"] == engine_id]

            if len(engine_data) >= window_size:
                final_window = engine_data[feature_cols].iloc[-window_size:].values
                final_rul = engine_data["RUL"].iloc[-1]
                final_class = engine_data["fm_label"].iloc[-1]

                final_windows.append(final_window)
                final_rul_labels.append(final_rul)
                final_class_labels.append(final_class)

        if not final_windows:
            print("Warning: No valid final windows found")
            return None

        X_final = np.array(final_windows)
        y_rul_final = np.array(final_rul_labels)
        y_class_final = np.array(final_class_labels)

        model.eval()
        device = next(model.parameters()).device

        with torch.no_grad():
            test_tensor = torch.tensor(X_final, dtype=torch.float32).to(device)
            outputs = model(test_tensor)

            if isinstance(outputs, tuple):
                rul_preds, class_logits = outputs
                class_preds = class_logits.argmax(dim=1).cpu().numpy()
                rul_preds = rul_preds.cpu().numpy().flatten()
            else:
                rul_preds = outputs.cpu().numpy().flatten()
                class_preds = np.zeros_like(y_class_final)

        metric_values = compute_benchmark_metrics(y_rul_final, rul_preds, rul_cap)

        if isinstance(outputs, tuple):
            accuracy = accuracy_score(y_class_final, class_preds)
            _, _, f1, _ = precision_recall_fscore_support(
                y_class_final, class_preds, average="weighted", zero_division=0
            )
        else:
            accuracy = 0.0
            f1 = 0.0

        return {
            "rmse": metric_values["rmse"],
            "s_score": metric_values["s_score"],
            "rmse_raw": metric_values["rmse_raw"],
            "s_score_raw": metric_values["s_score_raw"],
            "rul_cap": rul_cap,
            "accuracy": accuracy,
            "f1": f1,
            "num_engines": len(final_windows),
        }

    except Exception as e:
        print(f"Error in CMAPSS-style evaluation: {e}")
        return None


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Train weighted TD(lambda) joint RUL/classification model on CMAPSS classification CSVs."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="FD003",
        choices=["FD001", "FD002", "FD003", "FD004"],
        help="Dataset ID (used for experiment naming only).",
    )
    parser.add_argument(
        "--train_path",
        type=str,
        default="./Data/FD003-train_with_FMlabel.csv",
        help="Path to training CSV with classification labels",
    )
    parser.add_argument(
        "--test_path",
        type=str,
        default="./Data/FD003-test_with_FMlabel.csv",
        help="Path to test CSV with classification labels",
    )
    parser.add_argument("--n_steps", type=int, default=4, help="Maximum n-step lookahead for TD(lambda)")
    parser.add_argument("--lambda_param", type=float, default=0.95, help="Lambda parameter for TD(lambda)")
    parser.add_argument("--window_size", type=int, default=30, help="Window size for sliding windows")
    parser.add_argument("--stride", type=int, default=1, help="Stride for window positions within each sequence.")
    parser.add_argument("--gamma", type=float, default=0.995, help="Discount factor")
    parser.add_argument(
        "--true_rul_weight",
        type=float,
        default=0.8,
        help="Weight for supervised RUL loss component (0=TD only, 1=MC only)",
    )
    parser.add_argument(
        "--true_class_weight",
        type=float,
        default=0.3,
        help="Weight for supervised classification loss component (0=TD only, 1=MC only)",
    )
    parser.add_argument(
        "--class_mc_loss",
        type=str,
        default="mse",
        choices=["ce", "mse"],
        help="MC classification loss type: ce (default) or mse (original).",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate for optimizer")
    parser.add_argument("--lambda_rul", type=float, default=1.0, help="Weight for RUL loss in combined loss")
    parser.add_argument(
        "--lambda_class", type=float, default=5000.0, help="Weight for classification loss in combined loss"
    )
    parser.add_argument("--seed", type=int, default=83, help="Random seed for train/validation split")
    parser.add_argument("--print_confusion_matrix", action="store_true", help="Print validation confusion matrix")
    parser.add_argument("--rul_cap", type=int, default=None,
                        help="RUL cap/Rmax for benchmark-style labels and evaluation.")
    parser.add_argument(
        "--full_traj_percentage",
        type=float,
        default=0.5,
        help="Percentage of trajectories to use in full (0.0 to 1.0)",
    )
    parser.add_argument(
        "--partial_traj_ratio",
        type=float,
        default=0.8,
        help="Ratio of lifetime to observe for partial trajectories (0.0 to < 1.0)",
    )

    args = parser.parse_args()
    inferred_dataset_id = infer_dataset_id_from_path(args.train_path, args.test_path) or args.dataset
    args.rul_cap = resolve_rul_cap(dataset_id=inferred_dataset_id, requested_cap=args.rul_cap)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    effective_n_steps = args.n_steps if args.true_rul_weight < 1.0 else 0
    if args.true_rul_weight >= 1.0 and args.n_steps > 0:
        print("Note: true_rul_weight=1.0 (pure MC RUL mode). Setting effective n_steps=0 for data preparation.")

    window_length_for_training = args.window_size + effective_n_steps
    print(f"Using window_length={window_length_for_training} for training/validation.")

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
        args.train_path,
        window_length=window_length_for_training,
        full_trajectory_percentage=args.full_traj_percentage,
        partial_trajectory_ratio=args.partial_traj_ratio,
        random_seed=args.seed,
        val_split=0.2,
        return_mc_mask=True,
    )

    (_, _, _), (X_test, y_rul_test, y_class_test) = prepare_classification_data(
        args.train_path,
        args.test_path,
        window_length=args.window_size,
        full_trajectory_percentage=1.0,
        partial_trajectory_ratio=0.0,
        random_seed=args.seed,
    )

    actual_early_rul = args.rul_cap
    y_train = np.minimum(y_train, actual_early_rul)
    y_val = np.minimum(y_val, actual_early_rul)
    y_rul_test = np.minimum(y_rul_test, actual_early_rul)

    all_classes = np.unique(np.concatenate([y_class_train.flatten(), y_class_val.flatten()]))
    valid_classes = all_classes[all_classes >= 0]
    num_classes = len(valid_classes)

    print(f"Train Data Shape: {X_train.shape}")
    print(f"Train RUL Targets Shape: {y_train.shape}")
    print(f"Train Class Targets Shape: {y_class_train.shape}")
    print(f"Val Data Shape: {X_val.shape}")
    print(f"Val RUL Targets Shape: {y_val.shape}")
    print(f"Val Class Targets Shape: {y_class_val.shape}")
    print(f"Number of classes: {num_classes}")

    lambda_str = f"lambda{int(args.lambda_param * 1000):03d}"
    weight_pct = int(max(0.0, min(1.0, args.true_rul_weight)) * 100)
    weight_str = f"tw{weight_pct:03d}"
    class_weight_pct = int(max(0.0, min(1.0, args.true_class_weight)) * 100)
    class_weight_str = f"cw{class_weight_pct:03d}"
    model_name = (
        f"{run_id}_tdcls_tdn_weighted_lambda_joint_{args.n_steps}_{lambda_str}_{weight_str}_{class_weight_str}_"
        f"cl{args.class_mc_loss}_"
        f"f{args.full_traj_percentage}_p{args.partial_traj_ratio}_"
        f"s{args.seed}"
    )

    print(f"Training weighted TD(lambda={args.lambda_param}) joint RUL/classification model...")
    model = train_tdn_weighted_lambda_model(
        X_train,
        y_train,
        train_class_targets=y_class_train,
        train_rul_mc_mask=y_rul_mc_mask_train,
        val_data=X_val,
        val_targets=y_val,
        val_class_targets=y_class_val,
        val_rul_mc_mask=y_rul_mc_mask_val,
        n_steps=args.n_steps,
        lambda_param=args.lambda_param,
        batch_size=args.batch_size,
        model_name=model_name,
        window_size=args.window_size,
        stride=args.stride,
        use_oversampling=False,
        gamma=args.gamma,
        true_rul_weight=args.true_rul_weight,
        true_class_weight=args.true_class_weight,
        class_mc_loss=args.class_mc_loss,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        lambda_rul=args.lambda_rul,
        lambda_class=args.lambda_class,
        num_classes=num_classes,
        print_confusion_matrix=args.print_confusion_matrix,
    )

    print("\nEvaluating on test set...")
    test_metrics = compute_classification_metrics(model, X_test, y_rul_test, y_class_test, rul_cap=actual_early_rul)
    print_metrics(test_metrics, prefix="Test ")

    print("\n" + "=" * 60)
    print("LAST-WINDOW EVALUATION (Final Window Per Engine)")
    print("=" * 60)
    cmapss_metrics = compute_cmapss_style_metrics_csv(model, args.test_path, args.window_size, actual_early_rul)
    if cmapss_metrics:
        print(f"Benchmark RUL cap/Rmax: {cmapss_metrics['rul_cap']}")
        print(f"Benchmark capped RMSE: {cmapss_metrics['rmse']:.4f}")
        print(f"Benchmark capped S-Score: {cmapss_metrics['s_score']:.4f}")
        print(f"Raw RUL RMSE (uncapped reference): {cmapss_metrics['rmse_raw']:.4f}")
        print(f"Raw RUL S-Score (uncapped reference): {cmapss_metrics['s_score_raw']:.4f}")
        print(f"Last-window Classification Accuracy: {cmapss_metrics['accuracy']:.4f}")
        print(f"Last-window Classification F1: {cmapss_metrics['f1']:.4f}")
        print(f"Number of test engines: {cmapss_metrics['num_engines']}")
        print("=" * 60)

    print(f"Weighted TD(lambda={args.lambda_param}) joint training completed with config: {args}")
    info_path = os.path.join("saved_models", f"{model_name}_info.txt")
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
        f"best_model_path: saved_models/{model_name}.pth",
    ]
    append_run_info(info_path, args=args, metrics=metrics, extra_lines=extra_lines)
    return model


if __name__ == "__main__":
    print("Running weighted TD(lambda) algorithm with joint RUL/classification training")
    main()
