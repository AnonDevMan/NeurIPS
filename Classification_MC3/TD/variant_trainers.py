import os
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from model_variants import build_model, model_info_lines
from oversample_terminal import create_terminal_oversampled_loader
from train import RULDataset


def _has_validation_data(val_data, val_targets) -> bool:
    return (
        val_data is not None
        and val_targets is not None
        and len(val_data) > 0
        and len(val_targets) > 0
    )


def train_mc_variant_model(
    train_data: np.ndarray,
    train_targets: np.ndarray,
    val_data: np.ndarray = None,
    val_targets: np.ndarray = None,
    batch_size: int = 64,
    epochs: int = 20,
    learning_rate: float = 0.001,
    window_size: int = 30,
    model_save_path: str = "saved_models",
    model_name: str = "model",
    backbone_name: str = "lstm",
    model_kwargs: dict | None = None,
    compute_val_error_fn: Callable | None = None,
):
    model_kwargs = dict(model_kwargs or {})
    os.makedirs(model_save_path, exist_ok=True)

    if train_targets.ndim == 2:
        train_targets_mc = train_targets[:, -1]
    else:
        train_targets_mc = train_targets

    if len(train_data) == 0:
        print("Error: Training data is empty. Cannot train model.")
        return None

    if _has_validation_data(val_data, val_targets):
        if val_targets.ndim == 2:
            val_targets_mc = val_targets[:, -1]
        else:
            val_targets_mc = val_targets
    else:
        train_data, val_data, train_targets_mc, val_targets_mc = train_test_split(
            train_data, train_targets_mc, test_size=0.2, random_state=83
        )

    train_dataset = RULDataset(train_data, train_targets_mc)
    val_dataset = RULDataset(val_data, val_targets_mc)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = build_model(backbone_name, input_size=train_data.shape[2], **model_kwargs)
    device = model.device
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    best_val_error = float("inf")
    best_epoch = 0
    save_path = os.path.join(model_save_path, f"{model_name}.pth")
    info_path = os.path.join(model_save_path, f"{model_name}_info.txt")

    print(f"Training {model_name} on {device}")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_pbar = tqdm(
            train_loader,
            desc=f"Epoch [{epoch + 1}/{epochs}] Training",
            leave=False,
        )

        for batch_features, batch_targets in train_pbar:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)

            optimizer.zero_grad()
            outputs = model(batch_features)
            loss = criterion(outputs, batch_targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss /= max(len(train_loader), 1)
        true_val_error = compute_val_error_fn(model, val_dataset, window_size)
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Train Loss: {train_loss:.4f}, Val RMSE: {true_val_error:.4f}"
        )

        if true_val_error < best_val_error:
            best_val_error = true_val_error
            best_epoch = epoch + 1
            torch.save(model.state_dict(), save_path)
            print(f"Best Model Saved (Val RMSE: {best_val_error:.4f}) to {save_path}")

            try:
                with open(info_path, "w", encoding="utf-8") as f:
                    f.write(f"best_epoch: {best_epoch}\n")
                    f.write(f"total_epochs: {epochs}\n")
                    f.write(f"best_val_rmse: {best_val_error:.6f}\n")
                    for line in model_info_lines(backbone_name, model_kwargs):
                        f.write(f"{line}\n")
                print(f"Epoch info saved to {info_path}")
            except Exception as exc:
                print(f"Warning: Could not save epoch info to {info_path}: {exc}")

    try:
        model.load_state_dict(torch.load(save_path, map_location=device))
        model.to(device)
        print(f"Loaded best model {model_name} with validation RMSE: {best_val_error:.4f}")
    except Exception as exc:
        print(f"Error loading best model: {exc}. Using last state.")

    return model


def build_mc_train_fn(
    backbone_name: str,
    model_kwargs: dict,
    compute_val_error_fn: Callable,
):
    def train_fn(
        train_data: np.ndarray,
        train_targets: np.ndarray,
        val_data: np.ndarray = None,
        val_targets: np.ndarray = None,
        batch_size: int = 64,
        epochs: int = 20,
        learning_rate: float = 0.001,
        window_size: int = 30,
        model_save_path: str = "saved_models",
        model_name: str = "model",
    ):
        return train_mc_variant_model(
            train_data=train_data,
            train_targets=train_targets,
            val_data=val_data,
            val_targets=val_targets,
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate,
            window_size=window_size,
            model_save_path=model_save_path,
            model_name=model_name,
            backbone_name=backbone_name,
            model_kwargs=model_kwargs,
            compute_val_error_fn=compute_val_error_fn,
        )

    return train_fn


def train_td_variant_model(
    train_data: np.ndarray,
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
    model_save_path: str = "saved_models",
    backbone_name: str = "lstm",
    model_kwargs: dict | None = None,
    compute_val_error_fn: Callable | None = None,
):
    model_kwargs = dict(model_kwargs or {})
    os.makedirs(model_save_path, exist_ok=True)

    if _has_validation_data(val_data, val_targets):
        train_dataset = RULDataset(train_data, train_targets)
        val_dataset = RULDataset(val_data, val_targets)
    else:
        x_train, x_val, y_train, y_val = train_test_split(
            train_data, train_targets, test_size=0.2, random_state=83
        )
        train_dataset = RULDataset(x_train, y_train)
        val_dataset = RULDataset(x_val, y_val)

    if use_oversampling:
        train_loader = create_terminal_oversampled_loader(
            train_dataset,
            terminal_threshold=10.0,
            oversample_multiplier=5.0,
            batch_size=batch_size,
        )
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = build_model(backbone_name, input_size=train_data.shape[2], **model_kwargs)
    device = model.device
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    best_val_error = float("inf")
    best_epoch = 0
    save_path = os.path.join(model_save_path, f"{model_name}.pth")
    info_path = os.path.join(model_save_path, f"{model_name}_info.txt")

    print(f"Training {model_name} on {device}")

    for epoch in range(epochs):
        model.train()
        total_td_loss = 0.0
        num_batches = 0

        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)

            if batch_targets.dim() == 1:
                batch_targets = batch_targets.unsqueeze(1)

            sequence_length = batch_features.size(1)
            num_windows = sequence_length - window_size + 1
            if num_windows <= 0:
                continue

            for t in range(num_windows):
                current_state = batch_features[:, t : t + window_size, :]
                current_rul = batch_targets[:, t + window_size - 1]

                current_value = model(current_state).squeeze()
                if current_value.dim() == 0:
                    current_value = current_value.unsqueeze(0)
                if current_rul.dim() == 0:
                    current_rul = current_rul.unsqueeze(0)

                td_target = torch.empty_like(current_rul, device=device)
                terminal_mask = current_rul == 0
                non_terminal_mask = ~terminal_mask
                td_target[terminal_mask] = 0.0

                if torch.any(non_terminal_mask):
                    next_state = batch_features[non_terminal_mask, t + 1 : t + 1 + window_size, :]
                    next_value = model(next_state).detach().squeeze()
                    if next_value.dim() == 0:
                        next_value = next_value.unsqueeze(0)

                    if use_piecewise:
                        reward_non_terminal = torch.where(
                            current_rul[non_terminal_mask] > early_rul,
                            torch.tensor(0.0, device=device),
                            torch.tensor(1.0, device=device),
                        )
                    else:
                        reward_non_terminal = torch.ones_like(
                            current_rul[non_terminal_mask],
                            device=device,
                        )

                    td_target[non_terminal_mask] = reward_non_terminal + gamma * next_value

                loss = criterion(current_value, td_target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_td_loss += loss.item()
                num_batches += 1

        avg_td_loss = total_td_loss / max(num_batches, 1)
        true_val_error = compute_val_error_fn(model, val_dataset, window_size)
        print(
            f"Epoch [{epoch + 1}/{epochs}] TD Loss: "
            f"{avg_td_loss:.4f}, Val RMSE: {true_val_error:.4f}"
        )

        if true_val_error < best_val_error:
            best_val_error = true_val_error
            best_epoch = epoch + 1
            torch.save(model.state_dict(), save_path)
            print(f"Best Model Saved with RMSE: {true_val_error:.4f}")

            try:
                with open(info_path, "w", encoding="utf-8") as f:
                    f.write(f"best_epoch: {best_epoch}\n")
                    f.write(f"total_epochs: {epochs}\n")
                    f.write(f"best_val_rmse: {best_val_error:.6f}\n")
                    for line in model_info_lines(backbone_name, model_kwargs):
                        f.write(f"{line}\n")
                print(f"Epoch info saved to {info_path}")
            except Exception as exc:
                print(f"Warning: Could not save epoch info to {info_path}: {exc}")

    try:
        model.load_state_dict(torch.load(save_path, map_location=device))
        model.to(device)
        print(f"Loaded best model with validation RMSE: {best_val_error:.4f}")
    except Exception as exc:
        print(f"Error loading best model: {exc}")
        print("Using final model instead")

    return model


def build_td_train_fn(
    backbone_name: str,
    model_kwargs: dict,
    compute_val_error_fn: Callable,
):
    def train_fn(
        train_data: np.ndarray,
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
        model_save_path: str = "saved_models",
    ):
        return train_td_variant_model(
            train_data=train_data,
            train_targets=train_targets,
            val_data=val_data,
            val_targets=val_targets,
            batch_size=batch_size,
            model_name=model_name,
            use_piecewise=use_piecewise,
            early_rul=early_rul,
            window_size=window_size,
            use_oversampling=use_oversampling,
            gamma=gamma,
            epochs=epochs,
            learning_rate=learning_rate,
            model_save_path=model_save_path,
            backbone_name=backbone_name,
            model_kwargs=model_kwargs,
            compute_val_error_fn=compute_val_error_fn,
        )

    return train_fn
