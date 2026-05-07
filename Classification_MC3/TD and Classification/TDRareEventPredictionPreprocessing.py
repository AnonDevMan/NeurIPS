import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, Union, List, Optional, Dict

def process_targets(data_length: int, early_rul: int = None) -> np.ndarray:
    """Creates target RUL values based on data length and early RUL threshold."""
    if early_rul is None:
        return np.arange(data_length - 1, -1, -1)
    else:
        early_rul_duration = data_length - early_rul
        if early_rul_duration <= 0:
            return np.arange(data_length - 1, -1, -1)
        else:
            return np.append(early_rul * np.ones(shape=(early_rul_duration,)), 
                             np.arange(early_rul - 1, -1, -1))

def process_input_data_with_targets(input_data: np.ndarray, 
                                    target_data: np.ndarray = None,
                                    window_length: int = 1, 
                                    shift: int = 1,
                                    target_for_all_timestamps: bool = False,
                                    pad_value: float = 0
                                   ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Generate batches of data and targets using sliding windows.
    
    Parameters:
        input_data (np.ndarray): Data array of shape (num_timesteps, num_features).
        target_data (np.ndarray or None): 1D array of targets (one per timestep).
        window_length (int): The length of each sliding window.
        shift (int): Step size between windows.
        target_for_all_timestamps (bool): 
            If False, only the target corresponding to the last timestep in each window is returned.
            If True, a full window of targets is returned for every sliding window.
        pad_value (float): Value used to pad the sequence when its length is smaller than window_length.
    
    Returns:
        If target_data is None:
            np.ndarray of shape (num_batches, window_length, num_features)
        Else if target_for_all_timestamps is False:
            Tuple[np.ndarray, np.ndarray]:
                - data windows: shape (num_batches, window_length, num_features)
                - targets: shape (num_batches,) with each target taken at
                  index (shift*batch + (window_length-1))
        Else (target_for_all_timestamps is True):
            Tuple[np.ndarray, np.ndarray]:
                - data windows: shape (num_batches, window_length, num_features)
                - targets: shape (num_batches, window_length) containing the target
                  trajectory over the window.
    """
    num_timesteps = len(input_data)
    num_features = input_data.shape[1]
    
    # Automatically pad if input_data is shorter than window_length.
    if num_timesteps < window_length:
        padded_window = np.full((window_length, num_features), pad_value, dtype=input_data.dtype)
        padded_window[:num_timesteps, :] = input_data
        if target_data is None:
            return padded_window[None, ...]
        else:
            if not target_for_all_timestamps:
                target_val = target_data[-1]
                return padded_window[None, ...], np.array([target_val])
            else:
                padded_target = np.full((window_length,), pad_value, dtype=target_data.dtype)
                padded_target[:num_timesteps] = target_data
                return padded_window[None, ...], padded_target[None, ...]
    
    # Otherwise, create sliding windows normally.
    num_batches = int(np.floor((num_timesteps - window_length) / shift)) + 1
    output_data = np.empty((num_batches, window_length, num_features), dtype=input_data.dtype)
    
    if target_data is None:
        for batch in range(num_batches):
            start = shift * batch
            end = start + window_length
            output_data[batch, :, :] = input_data[start:end, :]
        return output_data
    else:
        if not target_for_all_timestamps:
            output_targets = np.empty((num_batches,), dtype=target_data.dtype)
            for batch in range(num_batches):
                start = shift * batch
                end = start + window_length
                output_data[batch, :, :] = input_data[start:end, :]
                output_targets[batch] = target_data[end - 1]
            return output_data, output_targets
        else:
            output_targets = np.empty((num_batches, window_length), dtype=target_data.dtype)
            for batch in range(num_batches):
                start = shift * batch
                end = start + window_length
                output_data[batch, :, :] = input_data[start:end, :]
                output_targets[batch, :] = target_data[start:end]
            return output_data, output_targets

def process_test_data(test_data_for_an_engine: np.ndarray, 
                     window_length: int,
                     shift: int, 
                     num_test_windows: int = 1) -> Tuple[np.ndarray, int]:
    """Process test data for an engine."""
    max_num_test_batches = int(np.floor((len(test_data_for_an_engine) - window_length)/shift)) + 1
    if max_num_test_batches < num_test_windows:
        required_len = (max_num_test_batches - 1) * shift + window_length
        batched_test_data = process_input_data_with_targets(
            test_data_for_an_engine[-required_len:, :],
            target_data=None,
            window_length=window_length,
            shift=shift
        )
        return batched_test_data, max_num_test_batches
    else:
        required_len = (num_test_windows - 1) * shift + window_length
        batched_test_data = process_input_data_with_targets(
            test_data_for_an_engine[-required_len:, :],
            target_data=None,
            window_length=window_length,
            shift=shift
        )
        return batched_test_data, num_test_windows

def _build_operating_condition_keys(
    data: pd.DataFrame,
    setting_columns: List[int],
    round_decimals: int = 0,
) -> pd.Series:
    """Create categorical operating-condition keys from operational setting columns."""
    missing_cols = [col for col in setting_columns if col not in data.columns]
    if missing_cols:
        raise ValueError(
            "Missing operating-setting columns for operating-condition processing. "
            f"Missing: {missing_cols}"
        )

    ops = data[setting_columns].copy()
    if round_decimals == 0:
        ops = ops.round(0).astype(np.int64)
    else:
        ops = ops.round(round_decimals)

    return ops.astype(str).agg("_".join, axis=1)


def _build_operating_condition_dummies(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    setting_columns: List[int],
    round_decimals: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build one-hot operating-condition features from operational setting columns.
    Categories are fit on train data and reused for test data.
    """
    train_keys = _build_operating_condition_keys(
        data=train_data,
        setting_columns=setting_columns,
        round_decimals=round_decimals,
    )
    test_keys = _build_operating_condition_keys(
        data=test_data,
        setting_columns=setting_columns,
        round_decimals=round_decimals,
    )

    # Fit categories on training keys only.
    categories = sorted(train_keys.unique())
    train_cat = pd.Categorical(train_keys, categories=categories)
    test_cat = pd.Categorical(test_keys, categories=categories)

    train_dummies = pd.get_dummies(train_cat, prefix="op_cond", dtype=np.float32)
    test_dummies = pd.get_dummies(test_cat, prefix="op_cond", dtype=np.float32)

    # Handle unseen test operating conditions gracefully.
    unseen_test_mask = pd.isna(test_cat)
    if unseen_test_mask.any():
        unknown_col = "op_cond_unknown"
        train_dummies[unknown_col] = 0.0
        test_dummies[unknown_col] = unseen_test_mask.astype(np.float32)

    # Guarantee identical column ordering.
    test_dummies = test_dummies.reindex(columns=train_dummies.columns, fill_value=0.0)

    return train_dummies.reset_index(drop=True), test_dummies.reset_index(drop=True)


def _scale_features_by_operating_condition_minmax(
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    train_condition_keys: pd.Series,
    test_condition_keys: pd.Series,
    feature_range: Tuple[float, float] = (-1, 1),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scale each feature with condition-specific min/max (fit on train condition subsets).
    For unseen test conditions, fallback to global train min/max.
    """
    if list(train_features.columns) != list(test_features.columns):
        raise ValueError("Train/test feature columns must match for condition-based scaling.")

    lower, upper = feature_range
    if upper <= lower:
        raise ValueError("feature_range must satisfy upper > lower.")

    def _scale_frame(frame: pd.DataFrame, col_min: pd.Series, col_max: pd.Series) -> pd.DataFrame:
        denom = (col_max - col_min).replace(0, 1.0)
        scaled = ((frame - col_min) / denom) * (upper - lower) + lower
        return scaled

    train_scaled = pd.DataFrame(index=train_features.index, columns=train_features.columns, dtype=np.float64)
    test_scaled = pd.DataFrame(index=test_features.index, columns=test_features.columns, dtype=np.float64)

    global_min = train_features.min(axis=0)
    global_max = train_features.max(axis=0)

    for condition_key in pd.unique(train_condition_keys):
        train_mask = train_condition_keys == condition_key
        train_subset = train_features.loc[train_mask]
        cond_min = train_subset.min(axis=0)
        cond_max = train_subset.max(axis=0)
        train_scaled.loc[train_mask] = _scale_frame(train_subset, cond_min, cond_max).values

        test_mask = test_condition_keys == condition_key
        if test_mask.any():
            test_subset = test_features.loc[test_mask]
            test_scaled.loc[test_mask] = _scale_frame(test_subset, cond_min, cond_max).values

    # Unseen test conditions fallback to global train min/max.
    unseen_test_mask = test_scaled.isna().any(axis=1)
    if unseen_test_mask.any():
        test_scaled.loc[unseen_test_mask] = _scale_frame(
            test_features.loc[unseen_test_mask], global_min, global_max
        ).values

    # Safety fill in case any row was left empty.
    if train_scaled.isna().any().any():
        train_scaled = train_scaled.fillna(_scale_frame(train_features, global_min, global_max))
    if test_scaled.isna().any().any():
        test_scaled = test_scaled.fillna(_scale_frame(test_features, global_min, global_max))

    return train_scaled.to_numpy(), test_scaled.to_numpy()

# Default configurations based on dataset ID
DEFAULT_CONFIGS: Dict[str, Dict[str, Union[int, List[int], bool]]] = {
    'FD001': {'window_length': 30, 'early_rul': 125, 'columns_to_drop': [0, 1, 2, 3, 4, 5, 9, 14, 20, 22, 23]},
    'FD002': {
        'window_length': 20,
        'early_rul': 130,
        'columns_to_drop': [0, 1, 2, 3, 4, 5, 9, 14, 20, 22, 23],
        'include_operating_conditions': False,
        'scale_by_operating_condition': True,
        'operating_setting_columns': [2, 3, 4],
        'operating_round_decimals': 0,
    },
    'FD003': {'window_length': 30, 'early_rul': 125, 'columns_to_drop': [0, 1, 2, 3, 4, 5, 9, 14, 20, 22, 23]},
    'FD004': {
        'window_length': 30,
        'early_rul': 130,
        'columns_to_drop': [0, 1, 2, 3, 4, 5, 9, 14, 20, 22, 23],
        'include_operating_conditions': False,
        'scale_by_operating_condition': True,
        'operating_setting_columns': [2, 3, 4],
        'operating_round_decimals': 0,
    },
}

def prepare_data(train_path: str, 
                 test_path: str, 
                 rul_path: str, 
                 dataset_id: str, 
                 window_length: Optional[int] = None, 
                 shift: int = 1, 
                 early_rul: Optional[int] = None,
                 scaler_range: Tuple[int, int] = (-1, 1),
                 full_trajectory_percentage: float = 1.0,
                 partial_trajectory_ratio: float = 0.0,
                 random_seed: Optional[int] = None,
                 include_operating_conditions: Optional[bool] = None,
                 scale_by_operating_condition: Optional[bool] = None):
    """
    Prepare training and test data for a specific CMAPSS dataset.
    Returns RAW DataFrames (not pre-windowed) to allow proper engine-wise train/val split.

    Parameters:
        train_path (str): Path to the training data file.
        test_path (str): Path to the test data file.
        rul_path (str): Path to the true RUL file.
        dataset_id (str): Identifier for the dataset (e.g., 'FD001', 'FD002').
        window_length (Optional[int]): Sequence length. If None, uses default for dataset_id.
        shift (int): Step size for sliding window. Defaults to 1.
        early_rul (Optional[int]): RUL clipping threshold. If None, uses default for dataset_id.
        scaler_range (Tuple[int, int]): Feature range for MinMaxScaler. Defaults to (-1, 1).
        full_trajectory_percentage (float): Percentage of training trajectories to use in full. Defaults to 1.0 (all full).
        partial_trajectory_ratio (float): Ratio of lifetime to observe for trajectories not selected as full.
                                          If 0, only full trajectories are used. Defaults to 0.0.
                                          Must be between 0 and 1.
        random_seed (Optional[int]): Seed for random selection of full trajectories and reproducibility.
        include_operating_conditions (Optional[bool]): If True, append one-hot operating-condition
            features derived from operational settings. If None, dataset defaults are used.

    Returns:
        Tuple: train_data (pd.DataFrame), test_data (pd.DataFrame), true_rul (np.ndarray), 
               actual_window_length (int), shift (int), actual_early_rul (int),
               full_trajectory_percentage (float), partial_trajectory_ratio (float), random_seed (int)
    """
    if not (0.0 <= full_trajectory_percentage <= 1.0):
        raise ValueError("full_trajectory_percentage must be between 0.0 and 1.0")
    if not (0.0 <= partial_trajectory_ratio < 1.0):
        raise ValueError("partial_trajectory_ratio must be between 0.0 and < 1.0")
    if full_trajectory_percentage == 1.0 and partial_trajectory_ratio > 0.0:
        print("Warning: partial_trajectory_ratio is set but full_trajectory_percentage is 1.0. "
              "All trajectories will be used in full.")
        partial_trajectory_ratio = 0.0
    if dataset_id not in DEFAULT_CONFIGS:
        raise ValueError(f"Unknown dataset_id: {dataset_id}. Supported IDs: {list(DEFAULT_CONFIGS.keys())}")

    config = DEFAULT_CONFIGS[dataset_id]
    
    # Use provided parameters or defaults from config
    actual_window_length = window_length if window_length is not None else config['window_length']
    actual_early_rul = early_rul if early_rul is not None else config['early_rul']
    columns_to_be_dropped = config['columns_to_drop']
    use_operating_conditions = (
        config.get('include_operating_conditions', False)
        if include_operating_conditions is None
        else include_operating_conditions
    )
    use_condition_scaling = (
        config.get('scale_by_operating_condition', False)
        if scale_by_operating_condition is None
        else scale_by_operating_condition
    )
    operating_setting_columns = config.get('operating_setting_columns', [2, 3, 4])
    operating_round_decimals = int(config.get('operating_round_decimals', 0))

    # Read data
    try:
        train_data = pd.read_csv(train_path, sep=r"\s+", header=None)
        test_data = pd.read_csv(test_path, sep=r"\s+", header=None)
        true_rul = pd.read_csv(rul_path, sep=r"\s+", header=None)
    except FileNotFoundError as e:
        print(f"Error loading data file: {e}")
        raise

    # Store first columns (engine ID) before scaling
    train_data_first_column = train_data[0]
    test_data_first_column = test_data[0]

    # Build one-hot operating-condition features (FD002 support).
    train_op_condition_features = None
    test_op_condition_features = None
    if use_operating_conditions:
        train_op_condition_features, test_op_condition_features = _build_operating_condition_dummies(
            train_data=train_data,
            test_data=test_data,
            setting_columns=operating_setting_columns,
            round_decimals=operating_round_decimals,
        )
    
    # Identify columns present in the data before attempting to drop
    train_cols_present = train_data.columns
    test_cols_present = test_data.columns
    
    # Filter columns_to_be_dropped to only include those present in the data
    train_cols_to_drop_filtered = [col for col in columns_to_be_dropped if col in train_cols_present]
    test_cols_to_drop_filtered = [col for col in columns_to_be_dropped if col in test_cols_present]

    # Drop columns and scale data
    train_data_to_scale = train_data.drop(columns=train_cols_to_drop_filtered)
    test_data_to_scale = test_data.drop(columns=test_cols_to_drop_filtered)
    if use_condition_scaling:
        train_condition_keys = _build_operating_condition_keys(
            data=train_data,
            setting_columns=operating_setting_columns,
            round_decimals=operating_round_decimals,
        )
        test_condition_keys = _build_operating_condition_keys(
            data=test_data,
            setting_columns=operating_setting_columns,
            round_decimals=operating_round_decimals,
        )
        train_data_scaled, test_data_scaled = _scale_features_by_operating_condition_minmax(
            train_features=train_data_to_scale,
            test_features=test_data_to_scale,
            train_condition_keys=train_condition_keys,
            test_condition_keys=test_condition_keys,
            feature_range=scaler_range,
        )
    else:
        scaler = MinMaxScaler(feature_range=scaler_range)
        train_data_scaled = scaler.fit_transform(train_data_to_scale)
        test_data_scaled = scaler.transform(test_data_to_scale)

    # Reconstruct DataFrames with first column (engine ID) and optional op-condition features.
    num_features = train_data_scaled.shape[1]
    sensor_feature_cols = [f'feature_{i+1}' for i in range(num_features)]
    train_feature_df = pd.DataFrame(train_data_scaled, columns=sensor_feature_cols)
    test_feature_df = pd.DataFrame(test_data_scaled, columns=sensor_feature_cols)

    if train_op_condition_features is not None and test_op_condition_features is not None:
        train_feature_df = pd.concat([train_feature_df, train_op_condition_features], axis=1)
        test_feature_df = pd.concat([test_feature_df, test_op_condition_features], axis=1)

    train_data_final = pd.concat([train_data_first_column.reset_index(drop=True), train_feature_df], axis=1)
    test_data_final = pd.concat([test_data_first_column.reset_index(drop=True), test_feature_df], axis=1)

    final_feature_cols = list(train_feature_df.columns)
    train_data_final.columns = [0] + final_feature_cols
    test_data_final.columns = [0] + final_feature_cols

    return (train_data_final, test_data_final, true_rul[0].values, 
            actual_window_length, shift, actual_early_rul,
            full_trajectory_percentage, partial_trajectory_ratio, random_seed)

def process_engine_data(engine_data: np.ndarray,
                       window_length: int,
                       shift: int,
                       early_rul: Optional[int] = None,
                       partial_ratio: float = 0.0,
                       padding_length: int = 0,
                       target_for_all_timestamps: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Process a single engine's data with optional partial trajectory and padding.
    
    Parameters:
        engine_data: Raw engine data (timesteps x features)
        window_length: Window size for sliding windows
        shift: Step size for sliding windows
        early_rul: Early RUL threshold (None to disable)
        partial_ratio: If > 0, only use this fraction of the engine's lifetime (0 to 1)
        padding_length: Number of post-failure padding steps to add
        target_for_all_timestamps: Whether to return targets for all timesteps in window
        
    Returns:
        Tuple of (windowed_data, windowed_targets)
    """
    actual_rul_length = engine_data.shape[0]
    
    # Apply partial trajectory if specified
    if 0 < partial_ratio < 1.0:
        cutoff_point = int(np.ceil(partial_ratio * actual_rul_length))
        if cutoff_point > 0:
            engine_data = engine_data[:cutoff_point]
            actual_rul_length = cutoff_point
    
    # Generate RUL targets
    temp_targets = process_targets(data_length=actual_rul_length, early_rul=early_rul)
    
    # Add post-failure padding if specified (useful for TD(n))
    if padding_length > 0:
        engine_data, temp_targets = add_post_failure_padding(
            engine_data, temp_targets, padding_length=padding_length
        )
    
    # Create sliding windows
    data_windowed, targets_windowed = process_input_data_with_targets(
        engine_data, temp_targets, 
        window_length=window_length, 
        shift=shift,
        target_for_all_timestamps=target_for_all_timestamps
    )
    
    return data_windowed, targets_windowed

def process_full_sequences_with_padding(sequences: List[np.ndarray], 
                                        target_sequences: Optional[List[np.ndarray]] = None,
                                        pad_value: float = 0) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """
    Pads a list of sequences (and corresponding target sequences, if provided) to the maximum
    sequence length found across the batch and creates a binary mask.
    
    Parameters:
        sequences: List of np.ndarray, each of shape (seq_length, num_features)
        target_sequences: Optional list of np.ndarray, each of shape (seq_length, ) corresponding to targets.
        pad_value: Value to use for padding.
    
    Returns:
        padded_sequences: np.ndarray of shape (batch_size, max_seq_length, num_features)
        padded_targets: np.ndarray of shape (batch_size, max_seq_length) if target_sequences is provided, else None.
        mask: np.ndarray of shape (batch_size, max_seq_length) with 1 indicating valid timesteps, 0 for padded.
    """
    batch_size = len(sequences)
    max_seq_length = max(seq.shape[0] for seq in sequences)
    num_features = sequences[0].shape[1] if batch_size > 0 else 0
    
    padded_sequences = np.full((batch_size, max_seq_length, num_features), pad_value, dtype=sequences[0].dtype)
    mask = np.zeros((batch_size, max_seq_length), dtype=np.uint8)
    
    padded_targets = None
    if target_sequences is not None:
        # Assuming targets are 1D arrays.
        padded_targets = np.full((batch_size, max_seq_length), pad_value, dtype=target_sequences[0].dtype)
    
    for i, seq in enumerate(sequences):
        seq_length = seq.shape[0]
        padded_sequences[i, :seq_length, :] = seq
        mask[i, :seq_length] = 1
        if target_sequences is not None:
            padded_targets[i, :seq_length] = target_sequences[i]
    
    return padded_sequences, padded_targets, mask 

def sort_samples_by_rul(data: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given a set of samples and their corresponding target RUL values,
    return the samples sorted in ascending order based on the RUL,
    so that terminal transitions (with lower RUL) appear first.

    Parameters:
        data (np.ndarray): Array of training samples, e.g., shape (num_samples, window_length, num_features)
        targets (np.ndarray): Array of target RUL values with shape (num_samples,)

    Returns:
        sorted_data (np.ndarray): Data sorted according to ascending RUL.
        sorted_targets (np.ndarray): Targets sorted in ascending order.
    """
    indices = np.argsort(targets)  # Ascending order: lower (terminal) RUL first.
    return data[indices], targets[indices] 

def add_post_failure_padding(input_data: np.ndarray, 
                            target_data: np.ndarray,
                            padding_length: int,
                            pad_value: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Adds padding after the end of a sequence to represent post-failure states.
    This is particularly useful for TD(n) algorithms where you need to sample
    terminal states with n-step lookahead.
    
    Parameters:
        input_data (np.ndarray): Data array of shape (num_timesteps, num_features).
        target_data (np.ndarray): 1D array of targets (one per timestep).
        padding_length (int): Number of padding timesteps to add after failure.
        pad_value (float): Value used for padding. Defaults to 0.0.
    
    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - padded_data: Data with added post-failure padding.
            - padded_targets: Targets with added post-failure padding.
    """
    if padding_length <= 0:
        return input_data, target_data
    
    # Create padding for data
    data_padding = np.full((padding_length, input_data.shape[1]), pad_value, dtype=input_data.dtype)
    padded_data = np.vstack((input_data, data_padding))
    
    # Create padding for targets (all zeros after failure)
    target_padding = np.full((padding_length,), pad_value, dtype=target_data.dtype)
    padded_targets = np.concatenate((target_data, target_padding))
    
    return padded_data, padded_targets 

# ============================================================================
# Classification Data Functions (for CSV files with fm_label)
# ============================================================================

def prepare_classification_data(
    train_path: str,
    test_path: str,
    window_length: int = 30,
    shift: int = 1,
    scaler_range: tuple = (-1, 1),
    full_trajectory_percentage: float = 1.0,
    partial_trajectory_ratio: float = 0.0,
    random_seed: Optional[int] = None,
    return_mc_mask: bool = False,
):
    """
    Loads train and test CSVs for the classification task, extracts features and class labels,
    and returns windowed arrays for features, RUL sequences, and class sequences.
    RUL targets for training are recomputed from (possibly truncated) trajectory length to
    mirror the partial-trajectory handling used in the TD folder. Class labels from partial
    trajectories are set to -1 to indicate unknown failure mode.
    
    Parameters:
        train_path (str): Path to the training CSV file.
        test_path (str): Path to the test CSV file.
        window_length (int): Sequence length for sliding windows. Defaults to 30.
        shift (int): Step size for sliding window. Defaults to 1.
        scaler_range (tuple): Feature range for MinMaxScaler. Defaults to (-1, 1).
        full_trajectory_percentage (float): Percentage of training trajectories to use in full.
        partial_trajectory_ratio (float): Ratio of lifetime to observe for partial trajectories.
        random_seed (Optional[int]): Seed for random selection of full trajectories.
    
    Returns:
        Tuple: (X_train, y_rul_train, y_class_train[, y_rul_mc_mask_train]),
               (X_test, y_rul_test, y_class_test[, y_rul_mc_mask_test])
    """
    from sklearn.model_selection import train_test_split
    
    # Validate parameters
    if not (0.0 <= full_trajectory_percentage <= 1.0):
        raise ValueError("full_trajectory_percentage must be between 0.0 and 1.0")
    if not (0.0 <= partial_trajectory_ratio < 1.0):
        raise ValueError("partial_trajectory_ratio must be between 0.0 and < 1.0")
    if full_trajectory_percentage == 1.0 and partial_trajectory_ratio > 0.0:
        partial_trajectory_ratio = 0.0
    
    # Load data
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Features and targets columns
    all_cols = list(train_df.columns)
    start_idx = all_cols.index('T24')
    end_idx = all_cols.index('W32') + 1
    feature_cols = all_cols[start_idx:end_idx]
    rul_col = 'RUL'
    class_col = 'fm_label'
    id_col = 'id'

    # Fit scaler on train features only
    scaler = MinMaxScaler(feature_range=scaler_range)
    train_features = scaler.fit_transform(train_df[feature_cols])
    test_features = scaler.transform(test_df[feature_cols])
    train_df[feature_cols] = train_features
    test_df[feature_cols] = test_features
    early_rul = int(np.max(train_df[rul_col].values)) if len(train_df) > 0 else None

    def window_engine_with_sequences(df):
        """Create windows with full target sequences."""
        X, y_rul, y_class = [], [], []
        y_rul_mc_mask = [] if return_mc_mask else None
        for engine_id in df[id_col].unique():
            engine_data = df[df[id_col] == engine_id]
            features = engine_data[feature_cols].values
            rul = engine_data[rul_col].values
            fm_label = engine_data[class_col].values
            n = len(features)
            for start in range(0, n - window_length + 1, shift):
                end = start + window_length
                X.append(features[start:end])
                y_rul.append(rul[start:end])
                y_class.append(fm_label[start:end])
                if return_mc_mask:
                    y_rul_mc_mask.append(np.ones(window_length, dtype=np.float32))
        if return_mc_mask:
            return np.array(X), np.array(y_rul), np.array(y_class), np.array(y_rul_mc_mask)
        return np.array(X), np.array(y_rul), np.array(y_class)

    def window_engine_partial(df):
        """Create windows with partial trajectory support."""
        X_list, y_rul_list, y_class_list = [], [], []
        y_rul_mc_mask_list = [] if return_mc_mask else None
        unique_engine_ids = df[id_col].unique()
        num_train_machines = len(unique_engine_ids)
        num_full_trajectories = int(np.ceil(num_train_machines * full_trajectory_percentage))

        if random_seed is not None:
            np.random.seed(random_seed)

        if num_full_trajectories > 0:
            full_trajectory_indices = np.random.choice(unique_engine_ids, size=num_full_trajectories, replace=False)
        else:
            full_trajectory_indices = np.array([])

        for engine_id in unique_engine_ids:
            engine_data = df[df[id_col] == engine_id]
            features = engine_data[feature_cols].values
            fm_label = engine_data[class_col].values
            n = len(features)
            rul_full = process_targets(data_length=n, early_rul=early_rul)
            rul_mc_mask_full = np.ones(n, dtype=np.float32)

            if engine_id in full_trajectory_indices:
                for start in range(0, n - window_length + 1, shift):
                    end = start + window_length
                    X_list.append(features[start:end])
                    y_rul_list.append(rul_full[start:end])
                    y_class_list.append(fm_label[start:end])
                    if return_mc_mask:
                        y_rul_mc_mask_list.append(rul_mc_mask_full[start:end])
            elif partial_trajectory_ratio > 0:
                cutoff_point = int(np.ceil(partial_trajectory_ratio * n))
                if cutoff_point >= window_length:
                    rul_partial = process_targets(data_length=cutoff_point, early_rul=early_rul)
                    class_partial = np.full(cutoff_point, -1, dtype=fm_label.dtype)
                    rul_mc_mask_partial = np.zeros(cutoff_point, dtype=np.float32)
                    for start in range(0, cutoff_point - window_length + 1, shift):
                        end = start + window_length
                        X_list.append(features[start:end])
                        y_rul_list.append(rul_partial[start:end])
                        y_class_list.append(class_partial[start:end])
                        if return_mc_mask:
                            y_rul_mc_mask_list.append(rul_mc_mask_partial[start:end])

        if not X_list:
            empty_features = np.empty((0, window_length, len(feature_cols)))
            empty_rul = np.empty((0, window_length))
            empty_class = np.empty((0, window_length))
            if return_mc_mask:
                empty_mask = np.empty((0, window_length), dtype=np.float32)
                return empty_features, empty_rul, empty_class, empty_mask
            return empty_features, empty_rul, empty_class
        
        if return_mc_mask:
            return (
                np.array(X_list),
                np.array(y_rul_list),
                np.array(y_class_list),
                np.array(y_rul_mc_mask_list),
            )
        return np.array(X_list), np.array(y_rul_list), np.array(y_class_list)

    # Process training and test data
    if return_mc_mask:
        X_train, y_rul_train, y_class_train, y_rul_mc_mask_train = window_engine_partial(train_df)
        X_test, y_rul_test, y_class_test, y_rul_mc_mask_test = window_engine_with_sequences(test_df)
        return (
            X_train,
            y_rul_train,
            y_class_train,
            y_rul_mc_mask_train,
        ), (
            X_test,
            y_rul_test,
            y_class_test,
            y_rul_mc_mask_test,
        )
    X_train, y_rul_train, y_class_train = window_engine_partial(train_df)
    X_test, y_rul_test, y_class_test = window_engine_with_sequences(test_df)

    return (X_train, y_rul_train, y_class_train), (X_test, y_rul_test, y_class_test)


def prepare_classification_data_engine_split(
    train_path: str,
    window_length: int = 30,
    shift: int = 1,
    scaler_range: tuple = (-1, 1),
    full_trajectory_percentage: float = 1.0,
    partial_trajectory_ratio: float = 0.0,
    random_seed: Optional[int] = None,
    val_split: float = 0.2,
    return_mc_mask: bool = False,
):
    """
    Loads train CSV with proper ENGINE-WISE train/val split to prevent data leakage.
    RUL targets are recomputed from (possibly truncated) trajectory length to mirror
    the partial-trajectory handling used in the TD folder. Class labels from partial
    trajectories are set to -1 to indicate unknown failure mode.
    
    Parameters:
        train_path (str): Path to the training CSV file.
        window_length (int): Sequence length for sliding windows.
        shift (int): Step size for sliding window.
        scaler_range (tuple): Feature range for MinMaxScaler.
        full_trajectory_percentage (float): Percentage of training trajectories to use in full.
        partial_trajectory_ratio (float): Ratio of lifetime to observe for partial trajectories.
        random_seed (Optional[int]): Seed for random selection.
        val_split (float): Fraction of engines to use for validation.
    
    Returns:
        Tuple: ((X_train, y_rul_train, y_class_train[, y_rul_mc_mask_train]),
                (X_val, y_rul_val, y_class_val[, y_rul_mc_mask_val]))
    """
    from sklearn.model_selection import train_test_split
    
    # Validate parameters
    if not (0.0 <= full_trajectory_percentage <= 1.0):
        raise ValueError("full_trajectory_percentage must be between 0.0 and 1.0")
    if not (0.0 <= partial_trajectory_ratio < 1.0):
        raise ValueError("partial_trajectory_ratio must be between 0.0 and < 1.0")
    if full_trajectory_percentage == 1.0 and partial_trajectory_ratio > 0.0:
        partial_trajectory_ratio = 0.0
    
    # Load data
    train_df = pd.read_csv(train_path)
    
    # Features and targets columns
    all_cols = list(train_df.columns)
    start_idx = all_cols.index('T24')
    end_idx = all_cols.index('W32') + 1
    feature_cols = all_cols[start_idx:end_idx]
    rul_col = 'RUL'
    class_col = 'fm_label'
    id_col = 'id'
    
    # Fit scaler on all train features
    scaler = MinMaxScaler(feature_range=scaler_range)
    train_features_scaled = scaler.fit_transform(train_df[feature_cols])
    train_df[feature_cols] = train_features_scaled
    early_rul = int(np.max(train_df[rul_col].values)) if len(train_df) > 0 else None
    
    # Get unique engine IDs and split into train/val sets
    unique_engine_ids = train_df[id_col].unique()
    
    if random_seed is not None:
        np.random.seed(random_seed)
    
    train_engines, val_engines = train_test_split(
        unique_engine_ids, test_size=val_split, random_state=random_seed
    )
    
    print(f"ENGINE-WISE split: Training engines: {len(train_engines)}, Validation engines: {len(val_engines)}")
    
    # Determine which training engines get full trajectories
    num_full_trajectories = int(np.ceil(len(train_engines) * full_trajectory_percentage))
    if num_full_trajectories > 0:
        np.random.seed(random_seed)
        full_trajectory_engines = np.random.choice(train_engines, size=num_full_trajectories, replace=False)
    else:
        full_trajectory_engines = np.array([])
    
    def window_engine_data(df, engine_ids, is_validation=False):
        """Create windows for a set of engines."""
        X_list, y_rul_list, y_class_list = [], [], []
        y_rul_mc_mask_list = [] if return_mc_mask else None
        
        for engine_id in engine_ids:
            engine_data = df[df[id_col] == engine_id]
            features = engine_data[feature_cols].values
            fm_label = engine_data[class_col].values
            n = len(features)
            rul_full = process_targets(data_length=n, early_rul=early_rul)
            rul_mc_mask_full = np.ones(n, dtype=np.float32)
            
            # Validation always uses full trajectories
            if is_validation:
                use_full = True
            else:
                use_full = engine_id in full_trajectory_engines
            
            if use_full:
                for start in range(0, n - window_length + 1, shift):
                    end = start + window_length
                    X_list.append(features[start:end])
                    y_rul_list.append(rul_full[start:end])
                    y_class_list.append(fm_label[start:end])
                    if return_mc_mask:
                        y_rul_mc_mask_list.append(rul_mc_mask_full[start:end])
            elif partial_trajectory_ratio > 0:
                cutoff_point = int(np.ceil(partial_trajectory_ratio * n))
                if cutoff_point >= window_length:
                    rul_partial = process_targets(data_length=cutoff_point, early_rul=early_rul)
                    class_partial = np.full(cutoff_point, -1, dtype=fm_label.dtype)
                    rul_mc_mask_partial = np.zeros(cutoff_point, dtype=np.float32)
                    for start in range(0, cutoff_point - window_length + 1, shift):
                        end = start + window_length
                        X_list.append(features[start:end])
                        y_rul_list.append(rul_partial[start:end])
                        y_class_list.append(class_partial[start:end])
                        if return_mc_mask:
                            y_rul_mc_mask_list.append(rul_mc_mask_partial[start:end])
        
        if not X_list:
            empty_features = np.empty((0, window_length, len(feature_cols)))
            empty_rul = np.empty((0, window_length))
            empty_class = np.empty((0, window_length))
            if return_mc_mask:
                empty_mask = np.empty((0, window_length), dtype=np.float32)
                return empty_features, empty_rul, empty_class, empty_mask
            return empty_features, empty_rul, empty_class
        
        if return_mc_mask:
            return (
                np.array(X_list),
                np.array(y_rul_list),
                np.array(y_class_list),
                np.array(y_rul_mc_mask_list),
            )
        return np.array(X_list), np.array(y_rul_list), np.array(y_class_list)
    
    # Process training engines
    if return_mc_mask:
        X_train, y_rul_train, y_class_train, y_rul_mc_mask_train = window_engine_data(
            train_df, train_engines, is_validation=False
        )
    else:
        X_train, y_rul_train, y_class_train = window_engine_data(
            train_df, train_engines, is_validation=False
        )
    
    # Process validation engines (always full trajectories)
    if return_mc_mask:
        X_val, y_rul_val, y_class_val, y_rul_mc_mask_val = window_engine_data(
            train_df, val_engines, is_validation=True
        )
    else:
        X_val, y_rul_val, y_class_val = window_engine_data(
            train_df, val_engines, is_validation=True
        )
    
    print(f"Training windows: {len(X_train)}, Validation windows: {len(X_val)}")
    
    if return_mc_mask:
        return (
            X_train,
            y_rul_train,
            y_class_train,
            y_rul_mc_mask_train,
        ), (
            X_val,
            y_rul_val,
            y_class_val,
            y_rul_mc_mask_val,
        )
    return (X_train, y_rul_train, y_class_train), (X_val, y_rul_val, y_class_val)
