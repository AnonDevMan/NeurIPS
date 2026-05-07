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

    categories = sorted(train_keys.unique())
    train_cat = pd.Categorical(train_keys, categories=categories)
    test_cat = pd.Categorical(test_keys, categories=categories)

    train_dummies = pd.get_dummies(train_cat, prefix="op_cond", dtype=np.float32)
    test_dummies = pd.get_dummies(test_cat, prefix="op_cond", dtype=np.float32)

    unseen_test_mask = pd.isna(test_cat)
    if unseen_test_mask.any():
        unknown_col = "op_cond_unknown"
        train_dummies[unknown_col] = 0.0
        test_dummies[unknown_col] = unseen_test_mask.astype(np.float32)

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
    Prepare training and test data for a specific CMAPSS dataset. Includes options
    for selecting a percentage of full trajectories and censoring the rest.

    Parameters:
        train_path (str): Path to the training data file.
        test_path (str): Path to the test data file.
        rul_path (str): Path to the true RUL file.
        dataset_id (str): Identifier for the dataset (e.g., 'FD001', 'FD002').
        window_length (Optional[int]): Sequence length for sliding windows. If None, uses default for dataset_id.
        shift (int): Step size for sliding window. Defaults to 1.
        early_rul (Optional[int]): RUL clipping threshold. If None, uses default for dataset_id.
        scaler_range (Tuple[int, int]): Feature range for MinMaxScaler. Defaults to (-1, 1).
        full_trajectory_percentage (float): Percentage of training trajectories to use in full. Defaults to 1.0 (all full).
        partial_trajectory_ratio (float): Ratio of lifetime to observe for trajectories not selected as full.
                                          If 0, only full trajectories are used. Defaults to 0.0.
                                          Must be between 0 and 1.
        random_seed (Optional[int]): Seed for random selection of full trajectories.
        include_operating_conditions (Optional[bool]): If True, append one-hot operating-condition
            features derived from operational settings. If None, dataset defaults are used.

    Returns:
        Tuple: processed_train_data (np.ndarray), processed_train_targets (np.ndarray),
               test_data_final (pd.DataFrame), true_rul (np.ndarray),
               actual_window_length (int), shift (int), actual_early_rul (int)
    """
    if not (0.0 <= full_trajectory_percentage <= 1.0):
        raise ValueError("full_trajectory_percentage must be between 0.0 and 1.0")
    if not (0.0 <= partial_trajectory_ratio < 1.0): # Cannot be 1.0 as that's a full trajectory
        raise ValueError("partial_trajectory_ratio must be between 0.0 and 1.0")
    if full_trajectory_percentage == 1.0 and partial_trajectory_ratio > 0.0:
        print("Warning: partial_trajectory_ratio is set but full_trajectory_percentage is 1.0. "
              "All trajectories will be used in full.")
        partial_trajectory_ratio = 0.0 # Effectively disable partial trajectories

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
        train_data_raw = pd.read_csv(train_path, sep=r"\s+", header=None)
        test_data_raw = pd.read_csv(test_path, sep=r"\s+", header=None)
        true_rul = pd.read_csv(rul_path, sep=r"\s+", header=None).values.flatten() # Read RUL directly
    except FileNotFoundError as e:
        print(f"Error loading data file: {e}")
        raise

    # Store first columns (engine ID) before scaling
    train_data_first_column = train_data_raw[0]
    test_data_first_column = test_data_raw[0]

    # Build one-hot operating-condition features (FD002 support).
    train_op_condition_features = None
    test_op_condition_features = None
    if use_operating_conditions:
        train_op_condition_features, test_op_condition_features = _build_operating_condition_dummies(
            train_data=train_data_raw,
            test_data=test_data_raw,
            setting_columns=operating_setting_columns,
            round_decimals=operating_round_decimals,
        )
    
    # Identify columns present in the data before attempting to drop
    train_cols_present = train_data_raw.columns
    test_cols_present = test_data_raw.columns
    
    # Filter columns_to_be_dropped to only include those present in the data
    train_cols_to_drop_filtered = [col for col in columns_to_be_dropped if col in train_cols_present]
    test_cols_to_drop_filtered = [col for col in columns_to_be_dropped if col in test_cols_present]

    # Drop columns and scale data
    train_data_to_scale = train_data_raw.drop(columns=train_cols_to_drop_filtered)
    test_data_to_scale = test_data_raw.drop(columns=test_cols_to_drop_filtered)
    if use_condition_scaling:
        train_condition_keys = _build_operating_condition_keys(
            data=train_data_raw,
            setting_columns=operating_setting_columns,
            round_decimals=operating_round_decimals,
        )
        test_condition_keys = _build_operating_condition_keys(
            data=test_data_raw,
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

    # --- Process Training Data into Full/Partial Sequences ---
    processed_train_data_list = []
    processed_train_targets_list = []
    unique_engine_ids = train_data_final[0].unique()
    num_train_machines = len(unique_engine_ids)
    num_full_trajectories = int(np.ceil(num_train_machines * full_trajectory_percentage))

    if random_seed is not None:
        np.random.seed(random_seed)

    if num_full_trajectories > 0:
        full_trajectory_indices = np.random.choice(unique_engine_ids, size=num_full_trajectories, replace=False)
    else:
        full_trajectory_indices = np.array([])

    for engine_id in unique_engine_ids:
        temp_train_data = train_data_final[train_data_final[0] == engine_id].drop(columns=[0]).values
        actual_rul_length = temp_train_data.shape[0]
        temp_train_targets = process_targets(data_length=actual_rul_length, early_rul=actual_early_rul)

        if engine_id in full_trajectory_indices:
            # Process full trajectory
            data_for_machine, targets_for_machine = process_input_data_with_targets(
                temp_train_data, temp_train_targets, window_length=actual_window_length, shift=shift,
                target_for_all_timestamps=True # Assuming TD needs targets for all steps
            )
            processed_train_data_list.append(data_for_machine)
            processed_train_targets_list.append(targets_for_machine)
        elif partial_trajectory_ratio > 0:
            # Process partial trajectory
            cutoff_point = int(np.ceil(partial_trajectory_ratio * actual_rul_length))
            if cutoff_point > 0: # Ensure we don't create empty sequences
                # Censor data and targets before windowing
                censored_engine_data = temp_train_data[:cutoff_point]
                censored_engine_targets = temp_train_targets[:cutoff_point]

                data_for_machine, targets_for_machine = process_input_data_with_targets(
                    censored_engine_data, censored_engine_targets, window_length=actual_window_length, shift=shift,
                    target_for_all_timestamps=True, # Assuming TD needs targets for all steps
                    pad_value=0 # Use pad_value if sequence < window_length after censoring
                )
                processed_train_data_list.append(data_for_machine)
                processed_train_targets_list.append(targets_for_machine)
        # Else (engine not in full set and partial_trajectory_ratio is 0), skip this trajectory

    if not processed_train_data_list:
        # Handle edge case where no data is selected (e.g., percentage=0 and ratio=0)
        # Return empty arrays with correct feature dimensions
        print("Warning: No training data generated based on the provided percentages.")
        num_output_features = train_data_final.shape[1] - 1 # Exclude engine ID column
        processed_train_data = np.empty((0, actual_window_length, num_output_features))
        processed_train_targets = np.empty((0, actual_window_length))
    else:
        processed_train_data = np.concatenate(processed_train_data_list)
        processed_train_targets = np.concatenate(processed_train_targets_list)

    return (processed_train_data, processed_train_targets, test_data_final, true_rul,
            actual_window_length, shift, actual_early_rul)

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

def prepare_classification_data(
    train_path: str,
    test_path: str,
    window_length: int = 30,
    shift: int = 1,
    scaler_range: tuple = (-1, 1),
    full_trajectory_percentage: float = 1.0,
    partial_trajectory_ratio: float = 0.0,
    random_seed: Optional[int] = None
):
    """
    Loads train and test CSVs for the classification task, extracts features, RUL, and class labels,
    and returns windowed arrays for features, RUL sequences, and class sequences.
    This matches the professor's hierarchical windowing approach with target_for_all_timestamps=True.
    
    Parameters:
        train_path (str): Path to the training CSV file.
        test_path (str): Path to the test CSV file.
        window_length (int): Sequence length for sliding windows. Defaults to 30.
        shift (int): Step size for sliding window. Defaults to 1.
        scaler_range (tuple): Feature range for MinMaxScaler. Defaults to (-1, 1).
        full_trajectory_percentage (float): Percentage of training trajectories to use in full. Defaults to 1.0 (all full).
        partial_trajectory_ratio (float): Ratio of lifetime to observe for trajectories not selected as full.
                                          If 0, only full trajectories are used. Defaults to 0.0.
                                          Must be between 0 and 1.
        random_seed (Optional[int]): Seed for random selection of full trajectories.
    
    Returns:
        Tuple: (X_train, y_rul_train, y_class_train), (X_test, y_rul_test, y_class_test)
    """
    import pandas as pd
    from sklearn.preprocessing import MinMaxScaler
    
    print("Inside function prepare_classification_data")
    
    # Validate parameters
    if not (0.0 <= full_trajectory_percentage <= 1.0):
        raise ValueError("full_trajectory_percentage must be between 0.0 and 1.0")
    if not (0.0 <= partial_trajectory_ratio < 1.0): # Cannot be 1.0 as that's a full trajectory
        raise ValueError("partial_trajectory_ratio must be between 0.0 and < 1.0")
    if full_trajectory_percentage == 1.0 and partial_trajectory_ratio > 0.0:
        print("Warning: partial_trajectory_ratio is set but full_trajectory_percentage is 1.0. "
              "All trajectories will be used in full.")
        partial_trajectory_ratio = 0.0 # Effectively disable partial trajectories
    
    # Load data
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Features and targets
    # Use all columns between 'T24' and 'W32' (inclusive) as features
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

    def window_engine_with_sequences(df, window_length, shift):
        """
        Create windows with full target sequences, matching professor's approach.
        Returns target sequences for each window instead of single targets.
        """
        X, y_rul, y_class = [], [], []
        for engine_id in df[id_col].unique():
            engine_data = df[df[id_col] == engine_id]
            features = engine_data[feature_cols].values
            rul = engine_data[rul_col].values
            fm_label = engine_data[class_col].values
            n = len(features)
            for start in range(0, n - window_length + 1, shift):
                end = start + window_length
                X.append(features[start:end])
                # Return full sequences like professor's code (target_for_all_timestamps=True)
                y_rul.append(rul[start:end])  # Full RUL sequence for the window
                y_class.append(fm_label[start:end])  # Full class sequence for the window
        return np.array(X), np.array(y_rul), np.array(y_class)

    def window_engine_with_sequences_partial(df, window_length, shift, 
                                             full_trajectory_percentage, partial_trajectory_ratio, random_seed):
        """
        Create windows with partial trajectory support, similar to prepare_data logic.
        """
        X_list, y_rul_list, y_class_list = [], [], []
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
            rul = engine_data[rul_col].values
            fm_label = engine_data[class_col].values
            n = len(features)

            if engine_id in full_trajectory_indices:
                # Process full trajectory
                for start in range(0, n - window_length + 1, shift):
                    end = start + window_length
                    X_list.append(features[start:end])
                    y_rul_list.append(rul[start:end])
                    y_class_list.append(fm_label[start:end])
            elif partial_trajectory_ratio > 0:
                # Process partial trajectory
                cutoff_point = int(np.ceil(partial_trajectory_ratio * n))
                if cutoff_point > 0: # Ensure we don't create empty sequences
                    # Censor data before windowing
                    censored_features = features[:cutoff_point]
                    censored_rul = rul[:cutoff_point]
                    censored_fm_label = fm_label[:cutoff_point]
                    
                    # Handle sequences shorter than window_length by padding (matching prepare_data behavior)
                    if cutoff_point < window_length:
                        # Pad the sequence to window_length
                        pad_length = window_length - cutoff_point
                        censored_features = np.vstack([censored_features, np.zeros((pad_length, censored_features.shape[1]))])
                        censored_rul = np.concatenate([censored_rul, np.zeros(pad_length)])
                        censored_fm_label = np.concatenate([censored_fm_label, np.zeros(pad_length, dtype=censored_fm_label.dtype)])
                        # Create single window with padded sequence
                        X_list.append(censored_features)
                        y_rul_list.append(censored_rul)
                        y_class_list.append(censored_fm_label)
                    else:
                        # Create sliding windows normally
                        for start in range(0, cutoff_point - window_length + 1, shift):
                            end = start + window_length
                            X_list.append(censored_features[start:end])
                            y_rul_list.append(censored_rul[start:end])
                            y_class_list.append(censored_fm_label[start:end])
            # Else (engine not in full set and partial_trajectory_ratio is 0), skip this trajectory

        if not X_list:
            # Handle edge case where no data is selected (e.g., percentage=0 and ratio=0)
            print("Warning: No training data generated based on the provided percentages.")
            return np.empty((0, window_length, len(feature_cols))), np.empty((0, window_length)), np.empty((0, window_length))
        
        return np.array(X_list), np.array(y_rul_list), np.array(y_class_list)

    # Use partial trajectory logic for training data
    X_train, y_rul_train, y_class_train = window_engine_with_sequences_partial(
        train_df, window_length, shift, full_trajectory_percentage, partial_trajectory_ratio, random_seed)
    
    # Use full sequences for test data (no partial trajectory logic needed)
    X_test, y_rul_test, y_class_test = window_engine_with_sequences(test_df, window_length, shift)

    return (X_train, y_rul_train, y_class_train), (X_test, y_rul_test, y_class_test) 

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

def prepare_classification_data_engine_split(
    train_path: str,
    window_length: int = 30,
    shift: int = 1,
    scaler_range: tuple = (-1, 1),
    full_trajectory_percentage: float = 1.0,
    partial_trajectory_ratio: float = 0.0,
    random_seed: Optional[int] = None,
    val_split: float = 0.2
):
    """
    Loads train CSV for the classification task with proper ENGINE-WISE train/val split.
    This prevents data leakage by ensuring windows from the same engine are not in both sets.
    
    Parameters:
        train_path (str): Path to the training CSV file.
        window_length (int): Sequence length for sliding windows. Defaults to 30.
        shift (int): Step size for sliding window. Defaults to 1.
        scaler_range (tuple): Feature range for MinMaxScaler. Defaults to (-1, 1).
        full_trajectory_percentage (float): Percentage of training trajectories to use in full. Defaults to 1.0.
        partial_trajectory_ratio (float): Ratio of lifetime to observe for partial trajectories. Defaults to 0.0.
        random_seed (Optional[int]): Seed for random selection.
        val_split (float): Fraction of engines to use for validation. Defaults to 0.2.
    
    Returns:
        Tuple: ((X_train, y_rul_train, y_class_train), (X_val, y_rul_val, y_class_val))
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler
    
    # Validate parameters
    if not (0.0 <= full_trajectory_percentage <= 1.0):
        raise ValueError("full_trajectory_percentage must be between 0.0 and 1.0")
    if not (0.0 <= partial_trajectory_ratio < 1.0):
        raise ValueError("partial_trajectory_ratio must be between 0.0 and < 1.0")
    if full_trajectory_percentage == 1.0 and partial_trajectory_ratio > 0.0:
        print("Warning: partial_trajectory_ratio is set but full_trajectory_percentage is 1.0. "
              "All trajectories will be used in full.")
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
        
        for engine_id in engine_ids:
            engine_data = df[df[id_col] == engine_id]
            features = engine_data[feature_cols].values
            rul = engine_data[rul_col].values
            fm_label = engine_data[class_col].values
            n = len(features)
            
            # Validation always uses full trajectories
            if is_validation:
                use_full = True
            else:
                use_full = engine_id in full_trajectory_engines
            
            if use_full:
                # Process full trajectory
                for start in range(0, n - window_length + 1, shift):
                    end = start + window_length
                    X_list.append(features[start:end])
                    y_rul_list.append(rul[start:end])
                    y_class_list.append(fm_label[start:end])
            elif partial_trajectory_ratio > 0:
                # Process partial trajectory
                cutoff_point = int(np.ceil(partial_trajectory_ratio * n))
                if cutoff_point > 0:
                    if cutoff_point < window_length:
                        # Pad the sequence
                        pad_length = window_length - cutoff_point
                        padded_features = np.vstack([features[:cutoff_point], 
                                                     np.zeros((pad_length, features.shape[1]))])
                        padded_rul = np.concatenate([rul[:cutoff_point], np.zeros(pad_length)])
                        padded_fm = np.concatenate([fm_label[:cutoff_point], 
                                                    np.zeros(pad_length, dtype=fm_label.dtype)])
                        X_list.append(padded_features)
                        y_rul_list.append(padded_rul)
                        y_class_list.append(padded_fm)
                    else:
                        # Create sliding windows
                        for start in range(0, cutoff_point - window_length + 1, shift):
                            end = start + window_length
                            X_list.append(features[start:end])
                            y_rul_list.append(rul[start:end])
                            y_class_list.append(fm_label[start:end])
            # Else skip this engine
        
        if not X_list:
            return (np.empty((0, window_length, len(feature_cols))), 
                    np.empty((0, window_length)), 
                    np.empty((0, window_length)))
        
        return np.array(X_list), np.array(y_rul_list), np.array(y_class_list)
    
    # Process training engines
    X_train, y_rul_train, y_class_train = window_engine_data(train_df, train_engines, is_validation=False)
    
    # Process validation engines (always full trajectories)
    X_val, y_rul_val, y_class_val = window_engine_data(train_df, val_engines, is_validation=True)
    
    print(f"Training windows: {len(X_train)}, Validation windows: {len(X_val)}")
    
    return (X_train, y_rul_train, y_class_train), (X_val, y_rul_val, y_class_val)
